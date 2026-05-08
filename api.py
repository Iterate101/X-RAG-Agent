import json
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List

from database import (
    UPLOAD_DIR,
    delete_knowledge_chunks,
    delete_knowledge_document_metadata,
    ensure_knowledge_storage,
    get_knowledge_document,
    get_knowledge_document_by_file_md5,
    insert_knowledge_document,
    query_all_knowledge_chunks_for_search,
    query_knowledge_chunks,
    query_knowledge_documents,
    replace_knowledge_chunks_and_mark_parsed,
    update_knowledge_document_status,
)
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from knowledge_service import (
    ALLOWED_KNOWLEDGE_FILE_TYPES,
    CHROMA_DIR,
    KNOWLEDGE_CHROMA_COLLECTION,
    PARSABLE_TEXT_FILE_TYPES,
    build_chunk_rows,
    delete_knowledge_vectors,
    delete_uploaded_file,
    format_storage_path,
    index_chunks_to_chroma,
    read_document_text,
    resolve_storage_path,
    save_upload_file,
    search_chunks_from_chroma,
    split_document_into_chunks,
)
from rag_service import (
    build_rag_debug_report,
    build_learning_rag_answer,
    build_rag_prompt,
    build_rag_sources,
    call_llm_with_prompt,
    rank_chunks_by_keyword,
    retrieve_rag_items,
    stream_llm_with_prompt,
)

from schemas import (
    AgentAskRequest,
    AgentAskResponse,
    ChatMode,
    ChatStreamRequest,
    ContextMessage,
    KnowledgeChunksResponse,
    KnowledgeDeleteResponse,
    KnowledgeIndexResponse,
    KnowledgeListResponse,
    KnowledgeParseResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    KnowledgeUploadResponse,
    KnowledgeDebugSearchResponse,
    KnowledgeVectorSearchResponse,
    RagAskRequest,
    RagAskResponse,
)


app = FastAPI(title="X-Chat AI Service", version="1.0.0")

XCHAT_RAG_TOP_K = 3
XCHAT_INTENT_AGENT = "agent"
XCHAT_INTENT_RAG = "rag"
XCHAT_INTENT_CONTEXT_QA = "context_qa"
XCHAT_INTENT_SUMMARY = "summary"
XCHAT_INTENT_REPORT = "report"

XCHAT_INTENT_LABELS = {
    XCHAT_INTENT_AGENT: "普通 Agent",
    XCHAT_INTENT_RAG: "知识库问答",
    XCHAT_INTENT_CONTEXT_QA: "聊天上下文问答",
    XCHAT_INTENT_SUMMARY: "聊天总结",
    XCHAT_INTENT_REPORT: "报告生成",
}

KNOWLEDGE_SCOPE_GLOBAL = "global"
KNOWLEDGE_SCOPE_GROUP = "group"
ALLOWED_KNOWLEDGE_SCOPE_TYPES = {KNOWLEDGE_SCOPE_GLOBAL, KNOWLEDGE_SCOPE_GROUP}


def normalize_knowledge_scope(scope_type: str = "", scope_id: str = "") -> tuple[str, str]:
    # scope_type/scope_id 是知识库权限边界。
    # global 不需要 scope_id；group 必须有群 ID，否则无法知道应该查哪个群。
    normalized_scope_type = (scope_type or KNOWLEDGE_SCOPE_GLOBAL).strip().lower()
    normalized_scope_id = (scope_id or "").strip()

    if normalized_scope_type not in ALLOWED_KNOWLEDGE_SCOPE_TYPES:
        raise HTTPException(status_code=400, detail="scope_type 只支持 global 或 group")

    if normalized_scope_type == KNOWLEDGE_SCOPE_GLOBAL:
        return KNOWLEDGE_SCOPE_GLOBAL, ""

    if not normalized_scope_id:
        raise HTTPException(status_code=400, detail="scope_type=group 时 scope_id 不能为空")

    return KNOWLEDGE_SCOPE_GROUP, normalized_scope_id


def ensure_document_matches_scope(document, scope_type: str = "", scope_id: str = "") -> None:
    # scope_type 为空时表示兼容旧接口，不做作用域校验。
    # Java 群知识库代理会显式传 group + groupId，因此会进入这里校验。
    if not (scope_type or scope_id):
        return

    normalized_scope_type, normalized_scope_id = normalize_knowledge_scope(scope_type, scope_id)
    if document.scope_type != normalized_scope_type or document.scope_id != normalized_scope_id:
        raise HTTPException(status_code=404, detail="文档不存在或不属于当前知识库")


@lru_cache(maxsize=1)
def get_agent():
    # 教学点：
    # ReactAgent 初始化会加载模型、工具、提示词，成本比普通函数高。
    # lru_cache(maxsize=1) 可以让整个 FastAPI 进程里复用同一个 Agent 实例。
    # 这里放在函数内部导入，是为了让知识库上传接口不被聊天 Agent 的依赖影响。
    from agent.react_agent import ReactAgent

    return ReactAgent()


@app.get("/health")
def health():
    # 健康检查接口：Java 或运维可以用它判断 AI 服务有没有启动。
    return {"status": "ok"}


@app.post("/chat/stream")
def chat_stream(request: ChatStreamRequest):
    # StreamingResponse 会边生成边返回，不等所有内容生成完。
    # media_type 使用 NDJSON：每一行都是一个完整 JSON 事件。
    return StreamingResponse(
        stream_xchat_answer(request),
        media_type="application/x-ndjson; charset=utf-8",
    )


@app.post("/agent/ask", response_model=AgentAskResponse)
def agent_ask(request: AgentAskRequest):
    # 这个接口复用已有 ReactAgent，而不是重新写一套工具调用逻辑。
    # 教学点：/chat/stream 更像 X-Chat 内部聊天入口，/agent/ask 更适合单独展示 Agent 能力。
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    full_text = []
    try:
        for delta in get_agent().execute_stream(question):
            if delta:
                full_text.append(delta)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 调用失败，请检查 LangChain 依赖、模型配置或 API Key：{exc}",
        ) from exc

    return AgentAskResponse(question=question, answer="".join(full_text))


@app.post("/agent/ask/stream")
def agent_ask_stream(request: AgentAskRequest):
    # 流式 Agent 接口直接复用已有 stream_agent 事件协议：
    # delta 表示增量文本，done 表示完整回答，error 表示执行失败。
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    return StreamingResponse(
        stream_agent(question),
        media_type="application/x-ndjson; charset=utf-8",
    )


@app.post("/knowledge/upload", response_model=KnowledgeUploadResponse)
def upload_knowledge_document(
    file: UploadFile = File(...),
    scope_type: str = Form(KNOWLEDGE_SCOPE_GLOBAL),
    scope_id: str = Form(""),
):
    normalized_scope_type, normalized_scope_id = normalize_knowledge_scope(scope_type, scope_id)

    # Path(...).name 会去掉用户传来的目录部分，避免把 ../../xxx 当成真实保存路径。
    original_filename = Path(file.filename or "").name
    if not original_filename:
        raise HTTPException(status_code=400, detail="文件名不能为空，请选择一个有效文档")

    file_type = Path(original_filename).suffix.lower()
    if file_type not in ALLOWED_KNOWLEDGE_FILE_TYPES:
        allowed_types = "、".join(sorted(ALLOWED_KNOWLEDGE_FILE_TYPES))
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型，目前只支持 {allowed_types}",
        )

    ensure_knowledge_storage()

    doc_id = uuid.uuid4().hex
    storage_path = UPLOAD_DIR / f"{doc_id}{file_type}"

    try:
        file_size, file_md5 = save_upload_file(file, storage_path)
        if file_size == 0:
            storage_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="上传文件不能为空")

        existing_document = get_knowledge_document_by_file_md5(
            file_md5=file_md5,
            file_type=file_type,
            scope_type=normalized_scope_type,
            scope_id=normalized_scope_id,
        )
        if existing_document is not None:
            # 文件内容、类型和作用域都一致时，直接复用已有文档，避免重复解析、重复切分和重复 Embedding。
            storage_path.unlink(missing_ok=True)
            return KnowledgeUploadResponse(
                doc_id=existing_document.doc_id,
                filename=existing_document.filename,
                file_type=existing_document.file_type,
                file_size=existing_document.file_size,
                file_md5=existing_document.file_md5,
                scope_type=existing_document.scope_type,
                scope_id=existing_document.scope_id,
                status=existing_document.status,
                created_at=existing_document.created_at,
                reused_existing=True,
                duplicate_of_doc_id=existing_document.doc_id,
            )

        created_at = datetime.now().isoformat(timespec="seconds")
        document = {
            "doc_id": doc_id,
            "filename": original_filename,
            "file_type": file_type,
            "file_size": file_size,
            "file_md5": file_md5,
            "scope_type": normalized_scope_type,
            "scope_id": normalized_scope_id,
            "storage_path": format_storage_path(storage_path),
            "status": "uploaded",
            "created_at": created_at,
        }
        insert_knowledge_document(document)
    except HTTPException:
        raise
    except Exception as exc:
        # 如果数据库写入等后续步骤失败，要把已经保存的文件清理掉，避免磁盘和数据库状态不一致。
        storage_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"上传文件保存失败：{exc}") from exc

    return KnowledgeUploadResponse(**document)


@app.get("/knowledge/list", response_model=KnowledgeListResponse)
def list_knowledge_documents(scope_type: str = "", scope_id: str = ""):
    # 列表接口只读取元数据，不读取真实文件内容；这样速度更快，职责也更清楚。
    ensure_knowledge_storage()
    items = query_knowledge_documents(scope_type=scope_type, scope_id=scope_id)
    return KnowledgeListResponse(items=items, total=len(items))


@app.delete("/knowledge/{doc_id}", response_model=KnowledgeDeleteResponse)
def delete_knowledge_document(doc_id: str, scope_type: str = "", scope_id: str = ""):
    # 路径参数理论上不会是 None，但可能是空白字符串；后端仍要做参数校验。
    doc_id = doc_id.strip()
    if not doc_id:
        raise HTTPException(status_code=400, detail="doc_id 不能为空")

    ensure_knowledge_storage()
    document = get_knowledge_document(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    ensure_document_matches_scope(document, scope_type, scope_id)

    # 删除文档时，向量库里对应的 chunk 向量也要清理掉。
    # 这里放在删除 SQLite chunks 之前，是因为我们还需要 chunk_id 去定位向量。
    chunks = query_knowledge_chunks(doc_id)
    delete_knowledge_vectors([chunk.chunk_id for chunk in chunks], ignore_errors=True)
    delete_knowledge_chunks(doc_id)
    delete_knowledge_document_metadata(doc_id)
    delete_uploaded_file(document.storage_path)

    return KnowledgeDeleteResponse(
        doc_id=document.doc_id,
        filename=document.filename,
        deleted=True,
    )


@app.post("/knowledge/{doc_id}/parse", response_model=KnowledgeParseResponse)
def parse_knowledge_document(doc_id: str, scope_type: str = "", scope_id: str = ""):
    # 解析接口的输入仍然是 doc_id；后端通过 doc_id 找文件，而不是让前端直接传文件路径。
    doc_id = doc_id.strip()
    if not doc_id:
        raise HTTPException(status_code=400, detail="doc_id 不能为空")

    ensure_knowledge_storage()
    document = get_knowledge_document(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    ensure_document_matches_scope(document, scope_type, scope_id)

    if document.file_type not in PARSABLE_TEXT_FILE_TYPES:
        raise HTTPException(status_code=400, detail="当前解析功能暂时只支持 .txt、.md、.pdf 和 .csv")

    file_path = resolve_storage_path(document.storage_path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="原始文件不存在，请重新上传")

    text = read_document_text(file_path=file_path, file_type=document.file_type)
    chunks = split_document_into_chunks(text=text, file_type=document.file_type)
    if not chunks:
        raise HTTPException(status_code=400, detail="文档内容为空，无法解析")

    created_at = datetime.now().isoformat(timespec="seconds")
    chunk_rows = build_chunk_rows(
        doc_id=document.doc_id,
        source=document.filename,
        chunks=chunks,
        created_at=created_at,
        file_type=document.file_type,
    )
    # 重新解析会改变 chunk 内容甚至 chunk 数量，所以要先清理旧向量，避免 Chroma 里残留旧切分结果。
    old_chunks = query_knowledge_chunks(document.doc_id)
    delete_knowledge_vectors([chunk.chunk_id for chunk in old_chunks], ignore_errors=True)
    replace_knowledge_chunks_and_mark_parsed(document.doc_id, chunk_rows)

    return KnowledgeParseResponse(
        doc_id=document.doc_id,
        filename=document.filename,
        status="parsed",
        chunk_count=len(chunk_rows),
    )


@app.get("/knowledge/{doc_id}/chunks", response_model=KnowledgeChunksResponse)
def list_knowledge_chunks(doc_id: str):
    # 查看 chunk 时也要先确认文档存在，否则“没有 chunks”和“文档不存在”会混在一起。
    doc_id = doc_id.strip()
    if not doc_id:
        raise HTTPException(status_code=400, detail="doc_id 不能为空")

    ensure_knowledge_storage()
    document = get_knowledge_document(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail="文档不存在")

    chunks = query_knowledge_chunks(doc_id)
    return KnowledgeChunksResponse(
        doc_id=document.doc_id,
        filename=document.filename,
        items=chunks,
        total=len(chunks),
    )


@app.post("/knowledge/{doc_id}/index", response_model=KnowledgeIndexResponse)
def index_knowledge_document(doc_id: str, scope_type: str = "", scope_id: str = ""):
    # 索引接口负责把“已经解析出的 chunks”写入 Chroma，生成后续语义检索需要的向量。
    doc_id = doc_id.strip()
    if not doc_id:
        raise HTTPException(status_code=400, detail="doc_id 不能为空")

    ensure_knowledge_storage()
    document = get_knowledge_document(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    ensure_document_matches_scope(document, scope_type, scope_id)

    if document.status not in {"parsed", "indexed"}:
        raise HTTPException(status_code=400, detail="请先解析文档，再构建向量索引")

    chunks = query_knowledge_chunks(doc_id)
    if not chunks:
        raise HTTPException(status_code=400, detail="文档还没有可索引的 chunks，请先解析文档")

    try:
        indexed_count = index_chunks_to_chroma(document=document, chunks=chunks)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"构建向量索引失败，请检查 Embedding 配置：{exc}") from exc

    update_knowledge_document_status(doc_id=document.doc_id, status="indexed")
    return KnowledgeIndexResponse(
        doc_id=document.doc_id,
        filename=document.filename,
        status="indexed",
        chunk_count=len(chunks),
        indexed_count=indexed_count,
        collection_name=KNOWLEDGE_CHROMA_COLLECTION,
        persist_directory=format_storage_path(CHROMA_DIR),
    )


@app.post("/knowledge/search", response_model=KnowledgeSearchResponse)
def search_knowledge_chunks(request: KnowledgeSearchRequest):
    # query 为空代表请求参数不合法；这和“搜索不到结果”不是同一类情况。
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    ensure_knowledge_storage()
    scope_type, scope_id = normalize_knowledge_scope(request.scope_type, request.scope_id)
    rows = query_all_knowledge_chunks_for_search(scope_type=scope_type, scope_id=scope_id)
    items = rank_chunks_by_keyword(query=query, rows=rows)
    top_items = items[: request.top_k]
    return KnowledgeSearchResponse(query=query, items=top_items, total=len(top_items))


@app.post("/knowledge/vector-search", response_model=KnowledgeVectorSearchResponse)
def vector_search_knowledge_chunks(request: KnowledgeSearchRequest):
    # 向量检索和关键词检索的入口分开，方便你对比两种检索方式的效果。
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    try:
        scope_type, scope_id = normalize_knowledge_scope(request.scope_type, request.scope_id)
        items = search_chunks_from_chroma(
            query=query,
            top_k=request.top_k,
            scope_type=scope_type,
            scope_id=scope_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"向量检索失败，请确认已经构建索引：{exc}") from exc

    return KnowledgeVectorSearchResponse(query=query, items=items, total=len(items))


@app.post("/knowledge/debug-search", response_model=KnowledgeDebugSearchResponse)
def debug_search_knowledge_chunks(request: KnowledgeSearchRequest):
    # 调试检索接口用于学习和排障：它不调用大模型，只展示 RAG 检索阶段的中间结果。
    # 这能帮助判断问题到底出在关键词、向量、scope，还是证据判断。
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    scope_type, scope_id = normalize_knowledge_scope(request.scope_type, request.scope_id)
    return build_rag_debug_report(
        question=query,
        top_k=request.top_k,
        scope_type=scope_type,
        scope_id=scope_id,
    )


@app.post("/rag/ask", response_model=RagAskResponse)
def rag_ask(request: RagAskRequest):
    # 学习版 RAG 先不调用大模型，重点是理解“检索 -> 组织回答 -> 返回来源”的结构。
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    scope_type, scope_id = normalize_knowledge_scope(request.scope_type, request.scope_id)
    top_items = retrieve_rag_items(
        question=question,
        top_k=request.top_k,
        scope_type=scope_type,
        scope_id=scope_id,
    )
    if not top_items:
        return RagAskResponse(
            question=question,
            answer="知识库中未找到足够依据，暂时无法回答。",
            sources=[],
            has_answer=False,
        )

    return RagAskResponse(
        question=question,
        answer=build_learning_rag_answer(top_items),
        sources=build_rag_sources(top_items),
        has_answer=True,
    )


@app.post("/rag/ask/llm", response_model=RagAskResponse)
def rag_ask_llm(request: RagAskRequest):
    # 真实 RAG 版本：先检索 chunks，再把检索结果写进 Prompt，最后调用大模型组织自然语言回答。
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    scope_type, scope_id = normalize_knowledge_scope(request.scope_type, request.scope_id)
    top_items = retrieve_rag_items(
        question=question,
        top_k=request.top_k,
        scope_type=scope_type,
        scope_id=scope_id,
    )
    if not top_items:
        return RagAskResponse(
            question=question,
            answer="知识库中未找到足够依据，暂时无法回答。",
            sources=[],
            has_answer=False,
        )

    prompt = build_rag_prompt(question=question, items=top_items)
    try:
        answer = call_llm_with_prompt(prompt)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"大模型调用失败，请检查 API Key、网络或模型配置：{exc}",
        ) from exc

    return RagAskResponse(
        question=question,
        answer=answer,
        sources=build_rag_sources(top_items),
        has_answer=True,
    )


@app.post("/rag/ask/stream")
def rag_ask_stream(request: RagAskRequest):
    # 流式 RAG 的 HTTP 返回仍然是 NDJSON；每一行都是一个完整事件。
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    return StreamingResponse(
        stream_rag_answer(
            question=question,
            top_k=request.top_k,
            scope_type=request.scope_type,
            scope_id=request.scope_id,
        ),
        media_type="application/x-ndjson; charset=utf-8",
    )


def stream_agent(prompt: str) -> Iterable[str]:
    # full_text 用来累计完整回复，最后通过 done 事件发给 Java 落库。
    full_text = []
    try:
        for delta in get_agent().execute_stream(prompt):
            if not delta:
                continue

            # delta 事件：告诉 Java “新增了这一小段文字”。
            # Java 收到后会通过 WebSocket 立即推给前端。
            full_text.append(delta)
            yield encode_event({"type": "delta", "delta": delta})

        # done 事件：告诉 Java “本次回答结束，这是完整文本”。
        yield encode_event({"type": "done", "content": "".join(full_text)})
    except Exception as exc:
        # error 事件：把 Python 异常传给 Java，让 Java 更新成友好错误消息。
        yield encode_event({"type": "error", "message": str(exc)})


def stream_xchat_answer(request: ChatStreamRequest) -> Iterable[str]:
    # mode=chat 是用户直接和 X-Chat AI 说话的入口。
    # 这里先做轻量意图路由：明确意图走稳定链路，模糊问题再交给 ReAct Agent。
    if request.mode == ChatMode.CHAT:
        question = (request.message or "").strip()
        if question:
            intent = classify_xchat_intent(question, request.context_messages)
            yield from stream_intent_route_event(intent)

            if intent == XCHAT_INTENT_RAG:
                yield from stream_rag_first_answer(
                    question=question,
                    fallback_prompt=question,
                    scope_type=request.scope_type,
                    scope_id=request.scope_id,
                )
                return

            if intent == XCHAT_INTENT_CONTEXT_QA:
                yield from stream_context_rag_answer(request)
                return

            if intent == XCHAT_INTENT_SUMMARY:
                yield from stream_agent(build_summary_prompt(request))
                return

            if intent == XCHAT_INTENT_REPORT:
                yield from stream_agent(build_report_agent_prompt(question))
                return

    if request.mode == ChatMode.CONTEXT_QA:
        yield from stream_context_rag_answer(request)
        return

    # 上下文问答、聊天总结、以及 RAG 没命中的普通聊天，都走原 Agent。
    prompt = build_prompt(request)
    yield from stream_agent(prompt)


def stream_intent_route_event(intent: str) -> Iterable[str]:
    display_intent = XCHAT_INTENT_LABELS.get(intent, XCHAT_INTENT_LABELS[XCHAT_INTENT_AGENT])
    yield encode_event(
        {
            "type": "tool_call",
            "tool_name": "intent_router",
            "display_name": "意图判断",
            "status": "start",
            "message": "正在判断应该使用哪类能力",
        }
    )
    yield encode_event(
        {
            "type": "tool_result",
            "tool_name": "intent_router",
            "display_name": "意图判断",
            "status": "success",
            "summary": f"识别为：{display_intent}",
        }
    )


def stream_rag_first_answer(
    question: str,
    fallback_prompt: str,
    scope_type: str = KNOWLEDGE_SCOPE_GLOBAL,
    scope_id: str = "",
) -> Iterable[str]:
    normalized_scope_type, normalized_scope_id = normalize_knowledge_scope(scope_type, scope_id)
    yield encode_event(
        {
            "type": "tool_call",
            "tool_name": "rag_summarize",
            "display_name": "知识库检索",
            "status": "start",
            "message": build_scope_search_message(normalized_scope_type, normalized_scope_id),
        }
    )
    try:
        top_items = retrieve_rag_items(
            question=question,
            top_k=XCHAT_RAG_TOP_K,
            scope_type=normalized_scope_type,
            scope_id=normalized_scope_id,
        )
    except Exception as exc:
        # 知识库或向量库暂时不可用时，不让 X-Chat 聊天入口直接失败。
        # 这里回退到 Agent，用户至少还能得到普通 AI 回复。
        yield encode_event(
            {
                "type": "tool_result",
                "tool_name": "rag_summarize",
                "display_name": "知识库检索",
                "status": "error",
                "summary": f"知识库检索失败，已回退 Agent：{exc}",
            }
        )
        top_items = []

    if top_items:
        content = build_xchat_rag_text(top_items)
        sources = [source.model_dump() for source in build_rag_sources(top_items)]
        yield encode_event(
            {
                "type": "tool_result",
                "tool_name": "rag_summarize",
                "display_name": "知识库检索",
                "status": "success",
                "summary": f"命中 {len(top_items)} 条知识库片段",
            }
        )
        yield encode_event({"type": "delta", "delta": content})
        yield encode_event({"type": "sources", "sources": sources})
        yield encode_event(
            {
                "type": "done",
                "content": content,
                "has_answer": True,
                "sources": sources,
                "answer_mode": "rag",
            }
        )
        return

    yield encode_event(
        {
            "type": "tool_result",
            "tool_name": "rag_summarize",
            "display_name": "知识库检索",
            "status": "empty",
            "summary": "未命中足够知识库依据，已回退 Agent",
        }
    )
    yield from stream_agent(fallback_prompt)


def stream_context_rag_answer(request: ChatStreamRequest) -> Iterable[str]:
    question = (request.message or "").strip()
    if not question:
        yield from stream_agent(build_prompt(request))
        return

    if not should_search_rag_for_context_question(question):
        # 纯聊天上下文问题，例如“刚才 b 说了什么”，不需要查知识库。
        # 这样可以避免无关文档干扰回答，也能让工具展示更符合用户直觉。
        yield from stream_agent(build_prompt(request))
        return

    normalized_scope_type, normalized_scope_id = normalize_knowledge_scope(request.scope_type, request.scope_id)
    yield encode_event(
        {
            "type": "tool_call",
            "tool_name": "rag_summarize",
            "display_name": "知识库检索",
            "status": "start",
            "message": build_scope_search_message(normalized_scope_type, normalized_scope_id, with_context=True),
        }
    )
    try:
        top_items = retrieve_rag_items(
            question=question,
            top_k=XCHAT_RAG_TOP_K,
            scope_type=normalized_scope_type,
            scope_id=normalized_scope_id,
        )
    except Exception as exc:
        yield encode_event(
            {
                "type": "tool_result",
                "tool_name": "rag_summarize",
                "display_name": "知识库检索",
                "status": "error",
                "summary": f"知识库检索失败，仅使用聊天上下文回答：{exc}",
            }
        )
        top_items = []

    if top_items:
        sources = [source.model_dump() for source in build_rag_sources(top_items)]
        prompt = build_context_rag_prompt(request=request, items=top_items)
        yield encode_event(
            {
                "type": "tool_result",
                "tool_name": "rag_summarize",
                "display_name": "知识库检索",
                "status": "success",
                "summary": f"结合聊天上下文，命中 {len(top_items)} 条知识库片段",
            }
        )
        yield from stream_agent(prompt)
        yield encode_event({"type": "sources", "sources": sources})
        return

    yield encode_event(
        {
            "type": "tool_result",
            "tool_name": "rag_summarize",
            "display_name": "知识库检索",
            "status": "empty",
            "summary": "知识库未命中足够依据，仅使用聊天上下文回答",
        }
    )
    yield from stream_agent(build_context_prompt_after_empty_rag(request))


def build_scope_search_message(
    scope_type: str,
    scope_id: str,
    with_context: bool = False,
) -> str:
    scope_text = "全局知识库"
    if scope_type == KNOWLEDGE_SCOPE_GROUP and scope_id:
        scope_text = f"群 {scope_id} 知识库和全局知识库"

    if with_context:
        return f"正在结合聊天上下文检索{scope_text}"

    return f"正在检索{scope_text}"


def should_search_rag_for_context_question(question: str) -> bool:
    # 上下文问答有两类：
    # 1. 纯聊天问题：刚才谁说了什么、刚才讨论了什么。
    # 2. 上下文 + 知识库问题：结合知识库、文档、RAG、项目资料来回答。
    # 只有第二类才需要查 RAG，避免把无关知识库内容混进聊天事实判断。
    knowledge_terms = [
        "知识库",
        "文档",
        "资料",
        "说明",
        "rag",
        "x-rag",
        "检索",
        "来源",
        "接口",
        "配置",
        "项目",
        "官方",
    ]
    return has_any_term(question.lower(), knowledge_terms)


def build_xchat_rag_text(items: List) -> str:
    # 第一版 X-Chat 前端还没有专门渲染 sources，所以先把来源拼进消息正文。
    # 这样用户在聊天气泡里就能看到“答案依据来自哪里”。
    answer = build_learning_rag_answer(items)
    sources = build_rag_sources(items)
    source_labels = []
    seen_labels = set()

    for source in sources:
        if source.source_label in seen_labels:
            continue
        source_labels.append(source.source_label)
        seen_labels.add(source.source_label)

    if not source_labels:
        return answer

    source_text = "\n".join(f"- {label}" for label in source_labels)
    return f"{answer}\n\n参考来源：\n{source_text}"


def build_context_rag_prompt(request: ChatStreamRequest, items: List) -> str:
    # 这个 Prompt 把两类信息放在一起：
    # 1. 聊天上下文：用户当前会话里刚刚讨论了什么。
    # 2. 知识库证据：项目文档、指南或资料里有哪些可引用依据。
    context_text = format_context_messages(request.context_messages)
    sources = build_rag_sources(items)
    evidence_blocks = []

    for index, item in enumerate(items, start=1):
        source = sources[index - 1]
        evidence_blocks.append(
            f"[资料 {index} | {source.source_label}]\n{item.content}"
        )

    evidence_text = "\n\n".join(evidence_blocks) if evidence_blocks else "无知识库资料。"
    source_text = "\n".join(f"- {source.source_label}" for source in sources) or "无"

    return (
        "你是 X-Chat 的上下文知识库问答助手。请同时参考聊天上下文和知识库资料回答用户问题。\n"
        "回答要求：\n"
        "1. 优先解决用户当前问题，不要泛泛总结。\n"
        "2. 如果聊天上下文和知识库资料冲突，要说明不确定点。\n"
        "3. 不要编造资料中没有的信息。\n"
        "4. 回答末尾用“参考来源”列出使用到的来源标签。\n\n"
        f"聊天上下文：\n{context_text}\n\n"
        f"知识库资料：\n{evidence_text}\n\n"
        f"用户问题：{request.message or ''}\n\n"
        f"参考来源：\n{source_text}"
    )


def build_context_prompt_after_empty_rag(request: ChatStreamRequest) -> str:
    # 用户明确要求查知识库，但 RAG 没有命中时，不能让模型假装“根据知识库资料”回答。
    # 这个 Prompt 会把工具结果写清楚，让最终回答和工具展示保持一致。
    context_text = format_context_messages(request.context_messages)
    return (
        "你是 X-Chat 的上下文问答助手。系统刚刚检索了知识库，但没有命中足够依据。\n"
        "回答要求：\n"
        "1. 只能基于聊天上下文回答。\n"
        "2. 如果聊天上下文也没有答案，要明确说明“知识库未命中，聊天上下文也无法确定”。\n"
        "3. 不要使用“根据知识库资料”“根据知识库内容”等说法。\n"
        "4. 不要补充聊天上下文和知识库中都没有的信息。\n\n"
        f"聊天上下文：\n{context_text}\n\n"
        f"用户问题：{request.message or ''}"
    )


def classify_xchat_intent(message: str, context_messages: List[ContextMessage]) -> str:
    # 轻量意图识别解决的是“产品路由”问题，不是自然语言理解的最终答案。
    # 明确关键词走稳定链路；识别不出来时交给 ReAct Agent 自动处理。
    normalized = message.lower()
    has_context = bool(context_messages)

    report_terms = ["报告", "月报", "周报", "使用情况", "生成报告"]
    summary_terms = ["总结", "归纳", "待办", "任务", "要点", "关键结论", "提取"]
    context_terms = ["刚才", "聊天", "聊天记录", "这段", "上面", "他们说", "我们说", "上下文"]
    rag_terms = [
        "知识库",
        "文档",
        "资料",
        "说明",
        "rag",
        "x-rag",
        "接入",
        "接口",
        "项目",
        "配置",
        "怎么用",
        "如何",
    ]

    if has_any_term(normalized, report_terms):
        return XCHAT_INTENT_REPORT

    if has_context and has_any_term(normalized, summary_terms):
        return XCHAT_INTENT_SUMMARY

    if has_context and has_any_term(normalized, context_terms):
        return XCHAT_INTENT_CONTEXT_QA

    if has_any_term(normalized, rag_terms):
        return XCHAT_INTENT_RAG

    return XCHAT_INTENT_AGENT


def has_any_term(text: str, terms: List[str]) -> bool:
    return any(term.lower() in text for term in terms)


def build_summary_prompt(request: ChatStreamRequest) -> str:
    # 总结 Prompt 单独抽成函数，是因为显式 SUMMARY 模式和自动路由 SUMMARY 都要复用它。
    # 这样以后调整总结格式时，只需要改这一处。
    context_text = format_context_messages(request.context_messages)
    return (
        "你是 X-Chat 的聊天总结助手。请总结下面的聊天记录，输出简洁中文。"
        "请包含：主要话题、关键结论、待办事项；没有待办就写“无明确待办”。\n\n"
        f"聊天记录：\n{context_text}"
    )


def build_report_agent_prompt(message: str) -> str:
    # 报告类需求仍然交给 ReAct Agent，但当前公开版只保留 RAG 工具。
    # 因此这里要求 Agent 基于已有上下文和知识库资料整理报告，资料不足时直接说明。
    return (
        "用户正在请求生成报告。请基于已提供的聊天上下文和可检索的知识库资料整理中文回答；"
        "如果资料不足，请明确说明缺少哪些信息，不要编造未提供的事实。用户原始请求："
        f"{message}"
    )


def stream_rag_answer(
    question: str,
    top_k: int,
    scope_type: str = KNOWLEDGE_SCOPE_GLOBAL,
    scope_id: str = "",
) -> Iterable[str]:
    # 生成器内部负责完整 RAG 流程：检索、构造 Prompt、流式调用模型、返回来源和完成事件。
    try:
        normalized_scope_type, normalized_scope_id = normalize_knowledge_scope(scope_type, scope_id)
        top_items = retrieve_rag_items(
            question=question,
            top_k=top_k,
            scope_type=normalized_scope_type,
            scope_id=normalized_scope_id,
        )
        if not top_items:
            no_answer = "知识库中未找到足够依据，暂时无法回答。"
            yield encode_event(
                {
                    "type": "done",
                    "content": no_answer,
                    "has_answer": False,
                    "sources": [],
                }
            )
            return

        sources = [source.model_dump() for source in build_rag_sources(top_items)]
        prompt = build_rag_prompt(question=question, items=top_items)

        full_text = []
        for delta in stream_llm_with_prompt(prompt):
            if not delta:
                continue

            full_text.append(delta)
            yield encode_event({"type": "delta", "delta": delta})

        content = "".join(full_text)
        yield encode_event({"type": "sources", "sources": sources})
        yield encode_event(
            {
                "type": "done",
                "content": content,
                "has_answer": True,
                "sources": sources,
            }
        )
    except Exception as exc:
        # 流式响应可能已经开始，此时不能再改 HTTP 状态码，所以用 error 事件告诉调用方失败。
        yield encode_event({"type": "error", "message": f"RAG 流式生成失败：{exc}"})


def build_prompt(request: ChatStreamRequest) -> str:
    # 普通聊天：直接把用户输入交给原有 Agent。
    if request.mode == ChatMode.CHAT:
        return request.message or ""

    context_text = format_context_messages(request.context_messages)

    # 上下文问答：把“聊天记录”和“用户问题”都写进 prompt。
    # 这里特别要求模型不要编造，因为上下文可能不足。
    if request.mode == ChatMode.CONTEXT_QA:
        return (
            "你是 X-Chat 的聊天助手。请基于下面的聊天上下文回答用户问题。"
            "如果上下文不足，请说明无法从上下文确定，不要编造。\n\n"
            f"聊天上下文：\n{context_text}\n\n"
            f"用户问题：{request.message or ''}"
        )

    # 聊天总结：约定输出主要话题、关键结论、待办事项，方便前端用户快速看懂。
    if request.mode == ChatMode.SUMMARY:
        return build_summary_prompt(request)

    return request.message or ""


def format_context_messages(messages: List[ContextMessage]) -> str:
    # 没有上下文时仍然返回一段明确文本，避免 prompt 里出现空白区域。
    if not messages:
        return "无聊天上下文。"

    rows = []
    for item in messages:
        # 最终格式类似：张三: 明天几点开会？
        # 这种格式简单、直观，也方便大模型理解多人对话。
        sender = item.sender or item.role or "unknown"
        content = item.content.strip()
        if content:
            rows.append(f"{sender}: {content}")

    return "\n".join(rows) if rows else "无聊天上下文。"


def encode_event(payload: dict) -> str:
    # ensure_ascii=False 可以让中文直接输出，不会变成 \u4f60\u597d。
    # 末尾加换行是 NDJSON 的关键：Java 按行读取每个事件。
    return json.dumps(payload, ensure_ascii=False) + "\n"
