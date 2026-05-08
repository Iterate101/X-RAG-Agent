import csv
import hashlib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from database import BASE_DIR, DATA_DIR
from fastapi import HTTPException, UploadFile
from schemas import KnowledgeChunkItem, KnowledgeDocumentItem, KnowledgeVectorSearchItem


CHROMA_DIR = DATA_DIR / "chroma"
ALLOWED_KNOWLEDGE_FILE_TYPES = {".txt", ".md", ".pdf", ".csv"}
PARSABLE_KNOWLEDGE_FILE_TYPES = {".txt", ".md", ".pdf", ".csv"}
PARSABLE_TEXT_FILE_TYPES = PARSABLE_KNOWLEDGE_FILE_TYPES
MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 80
KNOWLEDGE_CHROMA_COLLECTION = "x_rag_knowledge"
MARKDOWN_FENCE_PREFIX = "```"


@lru_cache(maxsize=1)
def get_knowledge_embedding_model():
    # Embedding（向量化模型）只在构建索引或向量检索时才需要。
    # 放在函数内部导入，可以避免上传、列表、解析这些基础接口被模型配置影响。
    from langchain_community.embeddings import DashScopeEmbeddings
    from utils.config_handler import rag_conf

    return DashScopeEmbeddings(model=rag_conf["embedding_model_name"])


@lru_cache(maxsize=2)
def get_knowledge_chroma_store(require_embedding: bool = True):
    # Chroma 是本地向量数据库；它负责保存 chunk 的向量，并按语义相似度检索。
    # 删除向量时不需要 Embedding，所以 require_embedding=False 可以减少对模型配置的依赖。
    from langchain_chroma import Chroma

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    embedding_function = get_knowledge_embedding_model() if require_embedding else None
    return Chroma(
        collection_name=KNOWLEDGE_CHROMA_COLLECTION,
        embedding_function=embedding_function,
        persist_directory=str(CHROMA_DIR),
    )


def save_upload_file(file: UploadFile, storage_path: Path) -> Tuple[int, str]:
    # 这里按块读取文件，而不是一次性读入内存；这是处理上传文件时很重要的后端习惯。
    total_size = 0
    chunk_size = 1024 * 1024
    md5 = hashlib.md5()
    with storage_path.open("wb") as output:
        while True:
            chunk = file.file.read(chunk_size)
            if not chunk:
                break

            total_size += len(chunk)
            md5.update(chunk)
            if total_size > MAX_UPLOAD_SIZE_BYTES:
                output.close()
                storage_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="文件过大，当前最大支持 20MB")

            output.write(chunk)

    return total_size, md5.hexdigest()


def delete_uploaded_file(storage_path: str) -> None:
    file_path = resolve_storage_path(storage_path)
    # missing_ok=True 表示文件本来就不存在时不报错，因为数据库记录已经删除成功。
    file_path.unlink(missing_ok=True)


def read_text_document(file_path: Path) -> str:
    try:
        text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="文件编码不是 UTF-8，暂时无法解析") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"读取文件失败：{exc}") from exc

    # 统一换行符并去掉首尾空白，可以减少无意义 chunk。
    return normalize_document_text(text)


def read_pdf_document(file_path: Path) -> str:
    # PDF 不是纯文本文件，不能直接 read_text；需要先用 PDF 解析库提取每页文字。
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise HTTPException(status_code=500, detail="PDF 解析依赖 pypdf 未安装") from exc

    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"PDF 文件无法读取：{exc}") from exc

    page_texts = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PDF 第 {page_number} 页文本提取失败：{exc}") from exc

        normalized_page_text = normalize_document_text(page_text)
        if normalized_page_text:
            # 学习版先把页码写进文本，后续可以升级成真正的 source 页码字段。
            page_texts.append(f"第 {page_number} 页\n{normalized_page_text}")

    return "\n\n".join(page_texts).strip()


def read_csv_document(file_path: Path) -> str:
    # CSV 是结构化表格。这里先转成 Markdown 表格文本，后面就能复用已有的表格 chunk 切分逻辑。
    try:
        with file_path.open("r", encoding="utf-8-sig", newline="") as file:
            rows = [[normalize_csv_cell(cell) for cell in row] for row in csv.reader(file)]
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV 文件编码不是 UTF-8，暂时无法解析") from exc
    except csv.Error as exc:
        raise HTTPException(status_code=400, detail=f"CSV 格式解析失败：{exc}") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"读取 CSV 文件失败：{exc}") from exc

    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        return ""

    column_count = max(len(row) for row in rows)
    header = normalize_csv_row(rows[0], column_count, use_default_names=True)
    data_rows = [normalize_csv_row(row, column_count) for row in rows[1:]]

    table_lines = [
        build_markdown_table_line(header),
        build_markdown_table_line(["---"] * column_count),
    ]
    table_lines.extend(build_markdown_table_line(row) for row in data_rows)
    return "\n".join(table_lines)


def read_document_text(file_path: Path, file_type: str) -> str:
    # 统一入口让 api.py 不需要知道每种文件应该怎么读；它只负责传入文件类型。
    if file_type == ".pdf":
        return read_pdf_document(file_path)
    if file_type == ".csv":
        return read_csv_document(file_path)

    return read_text_document(file_path)


def normalize_document_text(text: str) -> str:
    # 不同系统换行符不同，统一成 \n 后，chunk 切分更稳定。
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def normalize_csv_row(row: List[str], column_count: int, use_default_names: bool = False) -> List[str]:
    normalized_row = list(row[:column_count])
    while len(normalized_row) < column_count:
        normalized_row.append("")

    if use_default_names:
        return [cell if cell else f"列{index}" for index, cell in enumerate(normalized_row, start=1)]
    return normalized_row


def normalize_csv_cell(cell: str) -> str:
    # Markdown 表格用 | 分隔列，所以单元格里的 | 要转义，换行也要压成空格。
    return normalize_document_text(str(cell)).replace("|", "\\|").replace("\n", " ")


def build_markdown_table_line(cells: List[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def split_document_into_chunks(text: str, file_type: str) -> List[str]:
    # 不同文件类型适合不同切分方式。
    # Markdown 有标题、表格、代码块等结构，所以优先走结构感知切分；普通 txt 继续用固定长度切分。
    if file_type == ".pdf":
        return split_pdf_text_into_chunks(text)
    if file_type in {".md", ".csv"}:
        return split_markdown_into_chunks(text)

    return split_text_into_chunks(text)


def split_pdf_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    # PDF 学习版切分策略：先按页拆开，再在每一页内部做固定长度切分。
    # 这样可以避免一个 chunk 同时混入第 1 页和第 2 页，sources 的页码也更稳定。
    page_blocks = split_pdf_text_into_page_blocks(text)
    chunks = []

    for page_number, page_content in page_blocks:
        page_heading = f"第 {page_number} 页" if page_number is not None else ""
        page_text = f"{page_heading}\n{page_content}".strip() if page_heading else page_content
        if len(page_text) <= chunk_size:
            chunks.append(page_text)
            continue

        available_size = chunk_size - len(page_heading) - 1 if page_heading else chunk_size
        available_size = max(available_size, 1)
        safe_overlap = min(chunk_overlap, max(available_size - 1, 0))
        page_chunks = split_text_into_chunks(
            page_content,
            chunk_size=available_size,
            chunk_overlap=safe_overlap,
        )

        for page_chunk in page_chunks:
            chunks.append(f"{page_heading}\n{page_chunk}".strip() if page_heading else page_chunk)

    return chunks


def split_pdf_text_into_page_blocks(text: str) -> List[Tuple[Optional[int], str]]:
    # read_pdf_document 会生成 “第 N 页” 标记；这里用它把 PDF 文本重新拆成页级 block。
    normalized_text = normalize_document_text(text)
    if not normalized_text:
        return []

    page_heading_pattern = re.compile(r"^第\s*(\d+)\s*页$", re.MULTILINE)
    matches = list(page_heading_pattern.finditer(normalized_text))
    if not matches:
        return [(None, normalized_text)]

    page_blocks = []
    for index, match in enumerate(matches):
        page_number = int(match.group(1))
        content_start = match.end()
        content_end = matches[index + 1].start() if index + 1 < len(matches) else len(normalized_text)
        page_content = normalize_document_text(normalized_text[content_start:content_end])
        if page_content:
            page_blocks.append((page_number, page_content))

    return page_blocks


def split_markdown_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    # Markdown 智能切分 v1：先按结构拆成 blocks，再把 blocks 合并成不超过 chunk_size 的 chunks。
    blocks = split_markdown_into_blocks(text)
    return merge_markdown_blocks_into_chunks(
        blocks=blocks,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def split_markdown_into_blocks(text: str) -> List[str]:
    # block 是比 chunk 更小的结构单元，例如一个标题段、一段正文、一张 Markdown 表格或一个代码块。
    # 先识别 block，再合并成 chunk，可以减少“表格被切一半”的情况。
    lines = text.strip().split("\n")
    blocks = []
    current_lines = []
    current_type = None
    in_code_block = False

    def flush_current_block() -> None:
        nonlocal current_lines, current_type
        block = "\n".join(current_lines).strip()
        if block:
            blocks.append(block)
        current_lines = []
        current_type = None

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()

        if stripped.startswith(MARKDOWN_FENCE_PREFIX):
            if not in_code_block:
                flush_current_block()
                current_lines.append(line)
                current_type = "code"
                in_code_block = True
            else:
                current_lines.append(line)
                flush_current_block()
                in_code_block = False
            continue

        if in_code_block:
            current_lines.append(line)
            continue

        if not stripped:
            flush_current_block()
            continue

        if is_markdown_heading(stripped):
            flush_current_block()
            current_lines.append(line)
            current_type = "heading"
            continue

        if is_markdown_table_line(stripped):
            if current_type != "table":
                flush_current_block()
                current_type = "table"
            current_lines.append(line)
            continue

        if current_type == "table":
            flush_current_block()

        current_lines.append(line)
        if current_type is None:
            current_type = "paragraph"

    flush_current_block()
    return blocks


def is_markdown_heading(stripped_line: str) -> bool:
    # Markdown 标题通常以 # 开头，例如 ## 项目说明。
    return stripped_line.startswith("#")


def is_markdown_table_line(stripped_line: str) -> bool:
    # 学习版只识别最常见的 Markdown 表格行：以 | 开头，或中间有 “ | ”。
    return (
        stripped_line.startswith("|")
        and "|" in stripped_line[1:]
    ) or " | " in stripped_line


def merge_markdown_blocks_into_chunks(
    blocks: List[str],
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    # 把结构块合并成 chunk。合并时尽量不拆 block，只有单个 block 本身太长时才退回固定长度切分。
    chunks = []
    current_chunk = ""

    for block in blocks:
        if len(block) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""
            if is_markdown_table_block(block):
                chunks.extend(split_markdown_table_block(block, chunk_size=chunk_size))
                continue
            chunks.extend(
                split_text_into_chunks(
                    block,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
            continue

        if is_markdown_heading_block(block) and current_chunk:
            chunks.append(current_chunk)
            current_chunk = block
            continue

        candidate = block if not current_chunk else f"{current_chunk}\n\n{block}"
        if len(candidate) <= chunk_size:
            current_chunk = candidate
            continue

        if current_chunk:
            chunks.append(current_chunk)
        current_chunk = block

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def is_markdown_table_block(block: str) -> bool:
    # 一个表格 block 至少应该包含两行表格行：表头 + 分隔行/数据行。
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    return len(lines) >= 2 and all(is_markdown_table_line(line) for line in lines[:2])


def split_markdown_table_block(block: str, chunk_size: int) -> List[str]:
    # 长表格不能按固定字符硬切，否则会破坏行和列含义。
    # 这里按数据行分组，并且每个分组都带上表头和分隔行。
    lines = [line.rstrip() for line in block.splitlines() if line.strip()]
    if len(lines) <= 2:
        return [block.strip()]

    header_lines = lines[:2]
    data_lines = lines[2:]
    chunks = []
    current_data_lines = []

    for data_line in data_lines:
        candidate_data_lines = current_data_lines + [data_line]
        candidate = build_markdown_table_chunk(header_lines, candidate_data_lines)
        if len(candidate) <= chunk_size:
            current_data_lines = candidate_data_lines
            continue

        if current_data_lines:
            chunks.append(build_markdown_table_chunk(header_lines, current_data_lines))
            current_data_lines = [data_line]
            continue

        # 单行数据本身就过长时，保留表头后再用固定长度兜底。
        chunks.extend(split_oversized_markdown_table_row(header_lines, data_line, chunk_size))
        current_data_lines = []

    if current_data_lines:
        chunks.append(build_markdown_table_chunk(header_lines, current_data_lines))

    return chunks


def build_markdown_table_chunk(header_lines: List[str], data_lines: List[str]) -> str:
    # 每个表格 chunk 都保留表头，避免模型只看到数据行却不知道列含义。
    return "\n".join(header_lines + data_lines).strip()


def split_oversized_markdown_table_row(
    header_lines: List[str],
    data_line: str,
    chunk_size: int,
) -> List[str]:
    # 极端情况下，一行表格数据可能非常长；此时只能退回固定长度切分。
    # 仍然把表头放在前面，让每个兜底 chunk 保留基本列语义。
    prefix = "\n".join(header_lines).strip()
    available_size = max(chunk_size - len(prefix) - 2, 1)
    row_parts = split_text_into_chunks(data_line, chunk_size=available_size, chunk_overlap=0)
    return [f"{prefix}\n{part}".strip() for part in row_parts]


def is_markdown_heading_block(block: str) -> bool:
    # 合并 chunk 时避免把新标题塞到上一个 chunk 的末尾。
    # 标题更适合和它后面的正文一起出现，方便检索结果保留上下文。
    first_line = block.strip().splitlines()[0] if block.strip() else ""
    return is_markdown_heading(first_line.strip())


def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    # 固定长度切分是学习版实现：简单、可控，方便你先理解 chunk 的作用。
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")

    normalized_text = text.strip()
    if not normalized_text:
        return []

    chunks = []
    start = 0
    while start < len(normalized_text):
        end = start + chunk_size
        chunk = normalized_text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(normalized_text):
            break

        # overlap 让相邻 chunk 保留一小段重复内容，降低句子被硬切断造成的信息丢失。
        start = end - chunk_overlap

    return chunks


def build_chunk_rows(
    doc_id: str,
    source: str,
    chunks: List[str],
    created_at: str,
    file_type: str = "",
) -> List[dict]:
    rows = []
    for index, content in enumerate(chunks, start=1):
        rows.append(
            {
                "chunk_id": f"{doc_id}_chunk_{index:04d}",
                "doc_id": doc_id,
                "chunk_index": index,
                "content": content,
                "source": source,
                "created_at": created_at,
                "metadata": build_chunk_metadata(
                    source=source,
                    file_type=file_type,
                    content=content,
                    chunk_index=index,
                ),
            }
        )

    return rows


def build_chunk_metadata(source: str, file_type: str, content: str, chunk_index: int) -> Dict[str, Any]:
    # metadata 是结构化来源信息；后续 sources 可以直接读它，而不是从正文里反复猜。
    source_type = infer_source_type(source=source, file_type=file_type)
    metadata: Dict[str, Any] = {
        "source": source,
        "source_type": source_type,
        "chunk_index": chunk_index,
    }

    page_number = extract_pdf_page_number(content)
    if page_number is not None:
        metadata["page_number"] = page_number

    section_title = extract_section_title(content)
    if section_title:
        metadata["section_title"] = section_title

    return metadata


def infer_source_type(source: str, file_type: str = "") -> str:
    suffix = (file_type or Path(source).suffix).lower()
    if suffix == ".md":
        return "markdown"
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".csv":
        return "csv"
    if suffix == ".txt":
        return "text"
    return "unknown"


def extract_pdf_page_number(content: str) -> Optional[int]:
    match = re.search(r"第\s*(\d+)\s*页", content)
    if match is None:
        return None

    return int(match.group(1))


def extract_section_title(content: str) -> Optional[str]:
    for line in content.splitlines():
        stripped_line = line.strip()
        if not stripped_line.startswith("#"):
            continue

        title = stripped_line.lstrip("#").strip()
        if title:
            return title

    return None


def index_chunks_to_chroma(document: KnowledgeDocumentItem, chunks: List[KnowledgeChunkItem]) -> int:
    # 这里把 SQLite 里的 chunk 转成 LangChain Document，再写入 Chroma。
    # Document.page_content 是正文，Document.metadata 是页码、标题、来源类型等追溯信息。
    vector_store = get_knowledge_chroma_store(require_embedding=True)
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    documents = build_chroma_documents(document=document, chunks=chunks)

    # 重新索引同一份文档时，先删除旧向量，再写入新向量，避免向量库里出现重复 chunk。
    delete_knowledge_vectors(chunk_ids)
    vector_store.add_documents(documents=documents, ids=chunk_ids)

    persist = getattr(vector_store, "persist", None)
    if callable(persist):
        persist()

    return len(documents)


def build_chroma_documents(
    document: KnowledgeDocumentItem,
    chunks: List[KnowledgeChunkItem],
) -> list:
    # 放在函数内部导入，避免基础上传、解析、测试被 LangChain Document 的导入影响。
    from langchain_core.documents import Document

    documents = []
    for chunk in chunks:
        metadata = {
            "chunk_id": chunk.chunk_id,
            "doc_id": document.doc_id,
            "chunk_index": chunk.chunk_index,
            "source": document.filename,
            "scope_type": document.scope_type or "global",
            "scope_id": document.scope_id or "",
            **(chunk.metadata or {}),
        }
        documents.append(
            Document(
                page_content=chunk.content,
                metadata=sanitize_chroma_metadata(metadata),
            )
        )

    return documents


def sanitize_chroma_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    # Chroma metadata 只适合保存简单标量；None 或复杂对象要过滤/转成字符串。
    sanitized = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
            continue
        sanitized[key] = str(value)

    return sanitized


def delete_knowledge_vectors(chunk_ids: List[str], ignore_errors: bool = False) -> None:
    if not chunk_ids:
        return

    try:
        # 删除向量不需要重新计算 Embedding，所以这里使用 require_embedding=False。
        vector_store = get_knowledge_chroma_store(require_embedding=False)
        vector_store.delete(ids=chunk_ids)

        persist = getattr(vector_store, "persist", None)
        if callable(persist):
            persist()
    except Exception:
        if ignore_errors:
            return
        raise


def search_chunks_from_chroma(
    query: str,
    top_k: int,
    scope_type: str = "global",
    scope_id: str = "",
) -> List[KnowledgeVectorSearchItem]:
    vector_store = get_knowledge_chroma_store(require_embedding=True)
    results = vector_store.similarity_search_with_score(
        query=query,
        k=top_k,
        filter=build_chroma_scope_filter(scope_type=scope_type, scope_id=scope_id),
    )

    items = []
    for document, distance in results:
        metadata = document.metadata or {}
        items.append(
            KnowledgeVectorSearchItem(
                chunk_id=str(metadata.get("chunk_id", "")),
                doc_id=str(metadata.get("doc_id", "")),
                chunk_index=parse_int_metadata(metadata.get("chunk_index")),
                content=document.page_content,
                source=str(metadata.get("source", "")),
                distance=round(float(distance), 6),
                metadata=extract_chunk_metadata_from_chroma(metadata),
            )
        )

    return items


def extract_chunk_metadata_from_chroma(metadata: dict) -> Dict[str, Any]:
    excluded_keys = {"chunk_id", "doc_id"}
    return {key: value for key, value in metadata.items() if key not in excluded_keys}


def build_chroma_scope_filter(scope_type: str, scope_id: str) -> dict:
    # Chroma 的 filter 会在向量相似度排序前先限制候选范围。
    # 群聊检索允许 global + 当前群；其它群的向量不会参与召回。
    normalized_scope_type = (scope_type or "global").strip()
    normalized_scope_id = (scope_id or "").strip()
    if normalized_scope_type == "group" and normalized_scope_id:
        return {
            "$or": [
                {"scope_type": "global"},
                {"$and": [{"scope_type": "group"}, {"scope_id": normalized_scope_id}]},
            ]
        }

    return {"scope_type": "global"}


def parse_int_metadata(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def resolve_storage_path(storage_path: str) -> Path:
    # 数据库中正常保存的是相对路径；如果测试或特殊部署保存了绝对路径，也兼容处理。
    file_path = Path(storage_path)
    if file_path.is_absolute():
        return file_path
    return BASE_DIR / file_path


def format_storage_path(storage_path: Path) -> str:
    # 正常运行时保存相对路径，方便项目迁移；测试或特殊部署路径不在项目内时，则退回绝对路径。
    try:
        return storage_path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return storage_path.as_posix()
