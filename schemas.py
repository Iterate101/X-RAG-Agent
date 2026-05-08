from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# 这个枚举定义了 Java 后端可以请求的三种 AI 能力。
# 教学点：用 Enum 可以避免字符串散落在代码各处，写错 mode 时更容易被发现。
class ChatMode(str, Enum):
    CHAT = "chat"
    CONTEXT_QA = "context_qa"
    SUMMARY = "summary"


# Java 后端传来的单条聊天上下文。
# Pydantic 的 BaseModel 会自动做 JSON 解析和字段校验。
class ContextMessage(BaseModel):
    # role 用来粗略表示这句话是“当前用户”还是“对方/助手”说的。
    role: str = Field(default="user")
    # sender 保留真实昵称，方便模型理解多人聊天中谁说了什么。
    sender: Optional[str] = None
    # content 是消息正文，AI 真正要阅读的内容。
    content: str
    # timestamp 暂时不参与逻辑，但保留后续做时间线总结的可能。
    timestamp: Optional[int] = None


# Java 调用 /chat/stream 时的完整请求体。
class ChatStreamRequest(BaseModel):
    # mode 决定使用普通问答、上下文问答还是总结。
    mode: ChatMode = ChatMode.CHAT
    # user_id 是 X-Chat 当前用户，后续如果要做个性化可用到。
    user_id: str
    # message 是用户本次输入；summary 模式下可以为空。
    message: Optional[str] = None
    # context_messages 是最近聊天记录，普通 chat 模式下可以为空。
    context_messages: List[ContextMessage] = Field(default_factory=list)
    # scope_type/scope_id 用来告诉 RAG 当前应该查哪个知识库范围。
    # 例如群聊里是 scope_type=group、scope_id=群 ID；普通 AI 私聊默认查 global。
    scope_type: str = "global"
    scope_id: str = ""


class AgentAskRequest(BaseModel):
    # question 是用户交给 Agent 的任务或问题。
    # 当前公开版 Agent 只保留知识库检索工具，避免未实现工具进入项目主线。
    question: str


class AgentAskResponse(BaseModel):
    # question 返回清洗后的问题，方便调用方确认本次真正执行的任务。
    question: str
    # answer 是 Agent 最终整理出来的自然语言回答。
    answer: str
    # agent_type 标记当前使用的是已有 LangChain Agent，而不是学习版规则分发器。
    agent_type: str = "langchain_agent"


class KnowledgeUploadResponse(BaseModel):
    # doc_id 是服务端生成的文档唯一编号，后面 chunk、向量、删除都会靠它关联。
    doc_id: str
    # filename 保留用户上传时的原始文件名，方便前端展示。
    filename: str
    # file_type 是统一转成小写后的文件后缀，例如 .pdf。
    file_type: str
    # file_size 是文件真实写入后的字节数，用来展示和限制大文件。
    file_size: int
    # status 表示文档当前处理阶段；第一版只做到 uploaded。
    status: str
    # file_md5 是文件内容指纹，用来识别重复上传，避免重复解析和重复向量化。
    file_md5: str = ""
    # reused_existing 表示本次上传命中了已有文件指纹缓存，返回的是已有文档。
    reused_existing: bool = False
    # duplicate_of_doc_id 指向被复用的已有文档；非重复上传时为 None。
    duplicate_of_doc_id: Optional[str] = None
    # created_at 记录上传时间，后续列表接口会用它排序。
    created_at: str
    # scope_type/scope_id 表示这份文档属于全局知识库还是某个群知识库。
    scope_type: str = "global"
    scope_id: str = ""


class KnowledgeDocumentItem(BaseModel):
    # 列表项返回的是数据库里保存的文档元数据，不返回真实文件内容。
    doc_id: str
    filename: str
    file_type: str
    file_size: int
    file_md5: str = ""
    storage_path: str
    status: str
    created_at: str
    scope_type: str = "global"
    scope_id: str = ""


class KnowledgeListResponse(BaseModel):
    # items 是当前查询到的文档列表；没有文档时返回空数组。
    items: List[KnowledgeDocumentItem]
    # total 方便前端显示数量，也为后续分页功能预留位置。
    total: int


class KnowledgeDeleteResponse(BaseModel):
    # 删除成功后返回 doc_id，前端可以据此从列表中移除对应项。
    doc_id: str
    # filename 用来给用户展示“已删除哪个文件”。
    filename: str
    # deleted 明确表达删除结果，方便前端判断。
    deleted: bool


class KnowledgeParseResponse(BaseModel):
    # doc_id 告诉前端这次解析的是哪份文档。
    doc_id: str
    # filename 方便前端展示“哪份文档解析成功”。
    filename: str
    # status 解析成功后会更新成 parsed，表示后续可以继续做向量化。
    status: str
    # chunk_count 表示这份文档被切成了多少个文本片段。
    chunk_count: int


class KnowledgeIndexResponse(BaseModel):
    # doc_id 告诉前端这次构建索引的是哪份文档。
    doc_id: str
    # filename 方便前端展示“哪份文档已经完成向量化”。
    filename: str
    # status 更新成 indexed，表示这份文档已经可以参与向量检索。
    status: str
    # chunk_count 是准备写入向量库的 chunk 数量。
    chunk_count: int
    # indexed_count 是实际写入 Chroma 的向量数量。
    indexed_count: int
    # collection_name 是 Chroma 集合名，方便调试时确认数据写到哪里。
    collection_name: str
    # persist_directory 是 Chroma 本地持久化目录。
    persist_directory: str


class KnowledgeChunkItem(BaseModel):
    # chunk_id 是单个文本片段的唯一编号，后续写入向量库时也会用到。
    chunk_id: str
    # chunk_index 表示片段在原文中的顺序，前端展示时要按它排序。
    chunk_index: int
    # content 是切分后的真实文本内容。
    content: str
    # source 记录来源文件名，后续 RAG 引用来源时会用到。
    source: str
    # created_at 记录这个 chunk 是什么时候生成的。
    created_at: str
    # metadata 保存页码、章节标题、来源类型等结构化追溯信息。
    metadata: Dict[str, Any] = Field(default_factory=dict)


class KnowledgeChunksResponse(BaseModel):
    # doc_id 和 filename 让前端知道这些片段属于哪份文档。
    doc_id: str
    filename: str
    # items 是当前文档的 chunk 列表；文档还没解析时可以是空数组。
    items: List[KnowledgeChunkItem]
    # total 是 chunk 数量，方便前端展示和后续做分页。
    total: int


class KnowledgeSearchRequest(BaseModel):
    # query 是用户输入的问题或关键词；后端会用它去匹配 chunks。
    query: str
    # top_k 限制返回结果数量，避免一次返回太多 chunk。
    top_k: int = Field(default=5, ge=1, le=20)
    # 检索作用域。默认只查 global；群聊可以传 group + 群 ID。
    scope_type: str = "global"
    scope_id: str = ""


class KnowledgeSearchItem(BaseModel):
    # 搜索结果比普通 chunk 多了 doc_id 和 score，方便后续 RAG 使用。
    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    source: str
    score: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


class KnowledgeSearchResponse(BaseModel):
    # 返回清洗后的 query，方便前端确认实际搜索内容。
    query: str
    items: List[KnowledgeSearchItem]
    total: int


class KnowledgeVectorSearchItem(BaseModel):
    # 向量检索结果同样要保留 chunk_id，方便后续 RAG 引用来源。
    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    source: str
    # Chroma 返回的是 distance（距离），通常数值越小表示越相似。
    distance: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class KnowledgeVectorSearchResponse(BaseModel):
    # 返回清洗后的 query，方便前端确认实际搜索内容。
    query: str
    items: List[KnowledgeVectorSearchItem]
    total: int


class KnowledgeDebugSearchResponse(BaseModel):
    # 调试接口不直接生成答案，而是把 RAG 检索链路拆开给前端看。
    query: str
    scope_type: str
    scope_id: str
    top_k: int
    # keyword_terms 是关键词检索实际使用的词，方便排查“为什么搜不到”。
    keyword_terms: List[str]
    # guard_terms 是证据门禁关注的核心词，例如 netty、RAG、IP。
    guard_terms: List[str]
    # strict_terms 是更严格的事实类词，例如生产环境、IP。
    strict_terms: List[str]
    # question_type 表示本次问题使用哪一种证据判断策略。
    question_type: str = "general"
    # question_type_label 是前端直接展示的问题类型名称。
    question_type_label: str = "普通问题"
    # evidence_rule 说明当前类型的证据判断规则。
    evidence_rule: str = ""
    # evidence_reason 说明这次为什么通过或不通过证据判断。
    evidence_reason: str = ""
    # keyword_items 展示 SQLite 关键词检索结果。
    keyword_items: List[KnowledgeSearchItem]
    # vector_items 展示 Chroma 向量检索结果。
    vector_items: List[KnowledgeVectorSearchItem]
    # final_items 是当前 RAG 最终会交给大模型的片段。
    final_items: List[KnowledgeSearchItem]
    # decision 用一句机器可读的短文本表示最终走了哪条分支。
    decision: str
    # decision_label 是给前端直接展示的人类可读解释。
    decision_label: str
    # has_answer 表示当前检索是否认为有足够依据进入回答阶段。
    has_answer: bool
    # vector_has_evidence 表示向量结果是否通过证据门禁；向量检索失败时为空。
    vector_has_evidence: Optional[bool] = None
    # fallback_to_keyword 表示本次是否从向量检索回退到了关键词检索。
    fallback_to_keyword: bool = False
    # vector_error 保留向量库异常信息，方便排查索引或 Embedding 配置。
    vector_error: Optional[str] = None


class RagAskRequest(BaseModel):
    # question 是用户真正想问知识库的问题。
    question: str
    # top_k 表示最多使用几个相关 chunk 来组织回答，学习版先限制在 1 到 10。
    top_k: int = Field(default=3, ge=1, le=10)
    # RAG 问答的知识库作用域。默认 global，群知识库可传 group + 群 ID。
    scope_type: str = "global"
    scope_id: str = ""


class RagSourceItem(BaseModel):
    # sources 不放完整 content，只放可追溯字段，方便前端展示引用来源。
    chunk_id: str
    doc_id: str
    source: str
    chunk_index: int
    score: int
    # source_type 帮前端判断来源是 Markdown、PDF、CSV 还是普通文本。
    source_type: str
    # source_label 是给前端直接展示的友好来源，例如 demo.pdf 第 1 页。
    source_label: str
    # PDF 来源可以带页码；没有页码时为 None。
    page_number: Optional[int] = None
    # Markdown 来源可以带章节标题；没有标题时为 None。
    section_title: Optional[str] = None


class RagAskResponse(BaseModel):
    # question 返回清洗后的问题，方便前端确认本次实际提问内容。
    question: str
    # answer 是学习版拼接出的回答草稿，后面会替换成大模型生成结果。
    answer: str
    # sources 是本次回答依据的 chunk 列表。
    sources: List[RagSourceItem]
    # has_answer 表示是否找到了知识库依据；没有依据时不能编造答案。
    has_answer: bool
