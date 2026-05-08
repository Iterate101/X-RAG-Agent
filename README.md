# X-RAG Agent

X-RAG Agent 是一个独立的 FastAPI AI 服务，提供知识库管理、RAG 检索问答、Agent 调用、流式输出和自动评测能力。它可以单独运行，也可以作为 AI 服务接入 X-Chat Java 后端。

## 核心流程

```text
文档上传
-> MD5 文件指纹去重
-> 文档解析
-> chunk 切分
-> SQLite 保存文档和 chunk metadata
-> Chroma 构建向量索引
-> 用户提问
-> 关键词 + 向量混合检索
-> 证据门控
-> RAG 回答 / 无依据拒答
-> sources 来源引用
```

## 核心能力

- **知识库管理**：支持文档上传、列表查询、删除、解析、chunk 查询和索引构建。
- **多格式解析**：支持 `.txt`、`.md`、`.pdf`、`.csv`；PDF 以文本型 PDF 为主，不包含 OCR。
- **结构化切分**：Markdown 按标题结构切分，PDF 按页优先切分，CSV 转 Markdown 表格后切分。
- **文件去重**：同一作用域下相同内容和文件类型的文档会复用已有记录，减少重复解析和向量化。
- **作用域隔离**：支持 `global` 和 `group` 作用域；群检索只查全局知识库和当前群知识库。
- **混合检索**：关键词检索处理精确术语，向量检索处理语义相近问题，两路结果去重、归一化并排序。
- **证据门控**：按概念解释、精确事实、总结归纳等问题类型判断是否回答，降低无依据回答风险。
- **来源引用**：返回文件名、chunk、PDF 页码、Markdown 标题等来源信息。
- **Agent 工具**：公开版 Agent 只注册 `rag_summarize` 知识库检索工具，保持工具边界清晰。
- **自动评测**：提供评测集和脚本，用于检查命中率、来源引用、拒答效果和耗时。

## 项目结构

```text
X-RAG Agent/
  api.py                    # FastAPI 路由入口
  schemas.py                # Pydantic 请求/响应模型
  database.py               # SQLite 数据访问层
  knowledge_service.py      # 文档上传、解析、切分、索引
  rag_service.py            # 混合检索、证据门控、来源整理
  agent/
    react_agent.py          # LangChain Agent 封装
    tools/agent_tools.py    # Agent 工具定义
    tools/middleware.py     # Agent 调用日志和工具监控
  config/
    rag.yml                 # 模型和检索配置
    prompts.yml             # Prompt 路径配置
  prompts/
    main_prompt.txt         # Agent 系统提示词
  eval/
    rag_cases.json          # RAG 评测集
    run_eval.py             # 评测脚本
  tests/                    # 单元测试和接口级测试
```

本地运行会生成以下目录或文件，它们不提交到 Git：

```text
data/
chroma_db/
.venv/
venv/
__pycache__/
```

## 环境准备

建议使用 Python 3.10 或更高版本。

```powershell
cd "X-RAG Agent"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如需调用 DashScope / 通义千问模型，配置环境变量：

```powershell
$env:DASHSCOPE_API_KEY="你的 API Key"
```

模型名称在 `config/rag.yml` 中配置：

```yaml
chat_model_name: qwen3-max
embedding_model_name: text-embedding-v4
```

## 启动服务

```powershell
uvicorn api:app --reload
```

默认地址：

- 服务地址：`http://127.0.0.1:8000`
- OpenAPI 文档：`http://127.0.0.1:8000/docs`
- 健康检查：`GET /health`

## 主要 API

### 健康检查

```http
GET /health
```

### 文档上传

```http
POST /knowledge/upload
Content-Type: multipart/form-data
```

字段：

- `file`：上传文件
- `scope_type`：知识库作用域，可选 `global` 或 `group`
- `scope_id`：作用域 ID，群知识库时填写群 ID

### 文档列表

```http
GET /knowledge/list
```

### 文档解析

```http
POST /knowledge/{doc_id}/parse
```

解析过程会读取原始文件、提取文本、切分 chunks、写入 SQLite，并把文档状态更新为 `parsed`。

### 查看 chunks

```http
GET /knowledge/{doc_id}/chunks
```

### 构建索引

```http
POST /knowledge/{doc_id}/index
```

索引过程会读取已解析的 chunks，调用 Embedding 模型，并写入 Chroma。

### 关键词检索

```http
POST /knowledge/search
Content-Type: application/json
```

```json
{
  "query": "RAG 评测指标",
  "top_k": 5,
  "scope_type": "group",
  "scope_id": "G10001"
}
```

### 向量检索

```http
POST /knowledge/vector-search
Content-Type: application/json
```

```json
{
  "query": "为什么 RAG 需要拒答",
  "top_k": 5,
  "scope_type": "group",
  "scope_id": "G10001"
}
```

### RAG 问答

```http
POST /rag/ask
Content-Type: application/json
```

```json
{
  "question": "X-RAG Agent 的核心定位是什么？",
  "top_k": 3
}
```

### LLM RAG 问答

```http
POST /rag/ask/llm
Content-Type: application/json
```

### 流式 RAG 问答

```http
POST /rag/ask/stream
Content-Type: application/json
```

返回 NDJSON 事件，每一行是一个 JSON 对象。

### Agent 问答

```http
POST /agent/ask
Content-Type: application/json
```

```json
{
  "question": "请说明 X-RAG Agent 的核心能力和 RAG 主流程"
}
```

### 流式 Agent 问答

```http
POST /agent/ask/stream
Content-Type: application/json
```

示例事件：

```json
{"type":"delta","delta":"增量文本"}
{"type":"done","content":"完整回答"}
{"type":"error","message":"错误原因"}
```

### X-Chat 流式入口

```http
POST /chat/stream
Content-Type: application/json
```

```json
{
  "mode": "chat",
  "user_id": "10001",
  "message": "X-RAG Agent 怎么接入 X-Chat？",
  "context_messages": [],
  "scope_type": "group",
  "scope_id": "G10001"
}
```

该接口面向 X-Chat Java 后端，返回 NDJSON 事件：

```json
{"type":"tool_call","tool_name":"rag_summarize","display_name":"知识库检索","status":"start"}
{"type":"delta","delta":"回答片段"}
{"type":"tool_result","tool_name":"rag_summarize","display_name":"知识库检索","status":"success","summary":"命中 3 条知识库片段"}
{"type":"done","content":"完整回答"}
```

## 最小使用流程

1. 启动 FastAPI 服务。
2. 调用 `/knowledge/upload` 上传文档。
3. 调用 `/knowledge/{doc_id}/parse` 解析文档。
4. 调用 `/knowledge/{doc_id}/index` 构建索引。
5. 调用 `/rag/ask`、`/rag/ask/llm` 或 `/chat/stream` 发起问答。
6. 查看 `answer`、`sources`、`has_answer` 和工具事件。

## Sources 字段

RAG 回答会返回 `sources`，用于说明答案依据。

| 字段 | 说明 |
| --- | --- |
| `chunk_id` | chunk 唯一 ID |
| `doc_id` | 文档唯一 ID |
| `source` | 来源文件名 |
| `chunk_index` | chunk 在原文中的顺序 |
| `score` | 检索相关性分数 |
| `source_type` | 来源类型，例如 `markdown`、`pdf`、`csv`、`text` |
| `source_label` | 前端可展示的来源文本 |
| `page_number` | PDF 页码 |
| `section_title` | Markdown 标题 |

## 测试与评测

运行全部测试：

```powershell
python -B -m unittest discover -s tests
```

检查评测集格式：

```powershell
python -B eval\run_eval.py --dry-run
```

启动服务后运行评测：

```powershell
python -B eval\run_eval.py
```

当前测试覆盖文档切分、上传解析、索引构建、混合检索、证据门控、来源引用、群作用域隔离、Agent 协议和 X-Chat 流式入口。

## 设计边界

- PDF 解析只支持文本型 PDF，暂不包含 OCR。
- 证据门控采用规则式判断，不是通用语义判断系统。
- Chroma 和 SQLite 是两个存储系统，文档删除、重新解析和重新索引时需要保持一致性。
- 当前公开版 Agent 只保留知识库检索工具；新增工具需要同步补充实现、测试和工具事件。
- 大规模向量检索、多租户管理和高并发部署不在当前版本范围内。

## 后续方向

- 补充 Docker / Docker Compose。
- 优化流式 RAG 的模型输出体验。
- 增加 reranker 或更强的证据判断策略。
- 为更多工具调用补充统一事件协议和可观察性展示。
