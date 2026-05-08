import json
import sqlite3
from pathlib import Path
from typing import List, Optional

from schemas import KnowledgeChunkItem, KnowledgeDocumentItem


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
METADATA_DB_PATH = DATA_DIR / "metadata.db"


def ensure_knowledge_storage() -> None:
    # 第一次调用上传接口时创建目录和表，避免你手动准备 data/uploads 与 metadata.db。
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_documents (
                doc_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                file_md5 TEXT NOT NULL DEFAULT '',
                scope_type TEXT NOT NULL DEFAULT 'global',
                scope_id TEXT NOT NULL DEFAULT '',
                storage_path TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        # 旧数据库里可能还没有 file_md5 / scope / metadata 这些新列。
        # 必须先补列，再创建依赖这些列的索引，否则 SQLite 会报 no such column。
        ensure_knowledge_documents_file_md5_column(conn)
        ensure_knowledge_documents_scope_columns(conn)
        ensure_knowledge_chunks_metadata_column(conn)
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_knowledge_documents_file_md5_type
            ON knowledge_documents (file_md5, file_type, scope_type, scope_id)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_knowledge_documents_scope
            ON knowledge_documents (scope_type, scope_id)
            """
        )
        conn.commit()


def ensure_knowledge_documents_file_md5_column(conn: sqlite3.Connection) -> None:
    # 兼容旧数据库：如果 knowledge_documents 已经存在但没有 file_md5，就补一列。
    # file_md5 是文件内容指纹，用来识别重复上传，避免重复解析和重复向量化。
    columns = conn.execute("PRAGMA table_info(knowledge_documents)").fetchall()
    column_names = {column[1] for column in columns}
    if "file_md5" not in column_names:
        conn.execute("ALTER TABLE knowledge_documents ADD COLUMN file_md5 TEXT NOT NULL DEFAULT ''")


def ensure_knowledge_documents_scope_columns(conn: sqlite3.Connection) -> None:
    # scope_type/scope_id 是群知识库隔离的核心字段。
    # 旧数据统一视为 global，保证历史文档仍然可以被普通知识库检索到。
    columns = conn.execute("PRAGMA table_info(knowledge_documents)").fetchall()
    column_names = {column[1] for column in columns}
    if "scope_type" not in column_names:
        conn.execute("ALTER TABLE knowledge_documents ADD COLUMN scope_type TEXT NOT NULL DEFAULT 'global'")
    if "scope_id" not in column_names:
        conn.execute("ALTER TABLE knowledge_documents ADD COLUMN scope_id TEXT NOT NULL DEFAULT ''")


def ensure_knowledge_chunks_metadata_column(conn: sqlite3.Connection) -> None:
    # 兼容旧数据库：如果 knowledge_chunks 已经存在但没有 metadata，就补一列。
    columns = conn.execute("PRAGMA table_info(knowledge_chunks)").fetchall()
    column_names = {column[1] for column in columns}
    if "metadata" not in column_names:
        conn.execute("ALTER TABLE knowledge_chunks ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")


def insert_knowledge_document(document: dict) -> None:
    # 使用参数化 SQL，而不是把字符串拼进 SQL，可以避免 SQL 注入和特殊字符导致的语法错误。
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO knowledge_documents (
                doc_id, filename, file_type, file_size, file_md5, scope_type, scope_id, storage_path, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document["doc_id"],
                document["filename"],
                document["file_type"],
                document["file_size"],
                document.get("file_md5", ""),
                document.get("scope_type", "global"),
                document.get("scope_id", ""),
                document["storage_path"],
                document["status"],
                document["created_at"],
            ),
        )
        conn.commit()


def query_knowledge_documents(scope_type: str = "", scope_id: str = "") -> List[KnowledgeDocumentItem]:
    # row_factory 让 SQLite 查询结果可以像字典一样按字段名读取，避免依赖列下标。
    where_sql, params = build_scope_where_clause(scope_type=scope_type, scope_id=scope_id, table_alias="")
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT
                doc_id,
                filename,
                file_type,
                file_size,
                file_md5,
                scope_type,
                scope_id,
                storage_path,
                status,
                created_at
            FROM knowledge_documents
            {where_sql}
            ORDER BY created_at DESC
            """,
            params,
        ).fetchall()

    return [KnowledgeDocumentItem(**dict(row)) for row in rows]


def get_knowledge_document(doc_id: str) -> Optional[KnowledgeDocumentItem]:
    # 删除前先查一遍数据库，是为了拿到 storage_path 和 filename，同时判断文档是否存在。
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT
                doc_id,
                filename,
                file_type,
                file_size,
                file_md5,
                scope_type,
                scope_id,
                storage_path,
                status,
                created_at
            FROM knowledge_documents
            WHERE doc_id = ?
            """,
            (doc_id,),
        ).fetchone()

    if row is None:
        return None

    return KnowledgeDocumentItem(**dict(row))


def get_knowledge_document_by_file_md5(
    file_md5: str,
    file_type: str,
    scope_type: str = "global",
    scope_id: str = "",
) -> Optional[KnowledgeDocumentItem]:
    # 文件指纹和文件类型都相同，才复用已有文档。
    # 只比较 MD5 可能会误复用不同后缀的文件，而不同文件类型的解析规则可能不一样。
    if not file_md5:
        return None

    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT
                doc_id,
                filename,
                file_type,
                file_size,
                file_md5,
                scope_type,
                scope_id,
                storage_path,
                status,
                created_at
            FROM knowledge_documents
            WHERE file_md5 = ? AND file_type = ? AND scope_type = ? AND scope_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (file_md5, file_type, scope_type, scope_id),
        ).fetchone()

    if row is None:
        return None

    return KnowledgeDocumentItem(**dict(row))


def delete_knowledge_document_metadata(doc_id: str) -> None:
    # 只删除文档元数据；文件、chunks、向量由调用方按业务流程单独处理。
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.execute("DELETE FROM knowledge_documents WHERE doc_id = ?", (doc_id,))
        conn.commit()


def delete_knowledge_chunks(doc_id: str) -> None:
    # 删除文档时也要删除 chunks，否则数据库里会留下已经没有原文档的片段。
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.execute("DELETE FROM knowledge_chunks WHERE doc_id = ?", (doc_id,))
        conn.commit()


def update_knowledge_document_status(doc_id: str, status: str) -> None:
    # 文档状态让前端和学习者都能看懂处理进度：uploaded -> parsed -> indexed。
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.execute(
            "UPDATE knowledge_documents SET status = ? WHERE doc_id = ?",
            (status, doc_id),
        )
        conn.commit()


def replace_knowledge_chunks_and_mark_parsed(doc_id: str, chunk_rows: List[dict]) -> None:
    # 重新解析时先删旧 chunk，再插入新 chunk，避免同一文档重复解析后数据翻倍。
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.execute("DELETE FROM knowledge_chunks WHERE doc_id = ?", (doc_id,))
        conn.executemany(
            """
            INSERT INTO knowledge_chunks (
                chunk_id, doc_id, chunk_index, content, source, created_at, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["chunk_id"],
                    row["doc_id"],
                    row["chunk_index"],
                    row["content"],
                    row["source"],
                    row["created_at"],
                    dump_chunk_metadata(row.get("metadata", {})),
                )
                for row in chunk_rows
            ],
        )
        conn.execute(
            "UPDATE knowledge_documents SET status = ? WHERE doc_id = ?",
            ("parsed", doc_id),
        )
        conn.commit()


def query_knowledge_chunks(doc_id: str) -> List[KnowledgeChunkItem]:
    # chunk_index 升序可以恢复原文顺序，便于你检查切分是否合理。
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                chunk_id,
                chunk_index,
                content,
                source,
                created_at,
                metadata
            FROM knowledge_chunks
            WHERE doc_id = ?
            ORDER BY chunk_index ASC
            """,
            (doc_id,),
        ).fetchall()

    return [build_knowledge_chunk_item(row) for row in rows]


def get_knowledge_chunk_by_index(doc_id: str, chunk_index: int) -> Optional[KnowledgeChunkItem]:
    # 相邻 chunk 补全会用到这个函数：检索命中第 N 段时，顺手查第 N+1 段。
    # 这样可以缓解表格、长句子被固定长度切分截断的问题。
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT
                chunk_id,
                chunk_index,
                content,
                source,
                created_at,
                metadata
            FROM knowledge_chunks
            WHERE doc_id = ? AND chunk_index = ?
            """,
            (doc_id, chunk_index),
        ).fetchone()

    if row is None:
        return None

    return build_knowledge_chunk_item(row)


def query_all_knowledge_chunks_for_search(scope_type: str = "global", scope_id: str = "") -> List[dict]:
    # 学习版先从 SQLite 读取所有 chunks，在 Python 里计算简单分数。
    # 真实项目数据量大后，会换成向量数据库或全文索引。
    where_sql, params = build_accessible_scope_where_clause(scope_type=scope_type, scope_id=scope_id, table_alias="d")
    with sqlite3.connect(METADATA_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT
                c.chunk_id,
                c.doc_id,
                c.chunk_index,
                c.content,
                c.source,
                c.metadata,
                d.scope_type,
                d.scope_id
            FROM knowledge_chunks c
            JOIN knowledge_documents d ON c.doc_id = d.doc_id
            {where_sql}
            """,
            params,
        ).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        item["metadata"] = load_chunk_metadata(item.get("metadata"))
        results.append(item)

    return results


def build_knowledge_chunk_item(row: sqlite3.Row) -> KnowledgeChunkItem:
    item = dict(row)
    item["metadata"] = load_chunk_metadata(item.get("metadata"))
    return KnowledgeChunkItem(**item)


def build_scope_where_clause(scope_type: str, scope_id: str, table_alias: str = "") -> tuple[str, tuple]:
    normalized_scope_type = (scope_type or "").strip()
    normalized_scope_id = (scope_id or "").strip()
    if not normalized_scope_type:
        return "", ()

    prefix = f"{table_alias}." if table_alias else ""
    if normalized_scope_type == "global":
        return f"WHERE {prefix}scope_type = ?", ("global",)

    return f"WHERE {prefix}scope_type = ? AND {prefix}scope_id = ?", (
        normalized_scope_type,
        normalized_scope_id,
    )


def build_accessible_scope_where_clause(scope_type: str, scope_id: str, table_alias: str = "") -> tuple[str, tuple]:
    # 检索时默认查 global。群聊检索时查“global + 当前群”，但绝不查其它群。
    normalized_scope_type = (scope_type or "global").strip()
    normalized_scope_id = (scope_id or "").strip()
    prefix = f"{table_alias}." if table_alias else ""

    if normalized_scope_type == "group" and normalized_scope_id:
        return (
            f"WHERE ({prefix}scope_type = ? OR ({prefix}scope_type = ? AND {prefix}scope_id = ?))",
            ("global", "group", normalized_scope_id),
        )

    return f"WHERE {prefix}scope_type = ?", ("global",)


def dump_chunk_metadata(metadata: dict) -> str:
    return json.dumps(metadata or {}, ensure_ascii=False)


def load_chunk_metadata(metadata_text) -> dict:
    if not metadata_text:
        return {}

    try:
        value = json.loads(metadata_text)
    except (TypeError, json.JSONDecodeError):
        return {}

    return value if isinstance(value, dict) else {}
