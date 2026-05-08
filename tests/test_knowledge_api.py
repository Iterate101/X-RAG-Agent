import sys
import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import api
import database
from fastapi.testclient import TestClient


def build_simple_pdf_bytes(text: str) -> bytes:
    # 测试里不用额外引入 PDF 生成库，直接拼一个最小可读 PDF。
    # pypdf 可以从这个 PDF 的文本流里提取英文内容，足够验证“PDF 进入解析链路”。
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT\n/F1 24 Tf\n100 700 Td\n({safe_text}) Tj\nET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
    ]

    pdf = b"%PDF-1.4\n"
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{index} 0 obj\n".encode("ascii") + obj + b"\nendobj\n"

    xref_offset = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    pdf += b"0000000000 65535 f \n"
    for offset in offsets:
        pdf += f"{offset:010d} 00000 n \n".encode("ascii")

    pdf += (
        b"trailer\n"
        + f"<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode("ascii")
        + b"startxref\n"
        + str(xref_offset).encode("ascii")
        + b"\n%%EOF\n"
    )
    return pdf


class KnowledgeApiTests(unittest.TestCase):
    def setUp(self):
        # 接口测试会真的调用上传和数据库逻辑，所以这里用临时目录隔离真实项目数据。
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_data_dir = Path(self.temp_dir.name) / "data"
        self.test_upload_dir = self.test_data_dir / "uploads"
        self.test_db_path = self.test_data_dir / "metadata.db"

        # 保存原始路径，测试结束后恢复，避免影响其它测试或本地调试。
        self.original_database_data_dir = database.DATA_DIR
        self.original_database_upload_dir = database.UPLOAD_DIR
        self.original_database_db_path = database.METADATA_DB_PATH
        self.original_api_upload_dir = api.UPLOAD_DIR

        database.DATA_DIR = self.test_data_dir
        database.UPLOAD_DIR = self.test_upload_dir
        database.METADATA_DB_PATH = self.test_db_path
        api.UPLOAD_DIR = self.test_upload_dir

        self.client = TestClient(api.app)

    def tearDown(self):
        database.DATA_DIR = self.original_database_data_dir
        database.UPLOAD_DIR = self.original_database_upload_dir
        database.METADATA_DB_PATH = self.original_database_db_path
        api.UPLOAD_DIR = self.original_api_upload_dir
        self.temp_dir.cleanup()

    def upload_file(self, filename: str, content: bytes, data: Optional[dict] = None):
        # TestClient 会把 files 组装成真实的 multipart/form-data 请求。
        return self.client.post(
            "/knowledge/upload",
            files={"file": (filename, content, "application/octet-stream")},
            data=data or {},
        )

    def test_upload_rejects_unsupported_file_type(self):
        response = self.upload_file("demo.exe", b"not allowed")

        self.assertEqual(response.status_code, 400)
        self.assertIn("不支持的文件类型", response.json()["detail"])

    def test_upload_rejects_empty_file(self):
        response = self.upload_file("empty.md", b"")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "上传文件不能为空")

    def test_upload_and_list_document(self):
        response = self.upload_file("demo.md", "# 标题\n\n这是测试文档。".encode("utf-8"))

        self.assertEqual(response.status_code, 200)
        uploaded = response.json()
        self.assertEqual(uploaded["filename"], "demo.md")
        self.assertEqual(uploaded["file_type"], ".md")
        self.assertEqual(uploaded["status"], "uploaded")
        self.assertEqual(uploaded["file_md5"], hashlib.md5("# 标题\n\n这是测试文档。".encode("utf-8")).hexdigest())
        self.assertEqual(uploaded["scope_type"], "global")
        self.assertEqual(uploaded["scope_id"], "")
        self.assertFalse(uploaded["reused_existing"])
        self.assertIsNone(uploaded["duplicate_of_doc_id"])
        self.assertGreater(uploaded["file_size"], 0)

        list_response = self.client.get("/knowledge/list")
        self.assertEqual(list_response.status_code, 200)
        listed = list_response.json()
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["items"][0]["doc_id"], uploaded["doc_id"])
        self.assertEqual(listed["items"][0]["filename"], "demo.md")
        self.assertEqual(listed["items"][0]["file_md5"], uploaded["file_md5"])
        self.assertEqual(listed["items"][0]["scope_type"], "global")

    def test_upload_reuses_existing_document_by_md5(self):
        content = "# 重复文档\n\n相同内容应该复用已有文档。".encode("utf-8")
        first_response = self.upload_file("first.md", content)
        self.assertEqual(first_response.status_code, 200)
        first = first_response.json()

        second_response = self.upload_file("second.md", content)
        self.assertEqual(second_response.status_code, 200)
        second = second_response.json()

        self.assertEqual(second["doc_id"], first["doc_id"])
        self.assertEqual(second["file_md5"], first["file_md5"])
        self.assertTrue(second["reused_existing"])
        self.assertEqual(second["duplicate_of_doc_id"], first["doc_id"])

        list_response = self.client.get("/knowledge/list")
        self.assertEqual(list_response.status_code, 200)
        listed = list_response.json()
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["items"][0]["filename"], "first.md")

    def test_upload_same_md5_with_different_file_type_creates_new_document(self):
        content = "相同字节内容，但不同文件后缀可能走不同解析规则。".encode("utf-8")
        first_response = self.upload_file("same.txt", content)
        self.assertEqual(first_response.status_code, 200)
        first = first_response.json()

        second_response = self.upload_file("same.md", content)
        self.assertEqual(second_response.status_code, 200)
        second = second_response.json()

        self.assertEqual(second["file_md5"], first["file_md5"])
        self.assertNotEqual(second["doc_id"], first["doc_id"])
        self.assertFalse(second["reused_existing"])
        self.assertIsNone(second["duplicate_of_doc_id"])

        list_response = self.client.get("/knowledge/list")
        self.assertEqual(list_response.status_code, 200)
        listed = list_response.json()
        self.assertEqual(listed["total"], 2)

    def test_same_md5_in_different_group_scope_creates_new_document(self):
        content = "# 群知识库\n\n相同文件在不同群里应该隔离。".encode("utf-8")
        first_response = self.upload_file(
            "same.md",
            content,
            data={"scope_type": "group", "scope_id": "G10001"},
        )
        self.assertEqual(first_response.status_code, 200)
        first = first_response.json()

        second_response = self.upload_file(
            "same.md",
            content,
            data={"scope_type": "group", "scope_id": "G20002"},
        )
        self.assertEqual(second_response.status_code, 200)
        second = second_response.json()

        self.assertEqual(second["file_md5"], first["file_md5"])
        self.assertNotEqual(second["doc_id"], first["doc_id"])
        self.assertEqual(first["scope_id"], "G10001")
        self.assertEqual(second["scope_id"], "G20002")
        self.assertFalse(second["reused_existing"])

    def test_group_scope_search_includes_global_and_current_group_only(self):
        docs = [
            ("global.md", "alpha 全局资料".encode("utf-8"), {}),
            ("group-a.md", "alpha 群 A 资料".encode("utf-8"), {"scope_type": "group", "scope_id": "G10001"}),
            ("group-b.md", "alpha 群 B 资料".encode("utf-8"), {"scope_type": "group", "scope_id": "G20002"}),
        ]

        for filename, content, data in docs:
            upload_response = self.upload_file(filename, content, data=data)
            self.assertEqual(upload_response.status_code, 200)
            doc_id = upload_response.json()["doc_id"]
            parse_response = self.client.post(f"/knowledge/{doc_id}/parse")
            self.assertEqual(parse_response.status_code, 200)

        response = self.client.post(
            "/knowledge/search",
            json={
                "query": "alpha",
                "top_k": 10,
                "scope_type": "group",
                "scope_id": "G10001",
            },
        )

        self.assertEqual(response.status_code, 200)
        contents = [item["content"] for item in response.json()["items"]]
        self.assertTrue(any("全局资料" in content for content in contents))
        self.assertTrue(any("群 A 资料" in content for content in contents))
        self.assertFalse(any("群 B 资料" in content for content in contents))

    def test_parse_rejects_document_from_other_group_scope(self):
        upload_response = self.upload_file(
            "private.md",
            "这是群 A 的私有资料。".encode("utf-8"),
            data={"scope_type": "group", "scope_id": "G10001"},
        )
        self.assertEqual(upload_response.status_code, 200)
        doc_id = upload_response.json()["doc_id"]

        response = self.client.post(
            f"/knowledge/{doc_id}/parse",
            params={"scope_type": "group", "scope_id": "G20002"},
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "文档不存在或不属于当前知识库")

    def test_parse_returns_404_when_document_missing(self):
        response = self.client.post("/knowledge/not-exist/parse")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "文档不存在")

    def test_parse_csv_and_list_chunks(self):
        upload_response = self.upload_file("table.csv", b"name,score\nalice,100\nbob,95")
        self.assertEqual(upload_response.status_code, 200)
        doc_id = upload_response.json()["doc_id"]

        parse_response = self.client.post(f"/knowledge/{doc_id}/parse")
        self.assertEqual(parse_response.status_code, 200)
        parsed = parse_response.json()
        self.assertEqual(parsed["status"], "parsed")
        self.assertGreater(parsed["chunk_count"], 0)

        chunks_response = self.client.get(f"/knowledge/{doc_id}/chunks")
        self.assertEqual(chunks_response.status_code, 200)
        chunks = chunks_response.json()
        self.assertEqual(chunks["total"], parsed["chunk_count"])
        self.assertEqual(chunks["items"][0]["metadata"]["source_type"], "csv")
        self.assertIn("| name | score |", chunks["items"][0]["content"])
        self.assertIn("| alice | 100 |", chunks["items"][0]["content"])

    def test_parse_markdown_and_list_chunks(self):
        upload_response = self.upload_file(
            "guide.md",
            "# 第一节\n\nRAG 需要先检索资料，再基于资料回答。".encode("utf-8"),
        )
        self.assertEqual(upload_response.status_code, 200)
        doc_id = upload_response.json()["doc_id"]

        parse_response = self.client.post(f"/knowledge/{doc_id}/parse")
        self.assertEqual(parse_response.status_code, 200)
        parsed = parse_response.json()
        self.assertEqual(parsed["status"], "parsed")
        self.assertGreater(parsed["chunk_count"], 0)

        chunks_response = self.client.get(f"/knowledge/{doc_id}/chunks")
        self.assertEqual(chunks_response.status_code, 200)
        chunks = chunks_response.json()
        self.assertEqual(chunks["total"], parsed["chunk_count"])
        self.assertEqual(chunks["items"][0]["metadata"]["source_type"], "markdown")
        self.assertEqual(chunks["items"][0]["metadata"]["section_title"], "第一节")
        self.assertIn("RAG 需要先检索资料", chunks["items"][0]["content"])

    def test_parse_pdf_and_list_chunks(self):
        upload_response = self.upload_file(
            "guide.pdf",
            build_simple_pdf_bytes("PDF RAG parse test"),
        )
        self.assertEqual(upload_response.status_code, 200)
        doc_id = upload_response.json()["doc_id"]

        parse_response = self.client.post(f"/knowledge/{doc_id}/parse")
        self.assertEqual(parse_response.status_code, 200)
        parsed = parse_response.json()
        self.assertEqual(parsed["status"], "parsed")
        self.assertGreater(parsed["chunk_count"], 0)

        chunks_response = self.client.get(f"/knowledge/{doc_id}/chunks")
        self.assertEqual(chunks_response.status_code, 200)
        chunks = chunks_response.json()
        self.assertEqual(chunks["total"], parsed["chunk_count"])
        self.assertEqual(chunks["items"][0]["metadata"]["source_type"], "pdf")
        self.assertEqual(chunks["items"][0]["metadata"]["page_number"], 1)
        self.assertIn("PDF RAG parse test", chunks["items"][0]["content"])


if __name__ == "__main__":
    unittest.main()
