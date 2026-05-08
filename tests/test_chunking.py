import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import knowledge_service
from schemas import KnowledgeChunkItem, KnowledgeDocumentItem


class ChunkingTests(unittest.TestCase):
    def test_fixed_text_chunks_keep_overlap(self):
        text = "A" * 120 + "B" * 120

        chunks = knowledge_service.split_text_into_chunks(text, chunk_size=100, chunk_overlap=20)

        self.assertGreaterEqual(len(chunks), 2)
        # 第二个 chunk 应该从第一个 chunk 的末尾前 20 个字符开始，证明 overlap 生效。
        self.assertEqual(chunks[0][-20:], chunks[1][:20])

    def test_markdown_heading_stays_with_following_paragraph(self):
        text = "# 第一节\n\n第一节正文。\n\n## 第二节\n\n第二节正文。"

        chunks = knowledge_service.split_markdown_into_chunks(text, chunk_size=30, chunk_overlap=5)

        # 新标题不应该被塞到上一个 chunk 末尾，而应该尽量和后面的正文待在一起。
        self.assertTrue(any("## 第二节" in chunk and "第二节正文" in chunk for chunk in chunks))

    def test_markdown_code_block_keeps_fence_pair(self):
        text = "说明\n\n```python\nprint('hello')\n```\n\n结束"

        chunks = knowledge_service.split_markdown_into_chunks(text, chunk_size=80, chunk_overlap=10)
        code_chunk = next(chunk for chunk in chunks if "print('hello')" in chunk)

        # 代码块里的开始和结束围栏要在同一个 chunk 里，否则模型可能误解代码边界。
        self.assertEqual(code_chunk.count("```"), 2)

    def test_long_markdown_table_splits_by_rows_and_keeps_header(self):
        table = "\n".join(
            [
                "| 指标 | 说明 |",
                "| --- | --- |",
                "| source_hit_rate | 检索结果是否命中预期文档 |",
                "| keyword_hit_rate | 回答是否包含关键字 |",
                "| avg_latency_ms | 平均响应时间 |",
                "| no_answer_accuracy | 无依据问题是否正确拒答 |",
                "| case_pass_rate | 单条 case 整体通过率 |",
                "| answerability_accuracy | 可回答判断准确率 |",
            ]
        )

        chunks = knowledge_service.split_markdown_table_block(table, chunk_size=120)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            # 每个表格 chunk 都要保留表头和分隔行，这样列语义不会丢。
            self.assertTrue(chunk.startswith("| 指标 | 说明 |\n| --- | --- |"))
            # 按行分组时不应该产生半截表格行。
            for line in chunk.splitlines():
                self.assertTrue(line.startswith("|") and line.endswith("|"))

    def test_pdf_chunks_split_inside_each_page_and_keep_page_heading(self):
        text = "第 1 页\n" + "A" * 90 + "\n\n第 2 页\n" + "B" * 90

        chunks = knowledge_service.split_pdf_text_into_chunks(text, chunk_size=50, chunk_overlap=10)

        self.assertGreaterEqual(len(chunks), 4)
        for chunk in chunks:
            # PDF chunk 不应该跨页混合；每个 chunk 都应该能看出自己来自哪一页。
            self.assertTrue(chunk.startswith("第 1 页") or chunk.startswith("第 2 页"))
            self.assertFalse("A" in chunk and "B" in chunk)

        page_1_chunks = [chunk for chunk in chunks if chunk.startswith("第 1 页")]
        page_2_chunks = [chunk for chunk in chunks if chunk.startswith("第 2 页")]
        self.assertGreaterEqual(len(page_1_chunks), 2)
        self.assertGreaterEqual(len(page_2_chunks), 2)

    def test_chroma_documents_keep_chunk_metadata(self):
        document = KnowledgeDocumentItem(
            doc_id="doc",
            filename="manual.pdf",
            file_type=".pdf",
            file_size=100,
            storage_path="data/uploads/manual.pdf",
            status="parsed",
            created_at="2026-05-07T00:00:00",
        )
        chunk = KnowledgeChunkItem(
            chunk_id="chunk_1",
            chunk_index=1,
            content="第 3 页\nPDF 内容",
            source="manual.pdf",
            created_at="2026-05-07T00:00:00",
            metadata={"source_type": "pdf", "page_number": 3},
        )

        documents = knowledge_service.build_chroma_documents(document=document, chunks=[chunk])

        self.assertEqual(documents[0].page_content, "第 3 页\nPDF 内容")
        self.assertEqual(documents[0].metadata["chunk_id"], "chunk_1")
        self.assertEqual(documents[0].metadata["source_type"], "pdf")
        self.assertEqual(documents[0].metadata["page_number"], 3)


if __name__ == "__main__":
    unittest.main()
