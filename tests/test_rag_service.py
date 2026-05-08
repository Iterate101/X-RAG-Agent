import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import rag_service
from schemas import KnowledgeSearchItem, KnowledgeVectorSearchItem


class RagServiceTests(unittest.TestCase):
    def test_keyword_ranking_prefers_exact_query_match(self):
        rows = [
            {
                "chunk_id": "chunk_2",
                "doc_id": "doc",
                "chunk_index": 2,
                "content": "这里介绍 Chroma 和向量检索。",
                "source": "demo.md",
            },
            {
                "chunk_id": "chunk_1",
                "doc_id": "doc",
                "chunk_index": 1,
                "content": "Chroma 向量检索 可以把语义相近的 chunk 找出来。",
                "source": "demo.md",
            },
        ]

        items = rag_service.rank_chunks_by_keyword(query="Chroma 向量检索", rows=rows)

        # 完整 query 命中的 chunk 分数更高，应该排在前面。
        self.assertEqual(items[0].chunk_id, "chunk_1")
        self.assertGreater(items[0].score, items[1].score)

    def test_keyword_ranking_extracts_english_term_from_chinese_question(self):
        rows = [
            {
                "chunk_id": "chunk_1",
                "doc_id": "doc",
                "chunk_index": 1,
                "content": "Netty 是一个高性能网络应用框架。",
                "source": "netty.md",
            }
        ]

        items = rag_service.rank_chunks_by_keyword(query="知识库中netty是什么？", rows=rows)

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].chunk_id, "chunk_1")

    def test_retrieve_falls_back_to_keyword_for_clear_english_term(self):
        original_search_chunks_from_chroma = rag_service.search_chunks_from_chroma
        original_query_all_chunks = rag_service.query_all_knowledge_chunks_for_search
        original_ensure_storage = rag_service.ensure_knowledge_storage

        try:
            rag_service.ensure_knowledge_storage = lambda: None
            rag_service.search_chunks_from_chroma = lambda **kwargs: [
                KnowledgeVectorSearchItem(
                    chunk_id="vector_chunk",
                    doc_id="vector_doc",
                    chunk_index=1,
                    content="这里是无关内容。",
                    source="other.md",
                    distance=0.9,
                )
            ]
            rag_service.query_all_knowledge_chunks_for_search = lambda **kwargs: [
                {
                    "chunk_id": "keyword_chunk",
                    "doc_id": "keyword_doc",
                    "chunk_index": 1,
                    "content": "Netty 是一个高性能网络应用框架。",
                    "source": "netty.md",
                    "metadata": {"source_type": "markdown"},
                }
            ]

            items = rag_service.retrieve_rag_items(
                question="知识库中netty是什么？",
                top_k=3,
                scope_type="group",
                scope_id="G10001",
            )

            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].chunk_id, "keyword_chunk")
        finally:
            rag_service.search_chunks_from_chroma = original_search_chunks_from_chroma
            rag_service.query_all_knowledge_chunks_for_search = original_query_all_chunks
            rag_service.ensure_knowledge_storage = original_ensure_storage

    def test_retrieve_combines_keyword_and_vector_results_when_vector_has_evidence(self):
        original_search_chunks_from_chroma = rag_service.search_chunks_from_chroma
        original_query_all_chunks = rag_service.query_all_knowledge_chunks_for_search
        original_ensure_storage = rag_service.ensure_knowledge_storage

        try:
            rag_service.ensure_knowledge_storage = lambda: None
            rag_service.search_chunks_from_chroma = lambda **kwargs: [
                KnowledgeVectorSearchItem(
                    chunk_id="vector_chunk",
                    doc_id="doc",
                    chunk_index=2,
                    content="Netty 的 Reactor 模型用于处理高并发网络事件。",
                    source="netty.md",
                    distance=0.3,
                )
            ]
            rag_service.query_all_knowledge_chunks_for_search = lambda **kwargs: [
                {
                    "chunk_id": "keyword_chunk",
                    "doc_id": "doc",
                    "chunk_index": 1,
                    "content": "Netty 是一个高性能网络应用框架。",
                    "source": "netty.md",
                    "metadata": {"source_type": "markdown"},
                }
            ]

            items = rag_service.retrieve_rag_items(
                question="知识库中netty是什么？",
                top_k=2,
                scope_type="group",
                scope_id="G10001",
            )

            chunk_ids = [item.chunk_id for item in items]
            self.assertIn("keyword_chunk", chunk_ids)
            self.assertIn("vector_chunk", chunk_ids)
        finally:
            rag_service.search_chunks_from_chroma = original_search_chunks_from_chroma
            rag_service.query_all_knowledge_chunks_for_search = original_query_all_chunks
            rag_service.ensure_knowledge_storage = original_ensure_storage

    def test_hybrid_merge_deduplicates_same_chunk_and_adds_scores(self):
        keyword_items = [
            KnowledgeSearchItem(
                chunk_id="same_chunk",
                doc_id="doc",
                chunk_index=1,
                content="Netty 是一个高性能网络应用框架。",
                source="netty.md",
                score=2,
            )
        ]
        vector_items = [
            KnowledgeSearchItem(
                chunk_id="same_chunk",
                doc_id="doc",
                chunk_index=1,
                content="Netty 是一个高性能网络应用框架。",
                source="netty.md",
                score=9000,
            )
        ]

        items = rag_service.merge_keyword_and_vector_items(
            keyword_items=keyword_items,
            vector_items=vector_items,
            top_k=3,
        )

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].chunk_id, "same_chunk")
        self.assertEqual(items[0].score, 3300)

    def test_classify_exact_fact_before_concept_question(self):
        question_type = rag_service.classify_question_type("生产环境 IP 是什么？")

        self.assertEqual(question_type, rag_service.QUESTION_TYPE_EXACT_FACT)

    def test_concept_question_accepts_single_core_term(self):
        items = [
            KnowledgeSearchItem(
                chunk_id="chunk_1",
                doc_id="doc",
                chunk_index=1,
                content="Netty 是一个高性能网络应用框架。",
                source="netty.md",
                score=1,
            )
        ]

        evidence = rag_service.evaluate_search_items_evidence(
            question="知识库中netty是什么？",
            items=items,
        )

        self.assertTrue(evidence.has_evidence)
        self.assertEqual(evidence.question_type, rag_service.QUESTION_TYPE_CONCEPT)
        self.assertIn("netty", evidence.matched_terms)

    def test_exact_fact_question_requires_all_key_fields(self):
        items = [
            KnowledgeSearchItem(
                chunk_id="chunk_1",
                doc_id="doc",
                chunk_index=1,
                content="生产环境部署在云服务器上，但这里没有写具体地址。",
                source="deploy.md",
                score=1,
            )
        ]

        evidence = rag_service.evaluate_search_items_evidence(
            question="生产环境 IP 是什么？",
            items=items,
        )

        self.assertFalse(evidence.has_evidence)
        self.assertEqual(evidence.question_type, rag_service.QUESTION_TYPE_EXACT_FACT)
        self.assertIn("IP", evidence.missing_terms)

    def test_summary_question_can_use_candidate_without_core_terms(self):
        items = [
            KnowledgeSearchItem(
                chunk_id="chunk_1",
                doc_id="doc",
                chunk_index=1,
                content="第一步上传文档，第二步解析文档，第三步构建索引。",
                source="guide.md",
                score=1,
            )
        ]

        evidence = rag_service.evaluate_search_items_evidence(
            question="总结这份文档",
            items=items,
        )

        self.assertTrue(evidence.has_evidence)
        self.assertEqual(evidence.question_type, rag_service.QUESTION_TYPE_SUMMARY)

    def test_debug_report_explains_keyword_fallback(self):
        original_search_chunks_from_chroma = rag_service.search_chunks_from_chroma
        original_query_all_chunks = rag_service.query_all_knowledge_chunks_for_search
        original_ensure_storage = rag_service.ensure_knowledge_storage

        try:
            rag_service.ensure_knowledge_storage = lambda: None
            rag_service.search_chunks_from_chroma = lambda **kwargs: [
                KnowledgeVectorSearchItem(
                    chunk_id="vector_chunk",
                    doc_id="vector_doc",
                    chunk_index=1,
                    content="这里是无关内容。",
                    source="other.md",
                    distance=0.9,
                )
            ]
            rag_service.query_all_knowledge_chunks_for_search = lambda **kwargs: [
                {
                    "chunk_id": "keyword_chunk",
                    "doc_id": "keyword_doc",
                    "chunk_index": 1,
                    "content": "Netty 是一个高性能网络应用框架。",
                    "source": "netty.md",
                    "metadata": {"source_type": "markdown"},
                }
            ]

            report = rag_service.build_rag_debug_report(
                question="知识库中netty是什么？",
                top_k=3,
                scope_type="group",
                scope_id="G10001",
            )

            self.assertEqual(report.decision, "vector_rejected_keyword_fallback")
            self.assertTrue(report.fallback_to_keyword)
            self.assertIn("netty", report.keyword_terms)
            self.assertIn("netty", report.guard_terms)
            self.assertEqual(report.question_type, rag_service.QUESTION_TYPE_CONCEPT)
            self.assertIn("概念解释", report.evidence_rule)
            self.assertEqual(report.final_items[0].chunk_id, "keyword_chunk")
        finally:
            rag_service.search_chunks_from_chroma = original_search_chunks_from_chroma
            rag_service.query_all_knowledge_chunks_for_search = original_query_all_chunks
            rag_service.ensure_knowledge_storage = original_ensure_storage

    def test_vector_rejection_does_not_fallback_for_strict_field_question(self):
        self.assertFalse(
            rag_service.should_fallback_to_keyword_after_vector_rejection("生产环境 IP 是什么？")
        )

    def test_vector_evidence_rejects_missing_strict_term(self):
        items = [
            KnowledgeVectorSearchItem(
                chunk_id="chunk_1",
                doc_id="doc",
                chunk_index=1,
                content="这里只提到了部署说明，没有生产环境地址。",
                source="demo.md",
                distance=0.3,
            )
        ]

        has_evidence = rag_service.vector_items_have_enough_evidence(
            question="生产环境 IP 是什么？",
            items=items,
        )

        # 问题里有生产环境和 IP 这类精确字段，证据中缺少 IP 时不能回答。
        self.assertFalse(has_evidence)

    def test_build_rag_sources_keeps_traceable_fields(self):
        items = [
            KnowledgeSearchItem(
                chunk_id="chunk_1",
                doc_id="doc",
                chunk_index=1,
                content="RAG 回答必须返回来源。",
                source="demo.md",
                score=10,
            )
        ]

        sources = rag_service.build_rag_sources(items)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].chunk_id, "chunk_1")
        self.assertEqual(sources[0].source, "demo.md")
        self.assertEqual(sources[0].score, 10)
        self.assertEqual(sources[0].source_type, "markdown")
        self.assertEqual(sources[0].source_label, "demo.md chunk 1")

    def test_build_rag_sources_extracts_markdown_section_title(self):
        items = [
            KnowledgeSearchItem(
                chunk_id="chunk_1",
                doc_id="doc",
                chunk_index=1,
                content="## 安装说明\n\n启动服务需要先安装依赖。",
                source="guide.md",
                score=10,
            )
        ]

        sources = rag_service.build_rag_sources(items)

        self.assertEqual(sources[0].source_type, "markdown")
        self.assertEqual(sources[0].section_title, "安装说明")
        self.assertEqual(sources[0].source_label, "guide.md / 安装说明")

    def test_build_rag_sources_extracts_pdf_page_number(self):
        items = [
            KnowledgeSearchItem(
                chunk_id="chunk_1",
                doc_id="doc",
                chunk_index=1,
                content="第 3 页\n这里是 PDF 内容。",
                source="manual.pdf",
                score=10,
            )
        ]

        sources = rag_service.build_rag_sources(items)

        self.assertEqual(sources[0].source_type, "pdf")
        self.assertEqual(sources[0].page_number, 3)
        self.assertEqual(sources[0].source_label, "manual.pdf 第 3 页")

    def test_build_rag_sources_prefers_structured_metadata(self):
        items = [
            KnowledgeSearchItem(
                chunk_id="chunk_1",
                doc_id="doc",
                chunk_index=1,
                content="这里没有写页码和标题。",
                source="manual.pdf",
                score=10,
                metadata={
                    "source_type": "pdf",
                    "page_number": 8,
                    "section_title": "结构化标题",
                },
            )
        ]

        sources = rag_service.build_rag_sources(items)

        self.assertEqual(sources[0].source_type, "pdf")
        self.assertEqual(sources[0].page_number, 8)
        self.assertEqual(sources[0].section_title, "结构化标题")
        self.assertEqual(sources[0].source_label, "manual.pdf 第 8 页")

    def test_build_rag_sources_labels_csv_table_chunk(self):
        items = [
            KnowledgeSearchItem(
                chunk_id="chunk_1",
                doc_id="doc",
                chunk_index=2,
                content="| name | score |\n| --- | --- |\n| alice | 100 |",
                source="records.csv",
                score=10,
            )
        ]

        sources = rag_service.build_rag_sources(items)

        self.assertEqual(sources[0].source_type, "csv")
        self.assertEqual(sources[0].source_label, "records.csv 表格 chunk 2")


if __name__ == "__main__":
    unittest.main()
