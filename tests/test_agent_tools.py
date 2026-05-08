import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from schemas import KnowledgeSearchItem
from agent.tools import agent_tools


class AgentToolsTests(unittest.TestCase):
    def setUp(self):
        self.original_retrieve_rag_items = agent_tools.retrieve_rag_items

    def tearDown(self):
        agent_tools.retrieve_rag_items = self.original_retrieve_rag_items

    def test_rag_summarize_reuses_new_rag_service(self):
        def fake_retrieve(question: str, top_k: int):
            self.assertEqual(question, "知识库入口怎么用？")
            self.assertEqual(top_k, 3)
            return [
                KnowledgeSearchItem(
                    chunk_id="chunk-1",
                    doc_id="doc-1",
                    chunk_index=0,
                    content="用户可以上传文档、解析文档、构建索引，然后发起知识库问答。",
                    source="guide.md",
                    score=10,
                    metadata={"source_type": "markdown", "section_title": "知识库入口"},
                )
            ]

        agent_tools.retrieve_rag_items = fake_retrieve

        # langchain 的 @tool 会把原始函数暴露在 .func 上，直接调用它可以绕开工具运行器。
        result = agent_tools.rag_summarize.func("知识库入口怎么用？")

        self.assertIn("用户可以上传文档", result)
        self.assertIn("引用来源", result)
        self.assertIn("guide.md / 知识库入口", result)
        self.assertIn("chunk_id=chunk-1", result)

    def test_rag_summarize_returns_no_answer_when_new_rag_has_no_items(self):
        agent_tools.retrieve_rag_items = lambda question, top_k: []

        result = agent_tools.rag_summarize.func("不存在的问题")

        self.assertEqual(result, "知识库中未找到足够依据，暂时无法回答。")


if __name__ == "__main__":
    unittest.main()
