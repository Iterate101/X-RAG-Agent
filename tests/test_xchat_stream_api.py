import json
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import api
from schemas import KnowledgeSearchItem


class FakeAgent:
    def __init__(self, deltas):
        self.deltas = deltas
        self.prompts = []

    def execute_stream(self, prompt):
        self.prompts.append(prompt)
        for delta in self.deltas:
            yield delta


class XChatStreamApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        self.original_get_agent = api.get_agent
        self.original_retrieve_rag_items = api.retrieve_rag_items
        self.fake_agent = FakeAgent(["普通", "Agent", "回答"])
        api.get_agent = lambda: self.fake_agent

    def tearDown(self):
        api.get_agent = self.original_get_agent
        api.retrieve_rag_items = self.original_retrieve_rag_items

    def test_chat_stream_uses_rag_first_when_knowledge_has_answer(self):
        api.retrieve_rag_items = lambda question, top_k, **kwargs: [
            KnowledgeSearchItem(
                chunk_id="chunk_1",
                doc_id="doc_1",
                chunk_index=1,
                content="X-RAG Agent 可以作为 X-Chat 的独立 AI 服务。",
                source="guide.md",
                score=10,
                metadata={"section_title": "接入说明", "source_type": "markdown"},
            )
        ]

        response = self.client.post(
            "/chat/stream",
            json={"mode": "chat", "user_id": "u1", "message": "X-RAG 怎么接入 X-Chat？"},
        )

        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.strip().splitlines()]
        self.assertEqual(events[0]["tool_name"], "intent_router")
        self.assertEqual(events[1]["summary"], "识别为：知识库问答")
        self.assertEqual(events[2]["type"], "tool_call")
        self.assertEqual(events[2]["tool_name"], "rag_summarize")
        self.assertEqual(events[3]["type"], "tool_result")
        self.assertEqual(events[3]["status"], "success")
        self.assertEqual(events[4]["type"], "delta")
        self.assertIn("X-RAG Agent 可以作为 X-Chat 的独立 AI 服务", events[4]["delta"])
        self.assertIn("参考来源", events[4]["delta"])
        self.assertEqual(events[5]["type"], "sources")
        self.assertEqual(events[5]["sources"][0]["source_label"], "guide.md / 接入说明")
        self.assertEqual(events[6]["type"], "done")
        self.assertEqual(events[6]["answer_mode"], "rag")
        self.assertEqual(self.fake_agent.prompts, [])

    def test_chat_stream_falls_back_to_agent_when_rag_has_no_answer(self):
        api.retrieve_rag_items = lambda question, top_k, **kwargs: []

        response = self.client.post(
            "/chat/stream",
            json={"mode": "chat", "user_id": "u1", "message": "随便聊聊"},
        )

        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.strip().splitlines()]
        self.assertEqual(events[0]["tool_name"], "intent_router")
        self.assertEqual(events[1]["summary"], "识别为：普通 Agent")
        self.assertEqual(events[2], {"type": "delta", "delta": "普通"})
        self.assertEqual(events[5], {"type": "done", "content": "普通Agent回答"})
        self.assertEqual(self.fake_agent.prompts, ["随便聊聊"])

    def test_chat_stream_routes_report_request_to_agent(self):
        api.retrieve_rag_items = lambda question, top_k, **kwargs: []

        response = self.client.post(
            "/chat/stream",
            json={"mode": "chat", "user_id": "u1", "message": "帮我生成这个月的使用报告"},
        )

        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.strip().splitlines()]
        self.assertEqual(events[0]["tool_name"], "intent_router")
        self.assertEqual(events[1]["summary"], "识别为：报告生成")
        self.assertIn("请求生成报告", self.fake_agent.prompts[0])
        self.assertIn("不要编造未提供的事实", self.fake_agent.prompts[0])

    def test_chat_stream_passes_group_scope_to_rag(self):
        captured_scope = {}

        def fake_retrieve(question, top_k, **kwargs):
            captured_scope.update(kwargs)
            return [
                KnowledgeSearchItem(
                    chunk_id="chunk_group",
                    doc_id="doc_group",
                    chunk_index=1,
                    content="群 G10001 的 X-RAG 项目资料。",
                    source="group-guide.md",
                    score=10,
                    metadata={"source_type": "markdown"},
                )
            ]

        api.retrieve_rag_items = fake_retrieve

        response = self.client.post(
            "/chat/stream",
            json={
                "mode": "chat",
                "user_id": "u1",
                "message": "X-RAG 项目资料怎么查？",
                "scope_type": "group",
                "scope_id": "G10001",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(captured_scope["scope_type"], "group")
        self.assertEqual(captured_scope["scope_id"], "G10001")

    def test_chat_stream_routes_chat_context_question_when_context_exists(self):
        api.retrieve_rag_items = lambda question, top_k, **kwargs: [
            KnowledgeSearchItem(
                chunk_id="chunk_3",
                doc_id="doc_3",
                chunk_index=3,
                content="知识库补充：上下文问答要说明资料来源。",
                source="context-guide.md",
                score=8,
                metadata={"section_title": "上下文融合", "source_type": "markdown"},
            )
        ]

        response = self.client.post(
            "/chat/stream",
            json={
                "mode": "chat",
                "user_id": "u1",
                "message": "刚才他们说的方案应该怎么结合知识库改？",
                "context_messages": [
                    {
                        "role": "user",
                        "sender": "小王",
                        "content": "我们要改 RAG 接入方案。",
                        "timestamp": 1,
                    }
                ],
            },
        )

        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.strip().splitlines()]
        self.assertEqual(events[1]["summary"], "识别为：聊天上下文问答")
        self.assertIn("聊天上下文", self.fake_agent.prompts[0])
        self.assertIn("知识库补充：上下文问答要说明资料来源。", self.fake_agent.prompts[0])

    def test_context_qa_combines_chat_context_and_rag_evidence(self):
        api.retrieve_rag_items = lambda question, top_k, **kwargs: [
            KnowledgeSearchItem(
                chunk_id="chunk_2",
                doc_id="doc_2",
                chunk_index=2,
                content="RAG 模块应该优先保证 sources 可追溯和无依据拒答。",
                source="rag-guide.md",
                score=9,
                metadata={"section_title": "RAG 改造建议", "source_type": "markdown"},
            )
        ]

        response = self.client.post(
            "/chat/stream",
            json={
                "mode": "context_qa",
                "user_id": "u1",
                "message": "刚才讨论的 RAG 方案应该怎么结合知识库改？",
                "context_messages": [
                    {
                        "role": "user",
                        "sender": "小王",
                        "content": "我们明天上午十点开会。",
                        "timestamp": 1,
                    }
                ],
            },
        )

        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.strip().splitlines()]
        self.assertEqual(events[0]["type"], "tool_call")
        self.assertEqual(events[1]["type"], "tool_result")
        self.assertEqual(events[1]["status"], "success")
        self.assertEqual(events[-1]["type"], "sources")
        self.assertEqual(events[-1]["sources"][0]["source_label"], "rag-guide.md / RAG 改造建议")
        self.assertIn("聊天上下文", self.fake_agent.prompts[0])
        self.assertIn("小王: 我们明天上午十点开会。", self.fake_agent.prompts[0])
        self.assertIn("知识库资料", self.fake_agent.prompts[0])
        self.assertIn("RAG 模块应该优先保证 sources 可追溯", self.fake_agent.prompts[0])
        self.assertIn("rag-guide.md / RAG 改造建议", self.fake_agent.prompts[0])

    def test_context_qa_skips_rag_for_pure_chat_question(self):
        def fail_if_called(question, top_k, **kwargs):
            raise AssertionError("纯聊天上下文问题不应该查询知识库")

        api.retrieve_rag_items = fail_if_called

        response = self.client.post(
            "/chat/stream",
            json={
                "mode": "context_qa",
                "user_id": "u1",
                "message": "刚才 b 说了什么？",
                "context_messages": [
                    {
                        "role": "user",
                        "sender": "bbb",
                        "content": "你好，我是 bbb，今天天气晴天。",
                        "timestamp": 1,
                    }
                ],
            },
        )

        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.strip().splitlines()]
        self.assertEqual(events[0], {"type": "delta", "delta": "普通"})
        self.assertEqual(events[-1], {"type": "done", "content": "普通Agent回答"})
        self.assertIn("bbb: 你好，我是 bbb，今天天气晴天。", self.fake_agent.prompts[0])
        self.assertNotIn("知识库资料", self.fake_agent.prompts[0])

    def test_context_qa_falls_back_to_chat_context_when_rag_has_no_answer(self):
        api.retrieve_rag_items = lambda question, top_k, **kwargs: []

        response = self.client.post(
            "/chat/stream",
            json={
                "mode": "context_qa",
                "user_id": "u1",
                "message": "刚才讨论的 RAG 方案应该怎么结合知识库改？",
                "context_messages": [
                    {
                        "role": "user",
                        "sender": "小王",
                        "content": "我们明天上午十点开会。",
                        "timestamp": 1,
                    }
                ],
            },
        )

        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.strip().splitlines()]
        self.assertEqual(events[0]["type"], "tool_call")
        self.assertEqual(events[1]["type"], "tool_result")
        self.assertEqual(events[1]["status"], "empty")
        self.assertIn("聊天上下文", self.fake_agent.prompts[0])
        self.assertIn("小王: 我们明天上午十点开会。", self.fake_agent.prompts[0])
        self.assertIn("知识库未命中", self.fake_agent.prompts[0])
        self.assertIn("不要使用“根据知识库资料”", self.fake_agent.prompts[0])


if __name__ == "__main__":
    unittest.main()
