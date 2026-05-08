import json
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import api


class FakeAgent:
    def __init__(self, deltas):
        self.deltas = deltas

    def execute_stream(self, query):
        # 测试只关心 FastAPI 是否正确复用 Agent 流式输出。
        # 这里用假的 delta，避免测试依赖真实 LangChain、大模型 API Key 或网络。
        for delta in self.deltas:
            yield delta


class AgentApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        self.original_get_agent = api.get_agent
        api.get_agent = lambda: FakeAgent(["这是", "Agent", "回答"])

    def tearDown(self):
        api.get_agent = self.original_get_agent

    def test_agent_ask_reuses_existing_agent(self):
        response = self.client.post("/agent/ask", json={"question": "如何总结项目文档？"})

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["question"], "如何总结项目文档？")
        self.assertEqual(body["answer"], "这是Agent回答")
        self.assertEqual(body["agent_type"], "langchain_agent")

    def test_agent_ask_rejects_blank_question(self):
        response = self.client.post("/agent/ask", json={"question": "   "})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "question 不能为空")

    def test_agent_ask_stream_returns_ndjson_events(self):
        response = self.client.post("/agent/ask/stream", json={"question": "生成报告"})

        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.strip().splitlines()]
        self.assertEqual(events[0], {"type": "delta", "delta": "这是"})
        self.assertEqual(events[1], {"type": "delta", "delta": "Agent"})
        self.assertEqual(events[2], {"type": "delta", "delta": "回答"})
        self.assertEqual(events[3], {"type": "done", "content": "这是Agent回答"})


if __name__ == "__main__":
    unittest.main()
