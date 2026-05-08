from langchain.agents import create_agent
from agent.tools.middleware import monitor_tool, log_before_model
from agent.tools.agent_tools import rag_summarize
from model.factory import chat_model
from utils.prompt_loader import load_system_prompt


class ReactAgent(object):
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompt(),
            tools=[rag_summarize],
            middleware=[monitor_tool, log_before_model],
        )

    def execute_stream(self, query):
        """
        以“增量文本”的形式执行 Agent。

        教学点：
        LangChain stream 返回的 latest_message.content 往往是“到当前为止的完整内容”，
        不是天然的新增片段。前端流式显示需要的是 delta，所以这里用 previous_content
        计算出每次真正新增的那一小段。
        """
        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }

        previous_content = ""
        for chunk in self.agent.stream(input_dict, stream_mode="values", context={"report": False}):
            latest_message = chunk["messages"][-1]  # 有历史记录所以取最后一条
            # stream 的第一帧有时还是用户输入的 HumanMessage。
            # 前端只应该看到 AI 回复，所以这里跳过非 AI 消息。
            if type(latest_message).__name__ not in ("AIMessage", "AIMessageChunk"):
                continue

            if latest_message.content:
                # 部分模型可能返回结构化 content，这里统一转成字符串，避免 .strip() 报错。
                raw_content = latest_message.content
                content = raw_content if isinstance(raw_content, str) else str(raw_content)
                content = content.strip()

                # 如果新内容以前一次内容开头，说明模型是在原文后面继续追加。
                if content.startswith(previous_content):
                    delta = content[len(previous_content):]
                else:
                    # 如果不是以前文开头，说明模型/框架返回格式发生变化，退化为整段输出。
                    delta = content

                previous_content = content
                if delta:
                    yield delta

if __name__ == '__main__':
    agent = ReactAgent()
    for chunk in agent.execute_stream("请基于知识库总结这份文档的核心内容"):
        print(chunk, end="", flush=True)
