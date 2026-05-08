import time

import streamlit as st
# 从 agent 文件夹中的 react_agent.py 导入 ReactAgent 类
# 它是智能问答助手的“大脑”，负责处理逻辑和调用工具
from agent.react_agent import ReactAgent

# 设置网页顶部的标题
st.title("X-RAG Agent 智能问答助手")
# 在标题下方画一条精美的水平分割线
st.divider()

# 初始化 session_state（会话状态）。
# 因为 Streamlit 每次用户操作都会从头运行代码，我们需要 session_state 来跨刷新存储数据。
if "message" not in st.session_state:
    # 如果是第一次打开页面，创建一个列表来存储聊天记录，并放入助手的欢迎语
    st.session_state["message"] = [{"role": "assistant", "content": "你好，我是 X-RAG Agent 智能问答助手，请问有什么可以帮助你？"}]

# 初始化 Agent（智能体）实例。
# 我们也把它存入 session_state，这样在整个会话期间都使用同一个 Agent 实例。
if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()

# 遍历并渲染之前所有的聊天记录
for message in st.session_state["message"]:
    # 根据角色（user 或 assistant）显示对应的头像和内容
    st.chat_message(message["role"]).write(message["content"])

# 在页面底部显示一个聊天输入框 (Chat Input)
prompt = st.chat_input()

# 如果用户在输入框里写了内容并按了回车 (prompt 不为空)
if prompt:
    # 1. 立即在页面上显示用户刚刚说的话
    st.chat_message("user").write(prompt)
    # 2. 将用户的话追加到 session_state 的历史记录列表中
    st.session_state["message"].append({"role": "user", "content": prompt})

    # 创建一个临时列表，用于捕获流式输出的每一段文字
    response_messages = []
    # 显示一个带有文字提示的加载动画 (Spinner)，告诉用户助手正在生成回答
    with st.spinner("智能问答助手思考中..."):
        # 调用机器人的 execute_stream 方法，这会返回一个“生成器” (Generator)
        # 生成器会像流水一样一段一段地吐出回答，而不是等全部写完才显示
        res_stream = st.session_state["agent"].execute_stream(prompt)

        # 定义一个内部辅助函数 capture (捕获器)
        # 它的作用有两个：一是把流式数据存起来，二是实现逐字显示的“打字机”效果
        def capture(generator, cache_list):
            for chunk in generator:
                # 把每一块内容存入列表，方便后续拼接成完整的句子
                cache_list.append(chunk)

                # 遍历这一块中的每个字符，增加微小的延迟 (0.01秒)，模拟真人打字
                for char in chunk:
                    time.sleep(0.01)
                    yield char

        # 使用 Streamlit 的 write_stream 功能，动态地将 capture 返回的内容渲染到页面上
        st.chat_message("assistant").write_stream(capture(res_stream, response_messages))
        
        # 3. 当助手回答完成后，把所有增量片段拼成完整回答，存入历史记录
        st.session_state["message"].append({"role": "assistant", "content": "".join(response_messages)})
        
        # 4. 手动调用重新运行 (Rerun)，确保页面状态和历史记录同步
        st.rerun()
