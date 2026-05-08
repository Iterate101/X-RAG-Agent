from rag_service import build_learning_rag_answer, build_rag_sources, retrieve_rag_items


try:
    from langchain_core.tools import tool
except ImportError:
    # 测试环境可能没有完整 LangChain 二进制依赖。
    # 这个轻量 fallback 只用于导入和单元测试，不替代真实 Agent 运行时的 LangChain Tool。
    class FallbackTool:
        def __init__(self, func, description: str):
            self.func = func
            self.description = description
            self.name = func.__name__

        def __call__(self, *args, **kwargs):
            return self.func(*args, **kwargs)

    def tool(description: str):
        def decorator(func):
            return FallbackTool(func=func, description=description)

        return decorator


@tool(description="从 X-Chat 知识库中检索参考资料，适合回答文档说明、聊天资料、制度规范、使用指南等需要依据的问题")
def rag_summarize(query: str) -> str:
    # 这里复用当前项目统一的新 RAG 主链路。
    # 这样 Agent 工具、/rag/ask 接口和评测脚本都会使用同一套检索、拒答和 sources 逻辑。
    items = retrieve_rag_items(question=query, top_k=3)
    if not items:
        return "知识库中未找到足够依据，暂时无法回答。"

    sources = build_rag_sources(items)
    source_lines = [
        f"- {source.source_label}，chunk_id={source.chunk_id}"
        for source in sources
    ]
    return (
        f"{build_learning_rag_answer(items)}\n\n"
        "引用来源：\n"
        + "\n".join(source_lines)
    )
