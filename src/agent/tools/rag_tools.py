from __future__ import annotations

from langchain_core.tools import tool

from agent.tools.result import ToolResult

_doc_store = None
_sql_retriever = None


def init_rag_tools(config, prompt_manager=None):
    """Called by graph.py at build time to initialize RAG dependencies."""
    global _doc_store, _sql_retriever

    from agent.rag.document_store import DocumentStore
    _doc_store = DocumentStore(config.rag.document_store)

    if config.rag.database.uri:
        from agent.llm import create_llm
        from agent.rag.sql_retriever import SQLRetriever
        _sql_retriever = SQLRetriever(config.rag.database, create_llm(config.llm), prompt_manager)


@tool
def search_docs(query: str, collection: str = "manual") -> str:
    """搜索知识库文档。collection: manual(操作手册/专业知识) | report(行业报告/竞品分析)。"""
    if _doc_store is None:
        return ToolResult.fail("文档知识库未初始化").serialize()
    raw_results = _doc_store.search(query, collection)
    if not raw_results:
        return ToolResult.ok("未找到相关文档。").serialize()
    formatted = _doc_store.search_formatted(query, collection)
    sources = [{"source": r.get("source", ""), "content": r.get("content", "")[:200]} for r in raw_results]
    return ToolResult.ok(formatted, citations=sources).serialize()


@tool
def query_database(question: str) -> str:
    """查询投放数据库。输入自然语言问题，自动生成SQL并执行查询。"""
    if _sql_retriever is None:
        return ToolResult.fail("数据库未配置").serialize()
    result = _sql_retriever.query(question)
    if result.startswith("SQL 执行失败"):
        return ToolResult.fail(result).serialize()
    sql_line = ""
    if "SQL:" in result:
        sql_line = result.split("\n")[0].replace("SQL: ", "")
    return ToolResult.ok(result, sql=sql_line).serialize()


TOOLS = [search_docs, query_database]
