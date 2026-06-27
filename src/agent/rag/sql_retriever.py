from __future__ import annotations

import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.core.prompts import PromptManager

_FALLBACK_TEXT2SQL_PROMPT = """你是一个 SQL 专家。根据用户的自然语言问题，生成 MySQL 查询语句。

## 数据库表结构

{schema}

## 规则

1. 只生成 SELECT 语句，禁止生成任何修改数据的语句（INSERT/UPDATE/DELETE/DROP等）
2. 只输出 SQL 语句，不要输出其他内容
3. 用 ``` 包裹 SQL
4. 如果问题无法用现有表回答，输出：无法查询"""


class SQLRetriever:

    def __init__(self, config, llm: BaseChatModel, prompt_manager: PromptManager | None = None):
        self.llm = llm
        self.uri = config.uri
        self.include_tables = config.include_tables
        self._engine = None
        self._schema_cache = None
        self._text2sql_prompt = (
            prompt_manager.get("text2sql", _FALLBACK_TEXT2SQL_PROMPT)
            if prompt_manager else _FALLBACK_TEXT2SQL_PROMPT
        )

    @property
    def engine(self):
        if self._engine is None:
            from sqlalchemy import create_engine
            self._engine = create_engine(self.uri)
        return self._engine

    def get_schema(self) -> str:
        if self._schema_cache:
            return self._schema_cache

        from sqlalchemy import inspect
        insp = inspect(self.engine)

        lines = []
        for table in insp.get_table_names():
            if self.include_tables and table not in self.include_tables:
                continue
            cols = insp.get_columns(table)
            col_strs = [f"  {c['name']} {c['type']}" for c in cols]
            lines.append(f"TABLE {table} (\n" + ",\n".join(col_strs) + "\n)")

        self._schema_cache = "\n\n".join(lines)
        return self._schema_cache

    def query(self, question: str) -> str:
        schema = self.get_schema()
        if not schema:
            return "数据库未配置或无可用表。"

        prompt = self._text2sql_prompt.format(schema=schema)
        response = self.llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=question),
        ])

        sql = self._extract_sql(response.content)
        if not sql:
            return f"无法为该问题生成 SQL 查询。LLM 回复: {response.content}"

        if not sql.strip().upper().startswith("SELECT"):
            return "安全限制：只允许执行 SELECT 查询。"

        try:
            from sqlalchemy import text
            with self.engine.connect() as conn:
                result = conn.execute(text(sql))
                rows = result.fetchall()
                columns = list(result.keys())

            if not rows:
                return f"查询执行成功，但没有返回数据。\nSQL: {sql}"

            lines = [f"SQL: {sql}", f"结果（{len(rows)} 行）：", " | ".join(columns)]
            lines.append("-" * len(lines[-1]))
            for row in rows[:50]:
                lines.append(" | ".join(str(v) for v in row))
            if len(rows) > 50:
                lines.append(f"... 共 {len(rows)} 行，只显示前 50 行")

            return "\n".join(lines)
        except Exception as e:
            return f"SQL 执行失败: {e}\nSQL: {sql}"

    @staticmethod
    def _extract_sql(text: str) -> str | None:
        match = re.search(r"```(?:sql)?\s*\n?(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        text = text.strip()
        if text.upper().startswith("SELECT"):
            return text
        return None
