from __future__ import annotations

import re
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS
from src.tools.sql_executor import sql_executor


class SQLAgent(BaseAgent):
    name = "sql_agent"
    MAX_RETRIES = 2

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        self.log_start(state)

        user_query = state.get("user_query", "")
        schema_info = state.get("schema_info", {})
        filepath = state.get("filepath", "")

        table_schema = self._build_table_schema(schema_info)

        prompt = SYSTEM_PROMPTS["sql_agent"].format(
            table_schema=table_schema,
            question=user_query,
        )

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_query},
        ]

        sql = ""
        result_rows: list = []
        columns: list[str] = []

        for attempt in range(self.MAX_RETRIES):
            response = await llm_client.chat(messages, temperature=0.1)
            sql = self._extract_sql(response)

            if not sql:
                logger.warning(f"[{self.name}] No SQL extracted, retry {attempt + 1}")
                continue

            exec_result = await sql_executor.execute(sql, filepath)

            if exec_result["success"]:
                result_rows = exec_result["rows"]
                columns = exec_result["columns"]
                break
            else:
                logger.warning(f"[{self.name}] SQL failed: {exec_result['error']}")
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": f"SQL执行失败：{exec_result['error']}，请修正"})

        self.log_end({"sql": sql, "row_count": len(result_rows)})
        return {
            "sql_query": sql,
            "sql_columns": columns,
            "sql_results": result_rows,
            "sql_success": len(result_rows) > 0,
        }

    @staticmethod
    def _extract_sql(text: str) -> str:
        match = re.search(r"```sql\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _build_table_schema(schema_info: dict) -> str:
        lines = ["Column | Type"]
        lines.append("-" * 30)
        for col, dtype in schema_info.get("dtypes", {}).items():
            sql_type = _map_dtype_to_sql(dtype)
            lines.append(f"{col} | {sql_type}")
        return "\n".join(lines)


def _map_dtype_to_sql(dtype_str: str) -> str:
    dtype_str = dtype_str.lower()
    if "int" in dtype_str:
        return "INTEGER"
    elif "float" in dtype_str:
        return "REAL"
    elif "datetime" in dtype_str:
        return "TEXT"
    else:
        return "TEXT"
