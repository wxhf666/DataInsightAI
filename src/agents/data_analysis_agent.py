from __future__ import annotations

import re
import json
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS
from src.tools.python_executor import python_executor


class DataAnalysisAgent(BaseAgent):
    name = "data_analysis_agent"
    MAX_RETRIES = 3

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        self.log_start(state)

        user_query = state.get("user_query", "")
        schema_info = state.get("schema_info", {})
        filepath = state.get("filepath", "")
        rag_context = state.get("rag_context", "")

        prompt = SYSTEM_PROMPTS["data_analysis_agent"].format(
            schema=json.dumps(schema_info, ensure_ascii=False, indent=2),
            question=user_query,
            rag_context=rag_context or "无相关知识",
        )

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"请分析数据并回答：{user_query}"},
        ]

        code = ""
        results: dict[str, Any] = {}
        outputs: list[str] = []

        for attempt in range(self.MAX_RETRIES):
            response = await llm_client.chat(messages, temperature=0.2)
            code = self._extract_code(response)

            if not code:
                logger.warning(f"[{self.name}] No code extracted, retry {attempt + 1}")
                continue

            exec_result = await python_executor.execute(code, filepath)

            if exec_result["success"]:
                outputs.append(exec_result["stdout"])
                results.update(exec_result.get("results", {}))
                break
            else:
                error_msg = exec_result["stderr"]
                logger.warning(f"[{self.name}] Execution failed (attempt {attempt + 1}): {error_msg[:200]}")

                fix_prompt = SYSTEM_PROMPTS["code_fixer"].format(
                    original_code=code,
                    error_message=error_msg,
                )
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": fix_prompt})

        self.log_end({"code": code, "success": bool(results or outputs)})
        return {
            "analysis_code": code,
            "analysis_output": "\n".join(outputs),
            "analysis_results": results,
            "analysis_success": bool(results or outputs),
        }

    @staticmethod
    def _extract_code(text: str) -> str:
        match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
        return match.group(1).strip() if match else ""
