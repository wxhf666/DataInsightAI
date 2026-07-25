from __future__ import annotations

import re
import json
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS
from src.tools.python_executor import python_executor
from src.utils.context_manager import context_manager


class DataAnalysisAgent(BaseAgent):
    name = "data_analysis_agent"
    MAX_RETRIES = 3

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """标准入口——3 次尝试，每次失败后给 LLM 传入错误信息重试。"""
        return await self._execute_internal(state, retry_level=0)

    async def execute_with_retry(
        self, state: dict[str, Any], retry_level: int = 0
    ) -> dict[str, Any]:
        """带降级策略的入口——Planner 调度时使用。

        三级策略：
        Level 0: 正常重试（传入错误，让 LLM 修正）
        Level 1: 简化分析（使用更简单的 prompt，降低复杂度）
        Level 2: 降级输出（返回统计数据摘要）
        """
        if retry_level >= 2:
            # Level 3: 最终降级——返回原始数据摘要
            return self._fallback_summary(state)

        return await self._execute_internal(state, retry_level=retry_level)

    async def _execute_internal(
        self, state: dict[str, Any], retry_level: int = 0
    ) -> dict[str, Any]:
        self.log_start(state)

        user_query = state.get("user_query", "")
        schema_info = state.get("schema_info", {})
        filepath = state.get("filepath", "")
        rag_context = state.get("rag_context", "")
        conversation_summary = state.get("conversation_summary", "")
        conversation_history = state.get("conversation_history", [])

        recent_history = context_manager.format_for_prompt(
            conversation_history, max_tokens=2000
        ) if conversation_history else ""

        # Level 1: 使用简化 prompt
        prompt_key = "simplified_analysis" if retry_level >= 1 else "data_analysis_agent"
        prompt = SYSTEM_PROMPTS[prompt_key].format(
            schema=json.dumps(schema_info, ensure_ascii=False, indent=2),
            question=user_query,
            rag_context=rag_context or "无相关知识",
            conversation_summary=conversation_summary or "",
            recent_history=recent_history,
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

    def _fallback_summary(self, state: dict[str, Any]) -> dict[str, Any]:
        """最终降级：返回数据基本统计信息。"""
        try:
            import pandas as pd
            df = pd.read_csv(state["filepath"])
            desc = df.describe(include="all").to_string()
            return {
                "analysis_code": "# fallback summary",
                "analysis_output": f"数据基本统计（自动降级输出）:\n行数: {len(df)}\n列数: {len(df.columns)}\n\n{desc[:2000]}",
                "analysis_results": {},
                "analysis_success": True,
            }
        except Exception as e:
            logger.error(f"Fallback summary failed: {e}")
            return {
                "analysis_code": "",
                "analysis_output": f"AI 自动分析未能完成。请查看原始数据。错误: {e}",
                "analysis_results": {},
                "analysis_success": False,
            }

    @staticmethod
    def _extract_code(text: str) -> str:
        match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
        return match.group(1).strip() if match else ""
