"""验证 Agent——LLM 验证分析执行结果是否满足用户需求。"""
from __future__ import annotations

import json
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS
from src.utils.context_manager import context_manager


class VerifyAgent(BaseAgent):
    """验证分析结果：是否回答了用户问题？数据是否合理？是否有遗漏？"""

    name = "verify_agent"

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        self.log_start(state)

        user_query = state.get("user_query", "")
        analysis_output = state.get("analysis_output", "")
        analysis_results = state.get("analysis_results", {})
        sql_results = state.get("sql_results", [])
        task_results = state.get("task_results", {})
        conversation_summary = state.get("conversation_summary", "")
        conversation_history = state.get("conversation_history", [])

        recent_history = context_manager.format_for_prompt(
            conversation_history, max_tokens=1000
        ) if conversation_history else ""

        prompt = SYSTEM_PROMPTS["verify_agent"].format(
            question=user_query,
            analysis_output=analysis_output or "无分析输出",
            analysis_results=json.dumps(analysis_results, ensure_ascii=False, indent=2),
            sql_results=json.dumps(sql_results[:20], ensure_ascii=False) if sql_results else "无 SQL 结果",
            task_results=json.dumps({k: str(v)[:500] for k, v in task_results.items()}, ensure_ascii=False),
            conversation_summary=conversation_summary or "",
            recent_history=recent_history,
        )

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"请验证该分析结果是否回答了用户问题：{user_query}"},
        ]

        response = await llm_client.chat(messages, temperature=0.1, max_tokens=1024)

        verification = self._parse_verification(response)
        logger.info(
            f"[{self.name}] verified={verification['verified']}, "
            f"confidence={verification['confidence']}, "
            f"issues={len(verification['issues'])}"
        )

        self.log_end(verification)
        return {
            "verified": verification["verified"],
            "verify_issues": verification["issues"],
            "verify_confidence": verification["confidence"],
            "verify_fix_suggestion": verification.get("fix_suggestion", ""),
        }

    @staticmethod
    def _parse_verification(response: str) -> dict:
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # 尝试从文本中提取
            return {
                "verified": "错误" not in response and "失败" not in response,
                "confidence": 0.5,
                "issues": [],
                "fix_suggestion": "",
            }
