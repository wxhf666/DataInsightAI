from __future__ import annotations

import json
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS


class ReporterAgent(BaseAgent):
    name = "reporter_agent"

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        self.log_start(state)

        analysis_results = {
            "intent": state.get("intent", ""),
            "sub_tasks": state.get("sub_tasks", []),
            "analysis_output": state.get("analysis_output", ""),
            "analysis_results": state.get("analysis_results", {}),
            "sql_results": state.get("sql_results", []),
            "sql_columns": state.get("sql_columns", []),
        }
        rag_context = state.get("rag_context", "")
        user_query = state.get("user_query", "")

        prompt = SYSTEM_PROMPTS["reporter_agent"].format(
            analysis_results=json.dumps(analysis_results, ensure_ascii=False, indent=2),
            rag_context=rag_context or "无相关知识",
        )

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_query},
        ]

        report = await llm_client.chat(messages, temperature=0.4, max_tokens=4096)

        logger.info(f"[{self.name}] Report generated, length: {len(report)}")
        self.log_end({"report_length": len(report)})
        return {
            "report_markdown": report,
            "report_generated": True,
        }
