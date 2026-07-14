from __future__ import annotations

import json
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS


class IntentAgent(BaseAgent):
    name = "intent_agent"

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        self.log_start(state)

        user_query = state.get("user_query", "")
        schema_info = state.get("schema_info", {})

        system_prompt = SYSTEM_PROMPTS["intent_agent"]
        user_prompt = f"用户问题：{user_query}\n\n数据 Schema：{json.dumps(schema_info, ensure_ascii=False)}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = await llm_client.chat(messages, temperature=0.1)

        try:
            intent_data = json.loads(response)
        except json.JSONDecodeError:
            intent_data = {
                "intent": "exploratory_analysis",
                "sub_tasks": [user_query],
                "reasoning": "Failed to parse intent, defaulting to exploratory analysis",
            }

        logger.info(f"[{self.name}] Intent: {intent_data.get('intent')}")
        logger.info(f"[{self.name}] Sub-tasks: {intent_data.get('sub_tasks')}")

        self.log_end(intent_data)
        return {
            "intent": intent_data.get("intent"),
            "sub_tasks": intent_data.get("sub_tasks", []),
            "intent_reasoning": intent_data.get("reasoning", ""),
        }
