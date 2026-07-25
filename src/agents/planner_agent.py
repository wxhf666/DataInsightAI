"""任务规划 Agent——将用户意图展开为可执行、有依赖关系的 Task Plan DAG。"""
from __future__ import annotations

import json
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS
from src.tools.registry import get_tools_for_llm
from src.utils.context_manager import context_manager


class PlannerAgent(BaseAgent):
    """根据用户意图 + 数据 Schema + RAG 知识，生成结构化的任务执行计划。"""

    name = "planner_agent"

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        self.log_start(state)

        user_query = state.get("user_query", "")
        schema_info = state.get("schema_info", {})
        intent = state.get("intent", "")
        sub_tasks = state.get("sub_tasks", [])
        rag_context = state.get("rag_context", "")
        conversation_summary = state.get("conversation_summary", "")
        conversation_history = state.get("conversation_history", [])

        # 格式化近期对话历史
        recent_history = context_manager.format_for_prompt(
            conversation_history, max_tokens=2000
        ) if conversation_history else ""

        prompt = SYSTEM_PROMPTS["planner_agent"].format(
            intent=intent,
            sub_tasks=json.dumps(sub_tasks, ensure_ascii=False),
            schema=json.dumps(schema_info, ensure_ascii=False, indent=2),
            rag_context=rag_context or "无相关知识",
            question=user_query,
            conversation_summary=conversation_summary or "",
            recent_history=recent_history,
        )

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"请规划以下分析任务：{user_query}"},
        ]

        tools = get_tools_for_llm()
        response = await llm_client.chat_with_tools(messages, tools=tools, temperature=0.1)

        # 解析 LLM 返回的任务计划
        task_plan = self._parse_plan(response)
        logger.info(f"[{self.name}] Generated {len(task_plan)} tasks: {[t.get('id') for t in task_plan]}")

        self.log_end({"task_count": len(task_plan)})
        return {
            "task_plan": task_plan,
            "task_results": {},
            "pending_approval": True,  # 默认需要用户确认（Phase 5）
        }

    @staticmethod
    def _parse_plan(response: dict) -> list[dict[str, Any]]:
        """从 LLM 响应中解析任务计划。"""
        if response.get("type") == "tool_calls":
            # LLM 直接返回了 tool_calls → 转为 task 列表
            tasks = []
            for i, tc in enumerate(response["tool_calls"]):
                tasks.append({
                    "id": f"task_{i + 1}",
                    "tool": tc["name"],
                    "description": "",
                    "parameters": tc["arguments"],
                    "depends_on": [],
                    "retry_count": 0,
                    "max_retries": 3,
                })
            return tasks

        # 文本响应 → 尝试解析 JSON
        content = response.get("content", "")
        try:
            data = json.loads(content)
            return data.get("tasks", [])
        except json.JSONDecodeError:
            logger.warning(f"[PlannerAgent] Could not parse plan from response, using default single task")
            return [{
                "id": "task_1",
                "tool": "python_analysis",
                "description": "automated analysis",
                "parameters": {},
                "depends_on": [],
                "retry_count": 0,
                "max_retries": 3,
            }]
