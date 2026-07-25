"""文档分析 Agent——对上传的 PDF/Word 做内容问答、摘要、关键信息提取。"""
from __future__ import annotations

import json
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS
from src.utils.context_manager import context_manager


class DocumentAnalysisAgent(BaseAgent):
    """分析上传的 Word/PDF 文档：摘要、问答、关键信息提取。"""

    name = "document_agent"

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        self.log_start(state)

        user_query = state.get("user_query", "")
        doc_text = state.get("document_text", "")
        doc_tables = state.get("document_tables", "")
        doc_info = state.get("doc_info", {})
        rag_context = state.get("rag_context", "")
        conversation_history = state.get("conversation_history", [])

        # 统一截断
        doc_text_truncated = context_manager.truncate_text(doc_text, max_tokens=3000)
        history_text = context_manager.format_for_prompt(
            conversation_history, max_tokens=1500
        ) if conversation_history else "无历史对话"

        prompt = SYSTEM_PROMPTS["document_agent"].format(
            question=user_query,
            document_text=doc_text_truncated,
            document_tables=doc_tables or "（文档中无表格）",
            document_info=json.dumps(doc_info, ensure_ascii=False),
            rag_context=rag_context or "无相关知识",
            history=history_text,
        )

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_query},
        ]

        response = await llm_client.chat(messages, temperature=0.3, max_tokens=4096)

        logger.info(f"[{self.name}] Response length: {len(response)}")
        self.log_end({"response_length": len(response)})

        return {
            "analysis_output": response,
            "analysis_success": True,
            "analysis_results": {"document_analysis": response},
        }
