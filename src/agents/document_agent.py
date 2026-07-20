"""文档分析 Agent——对上传的 PDF/Word 做内容问答、摘要、关键信息提取。"""
from __future__ import annotations

import json
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS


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

        # 截断过长文本以适配 token 限制
        max_text_len = 8000
        doc_text_truncated = doc_text[:max_text_len]
        if len(doc_text) > max_text_len:
            doc_text_truncated += f"\n\n... (文档共 {len(doc_text)} 字符，以上为前 {max_text_len} 字符)"

        # 格式化对话历史
        history_text = ""
        if conversation_history:
            history_parts = []
            for m in conversation_history[-6:]:
                role = "用户" if m["role"] == "user" else "AI"
                history_parts.append(f"{role}: {m['content'][:300]}")
            history_text = "\n".join(history_parts)

        prompt = SYSTEM_PROMPTS["document_agent"].format(
            question=user_query,
            document_text=doc_text_truncated,
            document_tables=doc_tables or "（文档中无表格）",
            document_info=json.dumps(doc_info, ensure_ascii=False),
            rag_context=rag_context or "无相关知识",
            history=history_text or "无历史对话",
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
