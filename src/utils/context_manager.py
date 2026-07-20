"""上下文管理器——对话历史压缩与窗口管理。"""
from __future__ import annotations

import tiktoken
from loguru import logger
from src.config import get_settings


class ContextManager:
    """管理 LLM 上下文窗口：压缩历史对话、防止超 token 限制。"""

    def __init__(self, max_tokens: int | None = None):
        settings = get_settings()
        self.max_tokens = max_tokens or settings.context_max_tokens
        self.max_history = settings.max_conversation_history
        try:
            self._encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._encoder = None

    def estimate_tokens(self, text: str) -> int:
        """估算文本 token 数。"""
        if self._encoder:
            return len(self._encoder.encode(text))
        # 回退：中文 ~1.5 字/token，英文 ~4 字/token
        return len(text) // 2

    def estimate_messages_tokens(self, messages: list[dict]) -> int:
        return sum(self.estimate_tokens(m.get("content", "")) for m in messages)

    def trim_history(
        self,
        history: list[dict[str, str]],
        reserved_tokens: int = 4000,
    ) -> list[dict[str, str]]:
        """保留最近 N 轮对话，超出 `max_tokens - reserved_tokens` 的做摘要压缩。

        reserved_tokens: 预留给 system prompt + 当前 query + RAG context 的空间。
        """
        if not history:
            return []

        available = self.max_tokens - reserved_tokens
        if available <= 0:
            return []

        trimmed = list(history)

        # 限制轮数
        if len(trimmed) > self.max_history * 2:
            trimmed = trimmed[-(self.max_history * 2):]

        # 按 token 数裁剪（从旧到新）
        while self.estimate_messages_tokens(trimmed) > available and len(trimmed) > 2:
            # 移除最旧的一轮（一对 user + assistant）
            if trimmed[0].get("role") == "user":
                trimmed = trimmed[2:] if len(trimmed) >= 2 else trimmed[1:]
            else:
                trimmed = trimmed[1:]

        logger.info(
            f"Context trimmed: {len(history)} → {len(trimmed)} messages, "
            f"~{self.estimate_messages_tokens(trimmed)} tokens"
        )
        return trimmed

    def summarize_history(self, history: list[dict[str, str]]) -> str:
        """将早期对话压缩为一句摘要（供 LLM 在 prompt 中使用）。"""
        if not history or len(history) <= 2:
            return ""

        # 提取关键信息：用户问了什么，做了什么分析
        user_queries = [m["content"][:200] for m in history if m["role"] == "user"]
        summary = "用户此前进行了以下分析：\n"
        for i, q in enumerate(user_queries[-5:], 1):
            summary += f"{i}. {q}\n"
        return summary

    def format_for_prompt(self, history: list[dict[str, str]], max_tokens: int = 4000) -> str:
        """将历史对话格式化为可注入 prompt 的文本。"""
        trimmed = self.trim_history(history, reserved_tokens=max_tokens)
        if not trimmed:
            return "无历史对话"

        lines = ["## 对话历史"]
        for m in trimmed:
            role = "用户" if m["role"] == "user" else "AI"
            lines.append(f"**{role}**: {m['content'][:500]}")
        return "\n".join(lines)


context_manager = ContextManager()
