"""上下文管理器——对话历史压缩、LLM 摘要、Token 预算分配、统一截断。

所有对话历史裁剪和摘要逻辑的唯一入口。
"""
from __future__ import annotations

import tiktoken
from loguru import logger
from src.config import get_settings


class ContextManager:
    """管理 LLM 上下文窗口：截断、摘要、Token 预算分配。"""

    # ── Token 预算权重（按 Agent 类型） ──────────────
    BUDGET_PROFILES: dict[str, dict[str, float]] = {
        "planner":        {"history": 0.3, "docs": 0.4, "sql": 0.2, "analysis": 0.1},
        "data_analysis":  {"history": 0.2, "docs": 0.1, "sql": 0.6, "analysis": 0.1},
        "reporter":       {"history": 0.2, "docs": 0.1, "sql": 0.2, "analysis": 0.5},
        "verify":         {"history": 0.1, "docs": 0.1, "sql": 0.4, "analysis": 0.4},
        "document":       {"history": 0.3, "docs": 0.6, "sql": 0.0, "analysis": 0.1},
        "resume":         {"history": 0.3, "docs": 0.1, "sql": 0.0, "analysis": 0.6},
        "default":        {"history": 0.25, "docs": 0.25, "sql": 0.25, "analysis": 0.25},
    }

    def __init__(self, max_tokens: int | None = None):
        settings = get_settings()
        self.max_tokens = max_tokens or settings.context_max_tokens
        self.max_history = settings.max_conversation_history
        self.summary_trigger = settings.context_summary_trigger
        self.summary_max_tokens = settings.context_summary_max_tokens
        try:
            self._encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._encoder = None

    # ── Token 估算 ─────────────────────────────────────

    def estimate_tokens(self, text: str) -> int:
        """估算文本 token 数。"""
        if self._encoder:
            return len(self._encoder.encode(text))
        # 回退：中文 ~1.5 字/token，英文 ~4 字/token
        return len(text) // 2

    def estimate_messages_tokens(self, messages: list[dict]) -> int:
        """估算消息列表 token 总数。"""
        return sum(self.estimate_tokens(m.get("content", "")) for m in messages)

    # ── 统一截断 ───────────────────────────────────────

    def truncate_text(
        self,
        text: str,
        max_chars: int | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """统一文本截断。优先 max_chars，其次 max_tokens。尽量在句子边界截断。

        Args:
            text: 待截断文本
            max_chars: 最大字符数（None=不限制）
            max_tokens: 最大 token 数（None=不限制）

        Returns:
            截断后的文本。若截断会附加长度提示。
        """
        if not text:
            return ""

        limit = max_chars
        if limit is None and max_tokens is not None:
            # token → 字符估算：中文场景约 2 chars/token
            limit = max_tokens * 2

        if limit is None or len(text) <= limit:
            return text

        truncated = text[:limit]
        # 尝试在最后一句的末尾截断
        for sep in ("\n\n", "\n", "。", ". ", " ", ""):
            idx = truncated.rfind(sep)
            if idx > limit // 2:
                truncated = truncated[:idx + len(sep)]
                break

        truncated = truncated.rstrip()
        truncated += f"\n\n... (原文共 {len(text)} 字符，已截断至 {len(truncated)} 字符)"
        return truncated

    def truncate_history(
        self,
        history: list[dict[str, str]],
        max_messages: int | None = None,
        max_chars_per_message: int | None = None,
        reserved_tokens: int = 4000,
    ) -> list[dict[str, str]]:
        """统一对话历史截断。替代各 agent 中的 ad-hoc 实现。

        Args:
            history: 对话历史列表 [{"role": "user/assistant", "content": "..."}]
            max_messages: 最多保留的消息数（None=使用配置默认值）
            max_chars_per_message: 单条消息最大字符数（None=不截断单条）
            reserved_tokens: 预留给 system prompt + 当前 query + RAG 的空间

        Returns:
            截断后的消息列表（从旧到新）
        """
        if not history:
            return []

        available = self.max_tokens - reserved_tokens
        if available <= 0:
            return []

        # 1. 按消息数限制
        msg_limit = max_messages or self.max_history * 2
        trimmed = list(history[-msg_limit:])

        # 2. 按单条消息长度限制
        if max_chars_per_message:
            trimmed = [
                {**m, "content": m["content"][:max_chars_per_message]}
                if len(m["content"]) > max_chars_per_message else m
                for m in trimmed
            ]

        # 3. 按 token 数裁剪（从旧到新移除）
        while self.estimate_messages_tokens(trimmed) > available and len(trimmed) > 2:
            if trimmed[0].get("role") == "user":
                trimmed = trimmed[2:] if len(trimmed) >= 2 else trimmed[1:]
            else:
                trimmed = trimmed[1:]

        logger.debug(
            f"Context trimmed: {len(history)} → {len(trimmed)} messages, "
            f"~{self.estimate_messages_tokens(trimmed)} tokens"
        )
        return trimmed

    # ── LLM 摘要 ───────────────────────────────────────

    def should_summarize(self, history: list[dict[str, str]]) -> bool:
        """判断是否需要触发 LLM 摘要。

        条件：历史消息数超过 summary_trigger（默认 12 条 = 6 轮）。
        """
        return len(history) > self.summary_trigger

    async def summarize_conversation(
        self,
        history: list[dict[str, str]],
        existing_summary: str | None = None,
    ) -> str:
        """使用 LLM 将对话历史压缩为结构化摘要。

        支持 incremental 模式：传入已有摘要 + 新增消息，生成合并摘要。

        Args:
            history: 需要摘要的对话历史（通常是最早的 N 条）
            existing_summary: 已有的旧摘要（incremental 模式）

        Returns:
            不超过 500 token 的结构化摘要文本。
        """
        if not history:
            return existing_summary or ""

        # 延迟导入避免循环依赖
        from src.llm.client import llm_client
        from src.llm.prompts import SYSTEM_PROMPTS

        prompt_template = SYSTEM_PROMPTS.get("conversation_summarizer", "")
        if not prompt_template:
            logger.warning("conversation_summarizer prompt not found, using fallback")
            return self.summarize_history(history)

        # 构建对话文本
        history_text_parts = []
        for m in history:
            role = "用户" if m["role"] == "user" else "AI"
            history_text_parts.append(f"**{role}**: {m['content'][:500]}")
        history_text = "\n".join(history_text_parts)

        # 已有摘要段
        summary_section = ""
        if existing_summary:
            summary_section = f"## 已有摘要（在此基础补充）\n{existing_summary}\n\n"

        prompt = prompt_template.format(
            existing_summary_section=summary_section,
            conversation_history=history_text,
        )

        try:
            response = await llm_client.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=self.summary_max_tokens,
            )
            logger.info(f"Conversation summarized: {len(history)} msgs → {len(response)} chars")
            return response.strip()
        except Exception as e:
            logger.error(f"LLM summarization failed: {e}, falling back to template summary")
            return self.summarize_history(history)

    def summarize_history(self, history: list[dict[str, str]]) -> str:
        """无 LLM 的模板化摘要（兜底方案）。"""
        if not history or len(history) <= 2:
            return ""

        user_queries = [m["content"][:200] for m in history if m["role"] == "user"]
        lines = ["用户此前进行了以下分析："]
        for i, q in enumerate(user_queries[-5:], 1):
            lines.append(f"{i}. {q}")
        return "\n".join(lines)

    # ── Token 预算分配 ─────────────────────────────────

    def assemble_context(
        self,
        *,
        history: list[dict[str, str]] | None = None,
        summary: str = "",
        documents: str = "",
        sql_results: str = "",
        analysis_output: str = "",
        agent_type: str = "default",
        reserved_tokens: int = 4000,
    ) -> dict[str, str]:
        """按 Token 预算分配各上下文槽位。

        不同 agent 类型有不同的权重配置，见 BUDGET_PROFILES。

        Args:
            history: 近期对话历史
            summary: 对话摘要（早期历史的压缩）
            documents: RAG 文档内容
            sql_results: SQL 查询结果
            analysis_output: 分析输出
            agent_type: Agent 类型（planner/data_analysis/reporter/verify/default）
            reserved_tokens: 预留给 system prompt 的空间

        Returns:
            dict with keys: history_text, summary_text, docs_text, sql_text, analysis_text
        """
        profile = self.BUDGET_PROFILES.get(agent_type, self.BUDGET_PROFILES["default"])
        available = self.max_tokens - reserved_tokens
        if available <= 0:
            available = self.max_tokens // 2

        budget = {k: max(200, int(v * available)) for k, v in profile.items()}

        history_list = history or []

        # 合并摘要 + 近期历史
        history_text = ""
        if summary:
            history_text = f"## 对话摘要\n{summary}\n\n"
            budget["history"] = max(200, budget["history"] - self.estimate_tokens(summary))
        history_text += self.format_for_prompt(history_list, max_tokens=budget["history"])

        return {
            "history_text": history_text,
            "summary_text": summary,
            "docs_text": self.truncate_text(documents, max_tokens=budget["docs"]) if documents else "",
            "sql_text": self.truncate_text(sql_results, max_tokens=budget["sql"]) if sql_results else "",
            "analysis_text": self.truncate_text(analysis_output, max_tokens=budget["analysis"]) if analysis_output else "",
        }

    # ── 格式化 ─────────────────────────────────────────

    def format_for_prompt(
        self,
        history: list[dict[str, str]],
        max_tokens: int = 4000,
    ) -> str:
        """将对话历史格式化为可注入 prompt 的 Markdown 文本。"""
        trimmed = self.truncate_history(history, reserved_tokens=self.max_tokens - max_tokens)
        if not trimmed:
            return "无历史对话"

        lines = ["## 对话历史"]
        for m in trimmed:
            role = "用户" if m["role"] == "user" else "AI"
            lines.append(f"**{role}**: {m['content'][:500]}")
        return "\n".join(lines)


# 模块级单例
context_manager = ContextManager()
