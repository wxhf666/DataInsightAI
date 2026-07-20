from __future__ import annotations

import json
import re
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS


# ── 简历相关关键词（用于规则层面命中） ──────────────────
_RESUME_KEYWORDS = [
    "简历", "CV", "resume", "履历", "求职", "面试",
    "简历分析", "简历优化", "简历修改", "改简历", "修改意见",
    "简历评分", "简历打分", "简历评估", "简历建议",
    "帮我看看", "帮我看", "看看我的",
    "工作经历", "实习经历", "项目经历",
    "STAR", "star法则", "量化成果",
    "岗位匹配", "JD匹配", "职位匹配",
    "优化建议", "怎么改", "如何改进", "怎么写得更好",
]


class IntentAgent(BaseAgent):
    name = "intent_agent"

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        self.log_start(state)

        user_query = state.get("user_query", "")
        schema_info = state.get("schema_info", {})
        is_document = state.get("is_document", False)
        doc_info = state.get("doc_info", {})
        document_text = state.get("document_text", "")

        # ── 规则层：快速判断是否为简历分析场景 ────────
        if is_document and self._is_resume_query(user_query, document_text, doc_info):
            logger.info("[IntentAgent] 🎯 检测到简历分析场景 → intent=resume_review")
            self.log_end({"intent": "resume_review"})
            return {
                "intent": "resume_review",
                "sub_tasks": [self._build_resume_task(user_query)],
                "intent_reasoning": "检测到简历文档 + 简历相关提问，路由至简历分析 Agent",
                "is_resume": True,
            }

        # ── 规则层：文档类型但非简历 → 文档分析 ────────
        if is_document and not schema_info.get("columns"):
            logger.info("[IntentAgent] 📄 检测到文档分析场景 → intent=document_analysis")
            self.log_end({"intent": "document_analysis"})
            return {
                "intent": "document_analysis",
                "sub_tasks": [user_query],
                "intent_reasoning": "上传文件为文档类型，路由至文档分析 Agent",
            }

        # ── LLM 层：常规数据分析意图 ──────────────────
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

    # ── 辅助方法 ──────────────────────────────────────────

    @staticmethod
    def _is_resume_query(query: str, doc_text: str, doc_info: dict) -> bool:
        """规则判断：用户查询和文档内容是否属于简历场景。"""
        # 文档文件名检测
        filename = doc_info.get("filename", "").lower()
        if any(kw in filename for kw in ["简历", "cv", "resume", "履历"]):
            return True

        # 用户查询关键词检测
        query_lower = query.lower()
        user_match = any(kw.lower() in query_lower for kw in _RESUME_KEYWORDS)
        if not user_match:
            return False

        # 文档内容检测：简历的典型特征
        # 教育背景 + 工作经历 + 联系方式 三者至少出现一个
        resume_signal_count = 0
        if re.search(r"(?:教育背景|教育经历|学历|学校|专业|学位)", doc_text):
            resume_signal_count += 1
        if re.search(r"(?:工作经历|工作经验|实习经历|项目经验|工作履历)", doc_text):
            resume_signal_count += 1
        if re.search(r"(?:电话|邮箱|手机|Email|Phone|\d{3}[-.]?\d{4}[-.]?\d{4})", doc_text):
            resume_signal_count += 1
        if re.search(r"(?:技能|技术栈|专业技能|熟练|精通)", doc_text):
            resume_signal_count += 1

        return resume_signal_count >= 1

    @staticmethod
    def _build_resume_task(query: str) -> str:
        """生成简历分析的任务描述。"""
        if any(kw in query for kw in ["评分", "打分", "多少分"]):
            return "简历评分与改进建议"
        if any(kw in query for kw in ["匹配", "JD", "岗位", "职位"]):
            return "简历与目标岗位 JD 匹配分析"
        if any(kw in query for kw in ["优化", "修改", "改", "建议", "怎么"]):
            return "简历逐段优化修改建议"
        if any(kw in query for kw in ["摘要", "总结", "概括"]):
            return "简历内容摘要提取"
        return "简历全面分析（结构解析 + 评分 + 修改建议）"
