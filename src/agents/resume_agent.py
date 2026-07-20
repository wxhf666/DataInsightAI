"""简历分析 Agent——结构解析、多维评分、逐段建议、JD 匹配。

触发场景：
- 上传 PDF/Word 格式的简历后，检测为简历内容
- 用户问"分析这份简历""帮我看简历""怎么改"等
"""

from __future__ import annotations

import json
import re
from typing import Any
from loguru import logger
from src.agents.base import BaseAgent
from src.llm.client import llm_client
from src.llm.prompts import SYSTEM_PROMPTS


class ResumeAgent(BaseAgent):
    """专业简历分析与修改建议 Agent。"""

    name = "resume_agent"

    # ── 角色关键词：用于检测简历是否为数据分析相关 ──────
    DATA_ROLES_KEYWORDS = [
        "数据分析", "数据科学", "数据挖掘", "数据工程", "BI", "商业智能",
        "机器学习", "算法", "量化", "统计", "大数据", "ETL", "数据仓库",
        "data analyst", "data scientist", "data engineer", "ML engineer",
        "business intelligence", "machine learning",
    ]

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        self.log_start(state)

        user_query = state.get("user_query", "")
        resume_text = state.get("document_text", "")
        rag_context = state.get("rag_context", "")
        conversation_history = state.get("conversation_history", [])
        jd_text = state.get("jd_text", "")
        doc_info = state.get("doc_info", {})

        # ── 预分析：本地解析简历结构 ─────────────────
        sections = self._parse_sections(resume_text)
        basic_metrics = self._calculate_basic_metrics(resume_text)
        role_hint = self._detect_target_role(resume_text)

        # 截断处理：简历通常 500-3000 字，保留全部
        max_text_len = 6000
        resume_truncated = resume_text[:max_text_len]
        if len(resume_text) > max_text_len:
            resume_truncated += f"\n\n... (共 {len(resume_text)} 字符，截断至 {max_text_len})"

        # 格式化对话历史
        history_text = ""
        if conversation_history:
            parts = []
            for m in conversation_history[-6:]:
                role = "用户" if m["role"] == "user" else "AI"
                parts.append(f"{role}: {m['content'][:200]}")
            history_text = "\n".join(parts)

        # ── 根据问题类型选择 prompt ─────────────────
        if self._is_quick_query(user_query):
            # 快速查询：用轻量 prompt
            prompt = SYSTEM_PROMPTS["resume_quick"].format(
                resume_text=resume_truncated,
            )
            temperature = 0.2
            max_tokens = 2048
            is_quick = True
        else:
            # 完整分析
            prompt = SYSTEM_PROMPTS["resume_agent"].format(
                resume_text=resume_truncated,
                jd_text=jd_text or "（未提供 JD，请跳过 JD 匹配分析部分）",
                rag_context=rag_context or "无",
                history=history_text or "无",
                question=user_query,
            )
            temperature = 0.3
            max_tokens = 4096
            is_quick = False

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_query},
        ]

        response = await llm_client.chat(messages, temperature=temperature, max_tokens=max_tokens)

        # ── 后处理：解析 JSON 快速模式的结果 ─────────
        parsed_results = {
            "sections": sections,
            "metrics": basic_metrics,
            "role_hint": role_hint,
            "is_quick": is_quick,
        }

        if is_quick:
            try:
                json_match = re.search(r"\{[\s\S]*\}", response)
                if json_match:
                    parsed = json.loads(json_match.group(0))
                    parsed_results["structured"] = parsed
            except (json.JSONDecodeError, KeyError):
                logger.warning("[ResumeAgent] Failed to parse quick response as JSON")

        logger.info(f"[{self.name}] Response length: {len(response)}, sections: {len(sections)}")

        self.log_end({"response_length": len(response), "sections_count": len(sections)})

        return {
            "analysis_output": response,
            "analysis_success": True,
            "analysis_results": {
                "resume_analysis": response,
                "parsed": parsed_results,
            },
        }

    # ── 本地辅助方法 ──────────────────────────────────────

    def _parse_sections(self, text: str) -> dict[str, str]:
        """解析简历的主要模块。"""
        sections = {}

        patterns = {
            "个人信息": r"(?:姓名|电话|邮箱|手机|性别|出生|年龄|地址|所在地)",
            "教育背景": r"(?:教育背景|教育经历|学历|学校|专业|学位|Education)",
            "工作经历": r"(?:工作经历|工作经验|实习经历|工作履历|Employment|Experience|Work)",
            "项目经历": r"(?:项目经历|项目经验|Projects|个人项目)",
            "技能": r"(?:技能|专业技能|技术栈|Skills|Tech)",
            "证书": r"(?:证书|认证|资格证书|Certification)",
            "自我评价": r"(?:自我评价|个人评价|自我介绍|Summary|Profile)",
        }

        lines = text.split("\n")
        current_section = "其他"
        sections[current_section] = ""

        for line in lines:
            matched = False
            for section_name, pattern in patterns.items():
                if re.search(pattern, line, re.IGNORECASE):
                    if section_name != current_section:
                        current_section = section_name
                        if current_section not in sections:
                            sections[current_section] = ""
                        matched = True
                        break
            if not matched:
                sections[current_section] += line + "\n"

        # 滤除未匹配的原始 section
        sections.pop("其他", None)

        return sections

    def _calculate_basic_metrics(self, text: str) -> dict[str, Any]:
        """计算简历的基础指标。"""
        lines = [l for l in text.split("\n") if l.strip()]

        # 统计含数字/百分比的要点
        quantified = 0
        total_bullets = 0
        for line in lines:
            if line.strip().startswith(("-", "•", "*", "·", "●", "◆")) or line.strip()[0].isdigit():
                total_bullets += 1
                if re.search(r"\d+[%％]|\d+\.?\d*\s*(万|亿|k|w|m|b)?\s*(用户|增长|提升|降低|减少|增加)", line):
                    quantified += 1

        # 检测弱动词密度
        weak_verbs = ["负责", "参与", "协助", "了解", "熟悉"]
        weak_count = sum(text.count(v) for v in weak_verbs)

        # 检测第一人称
        first_person_count = len(re.findall(r"我[^们]", text))

        # 篇幅检查
        char_count = len(text)
        length_ok = 500 <= char_count <= 4000

        return {
            "char_count": char_count,
            "line_count": len(lines),
            "length_ok": length_ok,
            "total_bullets": total_bullets,
            "quantified_bullets": quantified,
            "quantification_rate": round(quantified / max(total_bullets, 1), 2),
            "weak_verb_count": weak_count,
            "first_person_count": first_person_count,
        }

    def _detect_target_role(self, text: str) -> str:
        """根据简历内容推断目标岗位方向。"""
        text_lower = text.lower()
        for keyword in self.DATA_ROLES_KEYWORDS:
            if keyword.lower() in text_lower:
                return keyword
        return "通用"

    @staticmethod
    def _is_quick_query(query: str) -> bool:
        """判断是否为快速查询（不需要完整5步分析）。"""
        quick_patterns = ["评分", "打分", "多少分", "关键词", "技能匹配", "快速看", "简单看"]
        return any(p in query for p in quick_patterns)
