"""LLM-as-Judge 评估器——用 LLM 评估分析质量。"""
from __future__ import annotations

import json
from loguru import logger
from src.llm.client import llm_client


JUDGE_PROMPT = """你是一个数据分析质量评审专家。请评估以下分析结果的质量。

用户问题：{query}

分析结果：
{result}

评分维度（每项 1-5 分）：
1. 相关性 (relevance)：分析是否直接回答了用户问题？
2. 完整性 (completeness)：是否覆盖了所有关键维度？
3. 准确性 (accuracy)：计算方法和数据是否合理？
4. 可读性 (readability)：输出格式是否清晰？

请返回 JSON：
{{"relevance": N, "completeness": N, "accuracy": N, "readability": N, "overall": N, "comments": "..."}}
"""


class AnalysisJudge:
    """用 LLM 评估分析质量的自动化工具。"""

    @staticmethod
    async def evaluate(query: str, result: str) -> dict:
        prompt = JUDGE_PROMPT.format(query=query, result=result[:3000])
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "请评分"},
        ]

        try:
            response = await llm_client.chat(messages, temperature=0.1, max_tokens=512)
            return json.loads(response)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"Judge evaluation failed: {e}")
            return {
                "relevance": 0, "completeness": 0, "accuracy": 0,
                "readability": 0, "overall": 0,
                "comments": f"Evaluation error: {e}",
            }

    @staticmethod
    async def batch_evaluate(cases: list[dict]) -> list[dict]:
        """批量评估多个查询-结果对。"""
        results = []
        for case in cases:
            r = await AnalysisJudge.evaluate(case["query"], case["result"])
            results.append({**case, "scores": r})
        return results
