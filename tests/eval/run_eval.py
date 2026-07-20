"""离线评估运行器——批量运行 eval_cases.json 并输出准确率矩阵。"""
from __future__ import annotations

import json
import time
import sys
from pathlib import Path
from typing import Any

# 项目路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.agents.intent_agent import IntentAgent
from src.llm.client import llm_client


async def run_single_case(case: dict) -> dict[str, Any]:
    """运行单个评估用例，对比预期结果。"""
    start = time.monotonic()

    agent = IntentAgent()
    state = {
        "user_query": case["query"],
        "schema_info": {"dtypes": {}, "columns": [], "row_count": 0},
    }

    try:
        result = await agent.execute(state)
    except Exception as e:
        return {
            "id": case["id"],
            "query": case["query"],
            "expected": case["expected_intent"],
            "actual": "error",
            "match": False,
            "elapsed": round(time.monotonic() - start, 2),
            "error": str(e),
        }

    elapsed = time.monotonic() - start
    actual = result.get("intent", "unknown")

    return {
        "id": case["id"],
        "query": case["query"],
        "expected": case["expected_intent"],
        "actual": actual,
        "match": actual == case["expected_intent"],
        "elapsed": round(elapsed, 2),
        "sub_tasks": result.get("sub_tasks", []),
    }


async def main():
    eval_path = Path(__file__).parent / "eval_cases.json"
    with open(eval_path, encoding="utf-8") as f:
        cases = json.load(f)

    print(f"Running {len(cases)} evaluation cases...\n")
    results = []

    for case in cases:
        r = await run_single_case(case)
        results.append(r)
        status = "✅" if r["match"] else "❌"
        print(f"  {status} {r['id']}: expected={r['expected']}, actual={r['actual']} ({r['elapsed']}s)")

    # 汇总
    total = len(results)
    correct = sum(1 for r in results if r["match"])
    accuracy = correct / total * 100 if total > 0 else 0

    print(f"\n{'='*60}")
    print(f"Total: {total} | Correct: {correct} | Accuracy: {accuracy:.1f}%")
    print(f"Average latency: {sum(r['elapsed'] for r in results)/total:.2f}s")

    # 按难度
    for difficulty in ["easy", "medium", "hard"]:
        subset = [r for r in results if cases[[c["id"] for c in cases].index(r["id"])]["difficulty"] == difficulty]
        if subset:
            sub_acc = sum(1 for r in subset if r["match"]) / len(subset) * 100
            print(f"  {difficulty}: {len(subset)} cases, {sub_acc:.1f}%")

    # 保存报告
    report_path = Path(__file__).parent / "eval_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Evaluation Report\n\n")
        f.write(f"**Date**: {time.strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"| Metric | Value |\n|--------|-------|\n")
        f.write(f"| Total Cases | {total} |\n")
        f.write(f"| Correct | {correct} |\n")
        f.write(f"| Accuracy | {accuracy:.1f}% |\n")
        f.write(f"| Avg Latency | {sum(r['elapsed'] for r in results)/total:.2f}s |\n")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
