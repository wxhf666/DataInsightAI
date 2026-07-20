"""LangGraph 工作流编排——包含 Plan → Execute → Verify 三轮转。"""
from __future__ import annotations

import json
import asyncio
from typing import Literal
from loguru import logger
from langgraph.graph import StateGraph, END
from src.orchestrator.state import AgentState
from src.agents.intent_agent import IntentAgent
from src.agents.planner_agent import PlannerAgent
from src.agents.data_analysis_agent import DataAnalysisAgent
from src.agents.sql_agent import SQLAgent
from src.agents.verify_agent import VerifyAgent
from src.agents.reporter_agent import ReporterAgent
from src.agents.document_agent import DocumentAnalysisAgent
from src.agents.resume_agent import ResumeAgent
from src.rag.retriever import retriever
from src.tools.registry import get_tool_func
from src.utils.metrics import analysis_requests, analysis_duration, active_analyses, code_execution_errors
import time


# ── Agent 实例 ──────────────────────────────────────────────
intent_agent = IntentAgent()
planner_agent = PlannerAgent()
data_analysis_agent = DataAnalysisAgent()
sql_agent = SQLAgent()
verify_agent = VerifyAgent()
reporter_agent = ReporterAgent()
document_agent = DocumentAnalysisAgent()
resume_agent = ResumeAgent()


# ── 节点函数 ────────────────────────────────────────────────

async def intent_node(state: AgentState) -> dict:
    logger.info("=== INTENT NODE ===")
    result = await intent_agent.execute_with_trace(dict(state))
    return result


async def retrieve_node(state: AgentState) -> dict:
    logger.info("=== RETRIEVE NODE ===")
    query = state.get("user_query", "")

    # 文档类型：用文档内容构建检索上下文
    if state.get("is_document"):
        doc_text = state.get("document_text", "")
        query = f"{query}\n\n文档内容片段: {doc_text[:2000]}"

    start = time.monotonic()
    context_docs = retriever.retrieve(query, top_k=3)
    elapsed = time.monotonic() - start

    timings = state.get("trace_timings", {})
    timings["retrieve"] = round(elapsed, 3)
    return {"rag_context": "\n\n---\n\n".join(context_docs), "trace_timings": timings}


async def plan_node(state: AgentState) -> dict:
    """生成结构化任务计划。"""
    logger.info("=== PLAN NODE ===")
    result = await planner_agent.execute_with_trace(dict(state))
    return result


async def executor_node(state: AgentState) -> dict:
    """按 DAG 拓扑序逐个执行计划中的任务。"""
    logger.info("=== EXECUTOR NODE ===")
    tasks = state.get("task_plan", [])
    filepath = state.get("filepath", "")
    user_query = state.get("user_query", "")
    schema_info = state.get("schema_info", {})
    rag_context = state.get("rag_context", "")
    task_results = dict(state.get("task_results", {}))

    # 拓扑排序：按 depends_on 确定执行顺序
    executed = set(task_results.keys())
    all_outputs: list[str] = []
    all_results: dict = {}
    any_success = False

    # 最多重试所有未完成任务的轮数
    for _round in range(3):
        remaining = [t for t in tasks if t["id"] not in executed]
        if not remaining:
            break

        for task in remaining:
            # 检查依赖是否已满足
            deps = task.get("depends_on", [])
            if not all(d in executed for d in deps):
                continue

            tool_name = task.get("tool", "python_analysis")
            func = get_tool_func(tool_name)
            if func is None:
                logger.warning(f"Unknown tool: {tool_name}, falling back to python_analysis")
                func = get_tool_func("python_analysis")

            retry_count = task.get("retry_count", 0)
            max_retries = task.get("max_retries", 3)

            success = False
            while retry_count < max_retries and not success:
                try:
                    if tool_name == "sql_query":
                        # SQL Agent 生成 SQL + 执行
                        sql_state = {
                            "user_query": task.get("description", user_query),
                            "schema_info": schema_info,
                            "filepath": filepath,
                        }
                        sql_result = await sql_agent.execute(sql_state)
                        task_results[task["id"]] = sql_result
                        if sql_result.get("sql_success"):
                            all_results.update({"sql_" + task["id"]: sql_result.get("sql_results", [])})
                            all_outputs.append(f"[SQL] {sql_result.get('sql_query', '')}\n行数: {len(sql_result.get('sql_results', []))}")
                            success = True
                    elif tool_name == "chart_generate":
                        chart_state = {"analysis_results": all_results}
                        chart_result = await _run_chart(chart_state)
                        task_results[task["id"]] = chart_result
                        all_outputs.append(f"[Chart] {len(chart_result.get('charts', []))} chart(s) generated")
                        success = True
                    else:
                        # Python analysis
                        analysis_state = {
                            "user_query": task.get("description", user_query),
                            "schema_info": schema_info,
                            "filepath": filepath,
                            "rag_context": rag_context,
                        }
                        analysis_result = await data_analysis_agent.execute_with_retry(
                            analysis_state,
                            retry_level=retry_count,
                        )
                        task_results[task["id"]] = analysis_result
                        if analysis_result.get("analysis_success"):
                            all_outputs.append(analysis_result.get("analysis_output", ""))
                            all_results.update(analysis_result.get("analysis_results", {}))
                            success = True
                except Exception as e:
                    logger.error(f"Task {task['id']} failed: {e}")
                    code_execution_errors.labels(agent=tool_name, error_type="runtime").inc()

                if not success:
                    retry_count += 1
                    task["retry_count"] = retry_count
                    logger.warning(f"Task {task['id']} retry {retry_count}/{max_retries}")

            if success:
                any_success = True
            executed.add(task["id"])

    return {
        "task_results": task_results,
        "analysis_output": "\n".join(all_outputs),
        "analysis_results": all_results,
        "analysis_success": any_success,
    }


async def analysis_node(state: AgentState) -> dict:
    """兼容节点——单步 Python 分析（用于简单意图）。"""
    logger.info("=== ANALYSIS NODE (legacy) ===")
    result = await data_analysis_agent.execute_with_trace(dict(state))
    return result


async def sql_node(state: AgentState) -> dict:
    """兼容节点——单步 SQL 查询（用于 simple specific_query）。"""
    logger.info("=== SQL NODE (legacy) ===")
    result = await sql_agent.execute_with_trace(dict(state))
    return result


async def verify_node(state: AgentState) -> dict:
    """LLM 验证分析结果是否满足需求。"""
    logger.info("=== VERIFY NODE ===")
    result = await verify_agent.execute_with_trace(dict(state))
    return result


async def report_node(state: AgentState) -> dict:
    logger.info("=== REPORT NODE ===")
    result = await reporter_agent.execute_with_trace(dict(state))
    return result


async def document_node(state: AgentState) -> dict:
    """文档分析节点——对上传的 PDF/Word 做内容分析。"""
    logger.info("=== DOCUMENT NODE ===")
    result = await document_agent.execute_with_trace(dict(state))
    return result


async def resume_node(state: AgentState) -> dict:
    """简历分析节点——结构解析 + 多维评分 + 逐段建议 + JD 匹配。"""
    logger.info("=== RESUME NODE ===")
    result = await resume_agent.execute_with_trace(dict(state))
    return result


async def finalize_node(state: AgentState) -> dict:
    logger.info("=== FINALIZE NODE ===")

    response_parts = []

    # 展示任务计划
    if state.get("task_plan"):
        task_md = "## 执行计划\n\n"
        for t in state["task_plan"]:
            status = "✅" if t["id"] in state.get("task_results", {}) else "⏳"
            task_md += f"- {status} **{t['id']}**: {t.get('description', t.get('tool', ''))}\n"
        response_parts.append(task_md)

    if state.get("analysis_output"):
        response_parts.append(f"## 分析结果\n\n```\n{state['analysis_output'][:2000]}\n```")

    if state.get("sql_results"):
        cols = state.get("sql_columns", [])
        rows = state.get("sql_results", [])[:50]
        if cols:
            table_md = "| " + " | ".join(cols) + " |\n"
            table_md += "| " + " | ".join(["---"] * len(cols)) + " |\n"
            for row in rows:
                table_md += "| " + " | ".join(str(c) for c in row) + " |\n"
            response_parts.append(f"## SQL 查询结果\n\n{table_md}")

    # 验证结果
    if state.get("verify_issues"):
        issues_md = "## 验证结果\n\n"
        if state.get("verified"):
            issues_md += f"✅ 分析通过验证 (置信度: {state.get('verify_confidence', 0):.0%})\n"
        else:
            issues_md += "⚠️ 存在以下问题:\n"
            for issue in state["verify_issues"]:
                issues_md += f"- {issue}\n"
        response_parts.append(issues_md)

    if state.get("report_markdown"):
        response_parts.append(f"## 分析报告\n\n{state['report_markdown']}")

    if not response_parts:
        response_parts.append("抱歉，未能完成分析，请重试。")

    final = "\n\n".join(response_parts)

    # 指标记录
    intent = state.get("intent", "unknown")
    status = "success" if (state.get("analysis_success") or state.get("report_generated")) else "error"
    analysis_requests.labels(intent=intent, status=status).inc()
    active_analyses.dec()

    return {"final_response": final}


# ── 辅助函数 ────────────────────────────────────────────────

async def _run_chart(state: dict) -> dict:
    """运行图表生成（在 executor 中调用）。"""
    try:
        from src.tools.chart_generator import chart_generator
        charts = chart_generator.auto_chart(state.get("analysis_results", {}))
        return {"charts": charts}
    except Exception as e:
        logger.error(f"Chart generation failed: {e}")
        return {"charts": []}


# ── 路由函数 ────────────────────────────────────────────────

def route_after_retrieve(state: AgentState) -> Literal["plan", "analysis", "sql", "document", "resume"]:
    """Intent 之后决定走 Planner / Analysis / SQL / Document / Resume。"""
    # 简历分析 → 简历分析节点
    if state.get("is_resume") or state.get("intent") == "resume_review":
        return "resume"

    # 文档类型 → 文档分析节点
    if state.get("is_document"):
        return "document"

    intent = state.get("intent", "")
    sub_tasks = state.get("sub_tasks", [])

    # 如果有多个子任务或涉及多种工具 → 走 Planner
    if len(sub_tasks) > 1:
        return "plan"
    # 特定查询 → 直接 SQL
    if intent == "specific_query":
        return "sql"
    # 需要可视化的 → 走 Planner（生成多步计划）
    if intent in ("visualization", "report_generation"):
        return "plan"
    return "analysis"


def route_after_plan(state: AgentState) -> Literal["executor", END]:
    """计划生成后进入执行。"""
    if state.get("task_plan"):
        return "executor"
    return END


def route_after_executor(state: AgentState) -> Literal["verify", "report"]:
    """执行后是否验证。"""
    if state.get("analysis_success") or state.get("task_results"):
        return "verify"
    return "report"


def route_after_verify(state: AgentState) -> Literal["report", "executor"]:
    """验证不通过 → 重新执行；通过 → 报告。"""
    if state.get("verified") or state.get("verify_confidence", 0) >= 0.7:
        return "report"
    # 验证失败，回退到 executor 重新执行
    if state.get("verify_fix_suggestion"):
        logger.info("Verification failed, retrying execution with fix suggestion")
        return "executor"
    return "report"


def route_after_report(state: AgentState) -> Literal["finalize", END]:
    if state.get("report_generated"):
        return "finalize"
    return END


# ── Graph 构建 ──────────────────────────────────────────────

def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    # 节点注册
    workflow.add_node("intent", intent_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("plan", plan_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("verify", verify_node)
    workflow.add_node("analysis", analysis_node)
    workflow.add_node("sql", sql_node)
    workflow.add_node("document", document_node)     # 文档分析
    workflow.add_node("resume", resume_node)         # 简历分析
    workflow.add_node("report", report_node)
    workflow.add_node("finalize", finalize_node)

    # 边定义
    workflow.set_entry_point("intent")
    workflow.add_edge("intent", "retrieve")

    # 条件路由：retrieve → plan | analysis | sql | document | resume
    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"plan": "plan", "analysis": "analysis", "sql": "sql", "document": "document", "resume": "resume"},
    )

    # plan → executor → verify ↻ executor (验证失败回退)
    workflow.add_edge("plan", "executor")
    workflow.add_conditional_edges(
        "executor",
        route_after_executor,
        {"verify": "verify", "report": "report"},
    )
    workflow.add_conditional_edges(
        "verify",
        route_after_verify,
        {"report": "report", "executor": "executor"},
    )

    # 分析节点 → report
    workflow.add_edge("analysis", "report")
    workflow.add_edge("sql", "report")
    workflow.add_edge("document", "report")           # 文档分析 → report
    workflow.add_edge("resume", "report")             # 简历分析 → report

    # report → finalize → END
    workflow.add_conditional_edges(
        "report",
        route_after_report,
        {"finalize": "finalize", END: END},
    )
    workflow.add_edge("finalize", END)

    return workflow.compile()


analysis_graph = build_graph()
logger.info("LangGraph workflow compiled successfully (v2: Plan→Execute→Verify)")
