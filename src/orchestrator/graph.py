"""LangGraph 工作流编排——包含 Plan → Execute → Verify 三轮转。
v2.1: 支持 checkpoint wrapper + verify 循环上限 + 任务取消检查。
"""
from __future__ import annotations

import json
import asyncio
from typing import Literal, Callable, Optional
from loguru import logger
from langgraph.graph import StateGraph, END
from redis.asyncio import Redis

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
from src.tasks.checkpoint import save_checkpoint, check_cancelled
from src.tasks.progress import publish_progress, calc_progress
from src.tasks.manager import task_manager
from src.db.redis_client import get_redis
from src.utils.context_manager import context_manager
import time

# ── 常量 ──────────────────────────────────────────────────────
MAX_VERIFY_RETRIES = 3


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
        query = f"{query}\n\n文档内容片段: {context_manager.truncate_text(doc_text, max_chars=2000)}"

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
    """按拓扑分层并行执行任务——同层无依赖任务通过 asyncio.gather 并行。

    分层规则：
      第 0 层: depends_on 为空的任务 → 全部并行
      第 N 层: 依赖 0~N-1 层的任务 → 层内并行，层间串行
    """
    logger.info("=== EXECUTOR NODE ===")
    tasks = state.get("task_plan", [])
    filepath = state.get("filepath", "")
    user_query = state.get("user_query", "")
    schema_info = state.get("schema_info", {})
    rag_context = state.get("rag_context", "")
    task_results = dict(state.get("task_results", {}))
    task_id = state.get("task_id", "")

    all_outputs: list[str] = []
    all_results: dict = {}
    any_success = False

    # 跳过已执行的任务（checkpoint 恢复）
    pending_tasks = [t for t in tasks if t["id"] not in task_results]
    if not pending_tasks:
        logger.info("All tasks already executed (from checkpoint), skipping")
        return {
            "task_results": task_results,
            "analysis_output": state.get("analysis_output", ""),
            "analysis_results": state.get("analysis_results", {}),
            "analysis_success": state.get("analysis_success", False),
        }

    # 拓扑分层
    try:
        layers = _topological_layers(pending_tasks)
    except ValueError as e:
        logger.error(f"Task plan topology error: {e}")
        return {
            "task_results": task_results,
            "analysis_output": "",
            "analysis_results": {},
            "analysis_success": False,
            "error": str(e),
        }

    logger.info(f"Task plan split into {len(layers)} layer(s): "
                f"{' | '.join('[' + ','.join(t['id'] for t in layer) + ']' for layer in layers)}")

    for layer_idx, layer in enumerate(layers):
        # v2.1: 每层开始前检查取消标志
        if task_id:
            try:
                await check_cancelled(task_id)
            except Exception:
                raise

        async def execute_one(task: dict):
            """执行单个任务，内置指数退避重试。

            返回 (task_id, result_dict | None, output_text, success)。
            异常不会向上传播（由 gather return_exceptions 兜底）。
            """
            tool_name = task.get("tool", "python_analysis")
            func = get_tool_func(tool_name)
            if func is None:
                logger.warning(f"Unknown tool: {tool_name}, falling back to python_analysis")
                func = get_tool_func("python_analysis")

            max_retries = task.get("max_retries", 3)

            for attempt in range(max_retries):
                try:
                    if tool_name == "sql_query":
                        sql_state = {
                            "user_query": task.get("description", user_query),
                            "schema_info": schema_info,
                            "filepath": filepath,
                        }
                        sql_result = await sql_agent.execute(sql_state)
                        if sql_result.get("sql_success"):
                            output = f"[SQL] {sql_result.get('sql_query', '')}\n行数: {len(sql_result.get('sql_results', []))}"
                            return (task["id"], sql_result, output, True)
                    elif tool_name == "chart_generate":
                        chart_state = {"analysis_results": all_results}
                        chart_result = await _run_chart(chart_state)
                        output = f"[Chart] {len(chart_result.get('charts', []))} chart(s) generated"
                        return (task["id"], chart_result, output, True)
                    else:
                        analysis_state = {
                            "user_query": task.get("description", user_query),
                            "schema_info": schema_info,
                            "filepath": filepath,
                            "rag_context": rag_context,
                        }
                        analysis_result = await data_analysis_agent.execute_with_retry(
                            analysis_state,
                            retry_level=attempt,
                        )
                        if analysis_result.get("analysis_success"):
                            output = analysis_result.get("analysis_output", "")
                            return (task["id"], analysis_result, output, True)
                except Exception as e:
                    logger.error(f"Task {task['id']} attempt {attempt + 1}/{max_retries} failed: {e}")
                    code_execution_errors.labels(agent=tool_name, error_type="runtime").inc()

                # 指数退避
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    logger.warning(f"Task {task['id']} retry {attempt + 1}/{max_retries} after {wait}s")
                    await asyncio.sleep(wait)

            # 所有重试均失败
            logger.error(f"Task {task['id']} failed after {max_retries} attempts")
            return (task["id"], None, "", False)

        # ── 同层并行执行 ──────────────────────────
        results = await asyncio.gather(
            *(execute_one(t) for t in layer),
            return_exceptions=True,
        )

        # ── 汇聚本层结果 ──────────────────────────
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Unexpected error in layer {layer_idx}: {result}")
                continue

            tid, tres, toutput, tsuccess = result
            task_results[tid] = tres or {"error": "task failed"}
            if toutput:
                all_outputs.append(toutput)
            if tsuccess and tres:
                # SQL 结果合并
                if tres.get("sql_success"):
                    all_results.update({"sql_" + tid: tres.get("sql_results", [])})
                # 分析结果合并
                if tres.get("analysis_results"):
                    all_results.update(tres.get("analysis_results", {}))
                any_success = True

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
    """LLM 验证分析结果是否满足需求。v2.1: 增加 verify 循环计数器。"""
    logger.info("=== VERIFY NODE ===")
    count = state.get("verify_iteration_count", 0) + 1
    logger.info(f"Verify iteration: {count}/{state.get('max_verify_iterations', MAX_VERIFY_RETRIES)}")
    result = await verify_agent.execute_with_trace(dict(state))
    result["verify_iteration_count"] = count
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
        response_parts.append(f"## 分析结果\n\n```\n{context_manager.truncate_text(state['analysis_output'], max_chars=2000)}\n```")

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


# ── 拓扑分层 ────────────────────────────────────────────────

def _topological_layers(task_plan: list[dict]) -> list[list[dict]]:
    """将 task_plan 按依赖关系分层，每层内任务可并行执行。

    第 0 层: depends_on 为空的任务
    第 N 层: 依赖已完成层级的任务

    检测循环依赖并抛出 ValueError。
    """
    remaining: dict[str, dict] = {t["id"]: t for t in task_plan}
    layers: list[list[dict]] = []

    while remaining:
        layer = [
            t for t in remaining.values()
            if all(d not in remaining for d in t.get("depends_on", []))
        ]
        if not layer:
            raise ValueError(
                f"循环依赖或缺失依赖: {list(remaining.keys())}。"
                f"请检查 depends_on 字段。"
            )
        layers.append(layer)
        for t in layer:
            del remaining[t["id"]]

    return layers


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
    """验证不通过 → 重新执行；通过 → 报告。v2.1: 上限保护。"""
    if state.get("verified") or state.get("verify_confidence", 0) >= 0.7:
        return "report"

    # v2.1: 达到最大验证次数 → 强制进 report
    max_iter = state.get("max_verify_iterations", MAX_VERIFY_RETRIES)
    count = state.get("verify_iteration_count", 0)
    if count >= max_iter:
        logger.warning(f"Max verify iterations ({max_iter}) reached, proceeding to report")
        return "report"

    # 验证失败，回退到 executor 重新执行
    if state.get("verify_fix_suggestion"):
        logger.info(f"Verification failed (attempt {count}/{max_iter}), retrying execution")
        return "executor"
    return "report"


def route_after_report(state: AgentState) -> Literal["finalize", END]:
    if state.get("report_generated"):
        return "finalize"
    return END


# ── Graph 构建 ──────────────────────────────────────────────

# ── Checkpoint Wrapper ──────────────────────────────────────

async def _checkpoint_wrapper(
    node_func: Callable,
    node_name: str,
    state: AgentState,
) -> dict:
    """节点包装器：执行前检查取消，执行后保存 checkpoint 并推送进度。"""
    task_id = state.get("task_id", "")

    # 1. 检查取消
    if task_id:
        await check_cancelled(task_id)

        # 更新任务状态为 running
        current = await task_manager.get_task(task_id)
        if current and current.status.value == "queued":
            await task_manager.set_running(task_id)

    # 2. 推送节点开始
    progress = calc_progress(node_name)
    if task_id:
        await publish_progress(task_id, "node_start", node=node_name, progress=progress)

    # 3. 执行原始节点
    try:
        result = await node_func(state)
    except Exception as e:
        if task_id:
            await publish_progress(task_id, "node_error", node=node_name, error=str(e))
        raise

    # 4. 合并结果 + 保存 checkpoint
    merged = dict(state) | result
    if task_id:
        await save_checkpoint(task_id, node_name, merged)

        # 更新 TaskManager 中的进度
        await task_manager.update_progress(task_id, node_name, progress)

        # 推送节点完成
        intent = merged.get("intent", "")
        await publish_progress(task_id, "node_complete", node=node_name, progress=progress, intent=intent)

    return result


def _wrap_all_nodes(redis: Optional[Redis] = None) -> dict[str, Callable]:
    """创建所有节点的 checkpoint 包装版本。"""
    wrap = lambda name, fn: (
        lambda state: _checkpoint_wrapper(fn, name, state)
    )
    return {
        "intent": wrap("intent", intent_node),
        "retrieve": wrap("retrieve", retrieve_node),
        "plan": wrap("plan", plan_node),
        "executor": wrap("executor", executor_node),
        "verify": wrap("verify", verify_node),
        "analysis": wrap("analysis", analysis_node),
        "sql": wrap("sql", sql_node),
        "document": wrap("document", document_node),
        "resume": wrap("resume", resume_node),
        "report": wrap("report", report_node),
        "finalize": wrap("finalize", finalize_node),
    }


def build_graph() -> StateGraph:
    """构建标准 graph（无 checkpoint，向后兼容）。"""
    nodes = {
        "intent": intent_node, "retrieve": retrieve_node,
        "plan": plan_node, "executor": executor_node, "verify": verify_node,
        "analysis": analysis_node, "sql": sql_node,
        "document": document_node, "resume": resume_node,
        "report": report_node, "finalize": finalize_node,
    }
    return _build_graph(nodes)


def build_checkpointed_graph(redis: Optional[Redis] = None) -> StateGraph:
    """构建带 checkpoint 的 graph（arq worker 使用）。"""
    logger.info("Building checkpointed graph (v2.1)")
    nodes = _wrap_all_nodes(redis)
    return _build_graph(nodes)


def _build_graph(nodes: dict[str, Callable]) -> StateGraph:
    """内部：构建 StateGraph 并注册节点/边。"""
    workflow = StateGraph(AgentState)

    # 节点注册
    for name, func in nodes.items():
        workflow.add_node(name, func)

    # 边定义
    workflow.set_entry_point("intent")
    workflow.add_edge("intent", "retrieve")

    # 条件路由：retrieve → plan | analysis | sql | document | resume
    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"plan": "plan", "analysis": "analysis", "sql": "sql", "document": "document", "resume": "resume"},
    )

    # plan → executor → verify ↻ executor (验证失败回退，上限保护)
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
    workflow.add_edge("document", "report")
    workflow.add_edge("resume", "report")

    # report → finalize → END
    workflow.add_conditional_edges(
        "report",
        route_after_report,
        {"finalize": "finalize", END: END},
    )
    workflow.add_edge("finalize", END)

    return workflow.compile()


# 兼容：标准 graph（无 checkpoint）
analysis_graph = build_graph()
logger.info("LangGraph workflow compiled successfully (v2.1: Plan→Execute→Verify + checkpoint support)")
