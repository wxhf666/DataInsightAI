from __future__ import annotations

import json
from typing import Literal
from loguru import logger
from langgraph.graph import StateGraph, END
from src.orchestrator.state import AgentState
from src.agents.intent_agent import IntentAgent
from src.agents.data_analysis_agent import DataAnalysisAgent
from src.agents.sql_agent import SQLAgent
from src.agents.reporter_agent import ReporterAgent
from src.rag.retriever import retriever


intent_agent = IntentAgent()
data_analysis_agent = DataAnalysisAgent()
sql_agent = SQLAgent()
reporter_agent = ReporterAgent()


async def intent_node(state: AgentState) -> dict:
    logger.info("=== INTENT NODE ===")
    result = await intent_agent.execute(dict(state))
    return result


async def retrieve_node(state: AgentState) -> dict:
    logger.info("=== RETRIEVE NODE ===")
    query = state.get("user_query", "")
    context_docs = retriever.retrieve(query, top_k=3)
    return {"rag_context": "\n\n---\n\n".join(context_docs)}


async def analysis_node(state: AgentState) -> dict:
    logger.info("=== ANALYSIS NODE ===")
    result = await data_analysis_agent.execute(dict(state))
    return result


async def sql_node(state: AgentState) -> dict:
    logger.info("=== SQL NODE ===")
    result = await sql_agent.execute(dict(state))
    return result


async def report_node(state: AgentState) -> dict:
    logger.info("=== REPORT NODE ===")
    result = await reporter_agent.execute(dict(state))
    return result


async def finalize_node(state: AgentState) -> dict:
    logger.info("=== FINALIZE NODE ===")

    response_parts = []

    if state.get("analysis_output"):
        response_parts.append(f"## 分析结果\n\n```\n{state['analysis_output'][:2000]}\n```")

    if state.get("sql_results"):
        cols = state.get("sql_columns", [])
        rows = state.get("sql_results", [])[:50]
        table_md = "| " + " | ".join(cols) + " |\n"
        table_md += "| " + " | ".join(["---"] * len(cols)) + " |\n"
        for row in rows:
            table_md += "| " + " | ".join(str(c) for c in row) + " |\n"
        response_parts.append(f"## SQL 查询结果\n\n{table_md}")

    if state.get("report_markdown"):
        response_parts.append(f"## 分析报告\n\n{state['report_markdown']}")

    if not response_parts:
        response_parts.append("抱歉，未能完成分析，请重试。")

    final = "\n\n".join(response_parts)
    return {"final_response": final}


def route_after_intent(state: AgentState) -> Literal["retrieve", "analysis", "sql"]:
    intent = state.get("intent", "")
    if intent in ("specific_query",):
        return "sql"
    return "analysis"


def route_after_analysis(state: AgentState) -> Literal["report", END]:
    if state.get("analysis_success") or state.get("sql_success"):
        return "report"
    return END


def should_query_sql(state: AgentState) -> Literal["sql", "report"]:
    intent = state.get("intent", "")
    if intent in ("specific_query", "exploratory_analysis"):
        if not state.get("sql_success"):
            return "sql"
    return "report"


def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("intent", intent_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("analysis", analysis_node)
    workflow.add_node("sql", sql_node)
    workflow.add_node("report", report_node)
    workflow.add_node("finalize", finalize_node)

    workflow.set_entry_point("intent")
    workflow.add_edge("intent", "retrieve")
    workflow.add_conditional_edges(
        "retrieve",
        route_after_intent,
        {"analysis": "analysis", "sql": "sql"},
    )
    workflow.add_conditional_edges(
        "analysis",
        route_after_analysis,
        {"report": "report", END: END},
    )
    workflow.add_edge("sql", "report")
    workflow.add_edge("report", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()


analysis_graph = build_graph()
logger.info("LangGraph workflow compiled successfully")
