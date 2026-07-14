from __future__ import annotations

from typing import TypedDict, Optional, Any


class AgentState(TypedDict, total=False):
    user_query: str
    filepath: str
    schema_info: dict[str, Any]
    rag_context: str

    intent: str
    sub_tasks: list[str]
    intent_reasoning: str

    analysis_code: str
    analysis_output: str
    analysis_results: dict[str, Any]
    analysis_success: bool

    sql_query: str
    sql_columns: list[str]
    sql_results: list[list]
    sql_success: bool

    report_markdown: str
    report_generated: bool

    charts: list[dict[str, str]]
    error: Optional[str]
    final_response: str
