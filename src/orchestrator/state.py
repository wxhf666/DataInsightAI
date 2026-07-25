from __future__ import annotations

from typing import TypedDict, Optional, Any


class AgentState(TypedDict, total=False):
    # ── Input ─────────────────────────────────────────
    user_query: str
    filepath: str
    schema_info: dict[str, Any]
    rag_context: str

    # ── Document (PDF/Word) ───────────────────────────
    is_document: bool
    document_text: str
    document_tables: str
    doc_info: dict[str, Any]

    # ── Resume Analysis ──────────────────────────────
    is_resume: bool
    jd_text: str

    # ── Tracing ───────────────────────────────────────
    request_id: str
    session_id: str
    trace_timings: dict[str, float]       # node_name → elapsed_seconds
    conversation_history: list[dict[str, str]]
    conversation_summary: str             # LLM 生成的对话历史摘要
    summary_generated_at: int             # 上次摘要覆盖到的消息索引

    # ── Intent ────────────────────────────────────────
    intent: str
    sub_tasks: list[str]
    intent_reasoning: str

    # ── Planning (Phase 4) ────────────────────────────
    task_plan: list[dict[str, Any]]       # [{"id","tool","description","depends_on"}]
    task_results: dict[str, Any]          # task_id → result
    pending_approval: bool

    # ── Analysis ──────────────────────────────────────
    analysis_code: str
    analysis_output: str
    analysis_results: dict[str, Any]
    analysis_success: bool

    # ── SQL ───────────────────────────────────────────
    sql_query: str
    sql_columns: list[str]
    sql_results: list[list]
    sql_success: bool

    # ── Verification (Phase 4) ────────────────────────
    verified: bool
    verify_issues: list[str]
    verify_confidence: float

    # ── Report ────────────────────────────────────────
    report_markdown: str
    report_generated: bool

    # ── Task Queue ────────────────────────────────────
    task_id: str
    verify_iteration_count: int
    max_verify_iterations: int

    # ── Output ────────────────────────────────────────
    charts: list[dict[str, str]]
    error: Optional[str]
    final_response: str
