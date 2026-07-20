"""Prometheus 指标定义与采集。"""
from __future__ import annotations

from prometheus_client import Counter, Histogram, Gauge, generate_latest, CollectorRegistry

REGISTRY = CollectorRegistry(auto_describe=True)

# ── 业务指标 ─────────────────────────────────────────────
analysis_requests = Counter(
    "analysis_requests_total",
    "Total analysis requests processed",
    ["intent", "status"],  # status: success | error
    registry=REGISTRY,
)

analysis_duration = Histogram(
    "analysis_duration_seconds",
    "End-to-end analysis duration",
    ["intent"],
    buckets=(2, 5, 10, 20, 30, 45, 60, 120, 300),
    registry=REGISTRY,
)

llm_tokens = Counter(
    "llm_tokens_total",
    "LLM token usage",
    ["agent", "type"],  # type: input | output
    registry=REGISTRY,
)

llm_call_duration = Histogram(
    "llm_call_duration_seconds",
    "LLM API call duration",
    ["agent"],
    buckets=(0.5, 1, 2, 5, 10, 20, 40, 60),
    registry=REGISTRY,
)

active_analyses = Gauge(
    "active_analyses",
    "Currently running analysis sessions",
    registry=REGISTRY,
)

code_execution_errors = Counter(
    "code_execution_errors_total",
    "Code execution errors",
    ["agent", "error_type"],  # error_type: timeout | syntax | runtime | dangerous
    registry=REGISTRY,
)

rag_retrieval_duration = Histogram(
    "rag_retrieval_duration_seconds",
    "RAG retrieval duration",
    buckets=(0.01, 0.05, 0.1, 0.5, 1, 2),
    registry=REGISTRY,
)


def get_metrics() -> bytes:
    """生成 Prometheus 文本格式的指标。"""
    return generate_latest(REGISTRY)


__all__ = [
    "analysis_requests",
    "analysis_duration",
    "llm_tokens",
    "llm_call_duration",
    "active_analyses",
    "code_execution_errors",
    "rag_retrieval_duration",
    "get_metrics",
]
