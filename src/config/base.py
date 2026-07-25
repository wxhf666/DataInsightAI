from __future__ import annotations

import os
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """全局配置基类。环境相关覆盖在 dev.py / prod.py 中。"""

    # ── LLM ──────────────────────────────────────────────
    openai_api_key: str = ""
    openai_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_max_retries: int = 3
    llm_timeout: float = 120.0
    llm_connect_timeout: float = 10.0

    # ── Embedding ────────────────────────────────────────
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"

    # ── Vector Store ─────────────────────────────────────
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "data_analysis_knowledge"

    # ── Database ─────────────────────────────────────────
    database_url: str = "sqlite:///app.db"

    # ── Redis / Task Queue ──────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    redis_max_connections: int = 20
    redis_socket_timeout: float = 5.0
    arq_queue_name: str = "data_insight:queue"
    arq_job_timeout: int = 600
    arq_retry_attempts: int = 1
    checkpoint_ttl: int = 86400
    task_result_ttl: int = 3600

    # ── Server ───────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    streamlit_port: int = 8600

    # ── Logging ──────────────────────────────────────────
    log_level: str = "INFO"
    log_format: str = "text"  # "text" | "json"

    # ── Sandbox ──────────────────────────────────────────
    sandbox_timeout: int = 30
    max_upload_size_mb: int = 50
    max_concurrent_analyses: int = 5

    # ── RAG ──────────────────────────────────────────────
    rag_top_k: int = 3
    rag_rebuild_on_start: bool = False

    # ── Auth (Phase 6) ───────────────────────────────────
    api_keys: str = ""  # 逗号分隔的有效 API Key 列表
    auth_enabled: bool = False

    # ── Rate Limit ───────────────────────────────────────
    rate_limit_max_requests: int = 20
    rate_limit_window_seconds: int = 60

    # ── Context ──────────────────────────────────────────
    max_conversation_history: int = 10
    context_max_tokens: int = 8000
    context_summary_trigger: int = 12        # 对话消息数超过此值触发 LLM 摘要
    context_summary_max_tokens: int = 500    # 摘要的最大 token 数

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }

    def get_api_key_set(self) -> set[str]:
        """返回有效的 API Key 集合。"""
        if not self.api_keys:
            return set()
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    """单例配置，按环境自动选择子类。"""
    env = os.getenv("APP_ENV", "dev").lower()
    if env == "prod" or env == "production":
        from src.config.prod import ProdSettings
        return ProdSettings()
    else:
        from src.config.dev import DevSettings
        return DevSettings()
