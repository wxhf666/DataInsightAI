from __future__ import annotations

from src.config.base import Settings


class DevSettings(Settings):
    """开发环境配置覆盖。"""

    log_level: str = "DEBUG"
    log_format: str = "text"
    sandbox_timeout: int = 60
    rag_rebuild_on_start: bool = False
    auth_enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"
    arq_job_timeout: int = 600
    checkpoint_ttl: int = 3600

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }
