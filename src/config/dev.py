from __future__ import annotations

from src.config.base import Settings


class DevSettings(Settings):
    """开发环境配置覆盖。"""

    log_level: str = "DEBUG"
    log_format: str = "text"
    sandbox_timeout: int = 60
    rag_rebuild_on_start: bool = False
    auth_enabled: bool = False

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }
