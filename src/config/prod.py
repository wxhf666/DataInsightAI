from __future__ import annotations

from pydantic import field_validator
from src.config.base import Settings


class ProdSettings(Settings):
    """生产环境配置覆盖。
    敏感项必须从环境变量注入，不允许通过 .env 文件默认值。
    """

    log_level: str = "INFO"
    log_format: str = "json"
    sandbox_timeout: int = 30
    auth_enabled: bool = True
    rag_rebuild_on_start: bool = False

    @field_validator("openai_api_key")
    @classmethod
    def require_api_key(cls, v: str) -> str:
        if not v:
            raise ValueError("openai_api_key must be set in production")
        return v

    @field_validator("redis_url")
    @classmethod
    def require_redis(cls, v: str) -> str:
        if not v:
            raise ValueError("redis_url must be set in production")
        return v

    @field_validator("api_keys")
    @classmethod
    def require_api_keys(cls, v: str) -> str:
        if not v:
            raise ValueError("api_keys must be set in production (comma-separated)")
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }
