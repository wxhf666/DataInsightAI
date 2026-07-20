"""统一日志模块——支持结构化日志 + 请求上下文绑定。"""
from __future__ import annotations

import sys
from loguru import logger
from src.config import get_settings

settings = get_settings()

# ── 默认 extra 值，确保任何 logger 调用都不会因为缺少 extra 而报错 ──
logger.configure(extra={
    "request_id": "-",
    "session_id": "-",
    "agent": "",
    "elapsed": 0,
})

logger.remove()

# ── 控制台输出 ──────────────────────────────────────────
logger.add(
    sys.stderr,
    level=settings.log_level,
    format=(
        "<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | "
        "<cyan>{extra[request_id]:<12}</cyan> | "
        "{extra[agent]:<16} | "
        "<level>{message}</level>"
    ),
    backtrace=True,
    diagnose=settings.log_level == "DEBUG",
)

# ── 结构化 JSON 日志 ─────────────────────────────────────
if settings.log_format == "json":
    logger.add(
        "logs/app_{time:YYYY-MM-DD}.jsonl",
        rotation="50 MB",
        retention="30 days",
        level=settings.log_level,
        format=(
            '{{"time": "{time}", "level": "{level}", '
            '"request_id": "{extra[request_id]}", '
            '"session_id": "{extra[session_id]}", '
            '"agent": "{extra[agent]}", '
            '"message": "{message}", '
            '"elapsed": {extra[elapsed]}}}'
        ),
        serialize=False,
    )


def bind_context(request_id: str = "-", session_id: str = "-") -> None:
    """绑定当前请求的追踪上下文到 logger extra 字段。"""
    logger.configure(extra={
        "request_id": request_id,
        "session_id": session_id,
        "agent": "",
        "elapsed": 0,
    })


def with_agent_context(agent_name: str):
    """临时覆盖 agent extra 字段，用于 Agent 执行期间的日志标记。"""
    return logger.bind(agent=agent_name)


__all__ = ["logger", "bind_context", "with_agent_context"]
