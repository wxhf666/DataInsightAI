"""进度推送——通过 Redis pub/sub 实时推送节点级进度事件。"""
from __future__ import annotations

from typing import Optional
import json
import time
from redis.asyncio import Redis
from loguru import logger
from src.db.redis_client import get_redis

CHANNEL_PREFIX = "progress"


async def publish_progress(
    task_id: str,
    event: str,
    node: str = "",
    progress: float = 0.0,
    result: Optional[str] = None,
    error: Optional[str] = None,
    intent: str = "",
    redis: Optional[Redis] = None,
) -> None:
    """向 Redis pub/sub 频道推送进度事件。"""
    if redis is None:
        redis = get_redis()
    if redis is None:
        return

    channel = f"{CHANNEL_PREFIX}:{task_id}"

    payload = {
        "task_id": task_id,
        "event": event,
        "node": node,
        "progress": progress,
        "timestamp": time.time(),
    }
    if result is not None:
        payload["result"] = result[:2000]
    if error is not None:
        payload["error"] = error
    if intent:
        payload["intent"] = intent

    try:
        msg = json.dumps(payload, ensure_ascii=False)
        await redis.publish(channel, msg)
        logger.debug(f"Progress published: task={task_id}, event={event}, node={node}")
    except Exception as e:
        logger.warning(f"Progress publish failed (non-fatal): {e}")


# 节点进度计算
NODE_ORDER = [
    "intent",
    "retrieve",
    "plan",
    "executor",
    "verify",
    "analysis",
    "sql",
    "document",
    "resume",
    "report",
    "finalize",
]

NODE_PROGRESS_MAP = {
    "intent": 0.05,
    "retrieve": 0.15,
    "plan": 0.25,
    "executor": 0.55,
    "verify": 0.65,
    "analysis": 0.55,
    "sql": 0.55,
    "document": 0.55,
    "resume": 0.55,
    "report": 0.85,
    "finalize": 0.95,
}


def calc_progress(node_name: str) -> float:
    """根据节点名称估算进度 (0.0 ~ 1.0)。"""
    return NODE_PROGRESS_MAP.get(node_name, 0.5)


__all__ = ["publish_progress", "calc_progress"]
