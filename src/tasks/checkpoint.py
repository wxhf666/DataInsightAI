"""AgentState checkpoint——序列化到 Redis，支持任务断点恢复。"""
from __future__ import annotations

from typing import Optional, Any
from datetime import datetime, timedelta
import json
from redis.asyncio import Redis
from loguru import logger
from src.db.redis_client import get_redis
from src.config import get_settings


def _serialize_state(state: dict[str, Any]) -> dict[str, Any]:
    """将 AgentState 中的非 JSON 类型转为可序列化格式。"""
    serialized = {}
    for key, value in state.items():
        if isinstance(value, datetime):
            serialized[key] = {"__type__": "datetime", "value": value.isoformat()}
        elif isinstance(value, timedelta):
            serialized[key] = {"__type__": "timedelta", "seconds": value.total_seconds()}
        elif key in ("_redis",):
            # 跳过不可序列化字段
            continue
        elif isinstance(value, dict):
            serialized[key] = _serialize_state(value)
        elif isinstance(value, list):
            serialized[key] = [
                _serialize_state(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            # 尝试 JSON 序列化
            try:
                json.dumps(value)
                serialized[key] = value
            except (TypeError, ValueError):
                serialized[key] = str(value)
    return serialized


def _deserialize_state(data: dict[str, Any]) -> dict[str, Any]:
    """将 Redis 中取出的数据还原 AgentState 类型。"""
    deserialized = {}
    for key, value in data.items():
        if isinstance(value, dict) and "__type__" in value:
            type_name = value["__type__"]
            if type_name == "datetime":
                deserialized[key] = datetime.fromisoformat(value["value"])
            elif type_name == "timedelta":
                deserialized[key] = timedelta(seconds=value["seconds"])
            else:
                deserialized[key] = value
        elif isinstance(value, dict):
            deserialized[key] = _deserialize_state(value)
        else:
            deserialized[key] = value
    return deserialized


async def save_checkpoint(
    task_id: str,
    node_name: str,
    state: dict[str, Any],
    redis: Optional[Redis] = None,
) -> None:
    """在节点执行后保存 AgentState checkpoint 到 Redis。"""
    if redis is None:
        redis = get_redis()
    if redis is None:
        return

    settings = get_settings()

    try:
        serialized = _serialize_state(state)
        serialized["_last_node"] = node_name

        checkpoint_key = f"checkpoint:{task_id}"
        node_key = f"checkpoint:{task_id}:{node_name}"

        # 保存完整 checkpoint
        payload = json.dumps(serialized, ensure_ascii=False)
        await redis.set(checkpoint_key, payload, ex=settings.checkpoint_ttl)
        # 也保存每节点的快照（调试用）
        await redis.set(node_key, payload, ex=settings.checkpoint_ttl)

        logger.debug(f"Checkpoint saved: task={task_id}, node={node_name}")
    except Exception as e:
        logger.warning(f"Checkpoint save failed (non-fatal): {e}")


async def load_checkpoint(
    task_id: str,
    redis: Optional[Redis] = None,
) -> Optional[dict[str, Any]]:
    """加载最新的 checkpoint，用于任务恢复。"""
    if redis is None:
        redis = get_redis()
    if redis is None:
        return None

    try:
        checkpoint_key = f"checkpoint:{task_id}"
        data = await redis.get(checkpoint_key)
        if data:
            state = json.loads(data)
            node = state.pop("_last_node", "unknown")
            logger.info(f"Checkpoint loaded: task={task_id}, last_node={node}")
            return _deserialize_state(state)
    except Exception as e:
        logger.warning(f"Checkpoint load failed: {e}")

    return None


async def delete_checkpoint(
    task_id: str,
    redis: Optional[Redis] = None,
) -> None:
    """任务完成后清理 checkpoint。"""
    if redis is None:
        redis = get_redis()
    if redis is None:
        return

    try:
        # 删除所有以 checkpoint:{task_id} 开头的 key
        pattern = f"checkpoint:{task_id}*"
        cursor = 0
        while True:
            cursor, keys = await redis.scan(cursor, match=pattern, count=100)
            if keys:
                await redis.delete(*keys)
            if cursor == 0:
                break
    except Exception as e:
        logger.warning(f"Checkpoint cleanup failed: {e}")


async def check_cancelled(task_id: str, redis: Optional[Redis] = None) -> None:
    """检查任务取消标志，被取消则抛出 TaskCancelledError。"""
    if redis is None:
        redis = get_redis()
    if redis is None:
        return

    from src.tasks.models import TaskCancelledError

    cancel_key = f"cancel:{task_id}"
    if await redis.exists(cancel_key):
        raise TaskCancelledError(task_id)


__all__ = [
    "save_checkpoint",
    "load_checkpoint",
    "delete_checkpoint",
    "check_cancelled",
]
