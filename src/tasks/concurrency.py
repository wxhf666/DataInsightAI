"""Redis 信号量并发控制——确保不超过 max_concurrent_analyses。"""
from __future__ import annotations

from typing import Optional
from redis.asyncio import Redis
from loguru import logger
from src.db.redis_client import get_redis
from src.config import get_settings

SEM_KEY = "concurrency:analysis_count"


async def acquire_slot(redis: Optional[Redis] = None) -> bool:
    """尝试获取一个分析执行槽位。成功返回 True，超出限制返回 False。"""
    if redis is None:
        redis = get_redis()
    if redis is None:
        return True  # 无 Redis 时放行

    settings = get_settings()
    max_concurrent = settings.max_concurrent_analyses

    current = await redis.incr(SEM_KEY)
    await redis.expire(SEM_KEY, 120)  # 防止死锁：2分钟过期

    if current > max_concurrent:
        await redis.decr(SEM_KEY)
        logger.warning(f"Concurrency limit reached: {current - 1}/{max_concurrent}")
        return False

    logger.debug(f"Slot acquired: {current}/{max_concurrent}")
    return True


async def release_slot(redis: Optional[Redis] = None) -> None:
    """释放一个分析执行槽位。"""
    if redis is None:
        redis = get_redis()
    if redis is None:
        return

    current = await redis.decr(SEM_KEY)
    if current < 0:
        await redis.set(SEM_KEY, 0)  # 防止负数
    logger.debug(f"Slot released: {max(0, current)}")


async def get_active_count(redis: Optional[Redis] = None) -> int:
    """获取当前活跃的分析数。"""
    if redis is None:
        redis = get_redis()
    if redis is None:
        return 0

    val = await redis.get(SEM_KEY)
    return int(val) if val else 0


__all__ = ["acquire_slot", "release_slot", "get_active_count"]
