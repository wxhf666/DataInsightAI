"""Redis 连接池管理——单例模式，集成到 FastAPI lifespan。"""
from __future__ import annotations

from typing import Optional
import redis.asyncio as aioredis
from redis.asyncio import Redis
from loguru import logger
from src.config import get_settings

_redis: Optional[Redis] = None


async def init_redis() -> Redis:
    """初始化 Redis 连接池。在 FastAPI lifespan startup 中调用。"""
    global _redis
    settings = get_settings()

    if not settings.redis_url:
        logger.warning("REDIS_URL not configured, Redis features disabled")
        return None

    try:
        _redis = aioredis.from_url(
            settings.redis_url,
            max_connections=settings.redis_max_connections,
            socket_timeout=settings.redis_socket_timeout,
            decode_responses=True,
        )
        await _redis.ping()
        logger.info(f"Redis connected: {settings.redis_url} (max_connections={settings.redis_max_connections})")
    except Exception as e:
        logger.error(f"Redis connection failed: {e}. Redis features disabled.")
        _redis = None

    return _redis


async def close_redis() -> None:
    """关闭 Redis 连接池。在 FastAPI lifespan shutdown 中调用。"""
    global _redis
    if _redis is not None:
        await _redis.aclose()
        _redis = None
        logger.info("Redis connection pool closed")


def get_redis() -> Optional[Redis]:
    """获取 Redis 客户端单例。可能为 None（Redis 未配置/不可用）。"""
    return _redis


async def get_redis_or_raise() -> Redis:
    """获取 Redis 客户端，不可用时抛出异常。"""
    r = get_redis()
    if r is None:
        raise RuntimeError("Redis is not available. Check REDIS_URL configuration.")
    return r


__all__ = ["init_redis", "close_redis", "get_redis", "get_redis_or_raise"]
