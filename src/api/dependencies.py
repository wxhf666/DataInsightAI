"""API 依赖注入：限流、认证。"""
from __future__ import annotations

import time
import asyncio
from collections import defaultdict
from typing import Optional
from fastapi import Request, HTTPException, Security
from fastapi.security import APIKeyHeader
from loguru import logger
from redis.asyncio import Redis
from src.config import get_settings
from src.db.redis_client import get_redis


# ── 限流器接口 ────────────────────────────────────────────

class BaseRateLimiter:
    """限流器基类。"""
    async def check(self, client_id: str) -> None:
        raise NotImplementedError


# ── 内存限流器（fallback） ─────────────────────────────────

class MemoryRateLimiter(BaseRateLimiter):
    """基于内存滑动窗口的简易限流器。Redis 不可用时使用。"""

    def __init__(self, max_requests: int = 10, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window = window_seconds
        self._clients: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, client_id: str) -> None:
        async with self._lock:
            now = time.monotonic()
            self._clients[client_id] = [
                t for t in self._clients[client_id]
                if now - t < self.window
            ]
            if len(self._clients[client_id]) >= self.max_requests:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded: {self.max_requests} requests per {self.window}s",
                )
            self._clients[client_id].append(now)


# ── Redis 限流器（生产级） ─────────────────────────────────

class RedisRateLimiter(BaseRateLimiter):
    """基于 Redis 排序集合的滑动窗口限流器——多进程安全，重启不丢失。"""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window = window_seconds

    async def check(self, client_id: str) -> None:
        redis = get_redis()
        if redis is None:
            return  # Redis 不可用，放行

        key = f"ratelimit:{client_id}"
        now = time.time()
        window_start = now - self.window

        async with redis.pipeline() as pipe:
            pipe.zremrangebyscore(key, 0, window_start)  # 清理过期
            pipe.zcard(key)                                # 当前窗口请求数
            pipe.zadd(key, {str(now): now})              # 添加本次
            pipe.expire(key, self.window * 2)              # TTL
            results = await pipe.execute()

        count = results[1]  # zcard 的结果
        if count >= self.max_requests:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: {self.max_requests} requests per {self.window}s",
            )


# ── 自适应限流器 ──────────────────────────────────────────

_rate_limiter: Optional[BaseRateLimiter] = None


def get_rate_limiter() -> BaseRateLimiter:
    """获取限流器实例（优先 Redis，fallback 内存）。"""
    global _rate_limiter
    if _rate_limiter is None:
        settings = get_settings()
        redis = get_redis()
        if redis is not None:
            _rate_limiter = RedisRateLimiter(
                max_requests=settings.rate_limit_max_requests,
                window_seconds=settings.rate_limit_window_seconds,
            )
            logger.info("Using Redis rate limiter")
        else:
            _rate_limiter = MemoryRateLimiter(
                max_requests=settings.rate_limit_max_requests,
                window_seconds=settings.rate_limit_window_seconds,
            )
            logger.info("Using memory rate limiter (Redis unavailable)")
    return _rate_limiter


# 兼容旧代码
rate_limiter = MemoryRateLimiter(max_requests=20, window_seconds=60)


# ── API Key 认证（Phase 6 启用） ────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(request: Request, api_key: str = Security(api_key_header)):
    """验证 API Key（仅在 auth_enabled=True 时生效）。"""
    settings = get_settings()
    if not settings.auth_enabled:
        return None  # 认证未启用，放行

    if not api_key:
        raise HTTPException(status_code=401, detail="API Key required")

    valid_keys = settings.get_api_key_set()
    if api_key not in valid_keys:
        logger.warning(f"Invalid API key attempt: {api_key[:8]}...")
        raise HTTPException(status_code=401, detail="Invalid API Key")

    return api_key
