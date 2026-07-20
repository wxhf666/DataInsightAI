"""API 依赖注入：限流、认证。"""
from __future__ import annotations

import time
import asyncio
from collections import defaultdict
from fastapi import Request, HTTPException, Security
from fastapi.security import APIKeyHeader
from loguru import logger
from src.config import get_settings


# ── 限流器（单机版，生产环境应换 Redis sliding window） ───
class RateLimiter:
    """基于滑动窗口的简易限流器。"""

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


# 全局限流器实例
rate_limiter = RateLimiter(max_requests=20, window_seconds=60)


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
