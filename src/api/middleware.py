"""全局中间件：异常处理、请求计时。"""
from __future__ import annotations

import time
from fastapi import Request
from fastapi.responses import JSONResponse
from loguru import logger
from src.utils.metrics import analysis_errors


async def global_exception_handler(request: Request, call_next):
    """捕获未处理异常，返回统一错误格式。"""
    start = time.monotonic()
    try:
        return await call_next(request)
    except Exception as e:
        elapsed = time.monotonic() - start
        rid = getattr(request.state, "request_id", "-")
        logger.bind(request_id=rid).exception(
            f"Unhandled error after {elapsed:.2f}s: {e}"
        )
        analysis_errors.labels(intent="unknown", status="error").inc()
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "request_id": rid,
                "detail": str(e) if logger._core.handlers else "",
            },
        )
