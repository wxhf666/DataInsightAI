from __future__ import annotations

import time
import uuid
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from contextlib import asynccontextmanager
from loguru import logger
from src.config import get_settings
from src.api.routes import upload, chat, tasks
from src.rag.retriever import retriever
from src.utils.metrics import get_metrics
from src.utils.logger import bind_context
from src.db.redis_client import init_redis, close_redis


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting DataInsight AI...")

    # ── Redis ──────────────────────────────────────
    redis = await init_redis()
    if redis:
        app.state.redis = redis
        logger.info("Redis ready — async task queue enabled")
    else:
        logger.warning("Redis unavailable — falling back to sync mode")

    # ── 知识库 ─────────────────────────────────────
    try:
        retriever.build_knowledge_base()
    except Exception as e:
        logger.warning(f"Knowledge base build skipped: {e}")

    yield

    # ── 优雅关闭 ───────────────────────────────────
    logger.info("Shutting down DataInsight AI...")
    await close_redis()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="DataInsight AI",
        description="智能数据分析 Agent 平台",
        version="0.2.0",
        lifespan=lifespan,
    )

    # ── CORS ────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request ID 中间件 ───────────────────────────────
    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        rid = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
        request.state.request_id = rid
        bind_context(request_id=rid, session_id="-")
        start = time.monotonic()

        response = await call_next(request)

        elapsed = time.monotonic() - start
        response.headers["X-Request-ID"] = rid
        response.headers["X-Response-Time"] = f"{elapsed:.3f}s"
        return response

    # ── Routes ──────────────────────────────────────────
    app.include_router(upload.router)
    app.include_router(chat.router)
    app.include_router(tasks.router)

    @app.get("/health")
    async def health():
        redis_ok = False
        try:
            r = getattr(app.state, "redis", None)
            if r:
                redis_ok = await r.ping()
        except Exception:
            pass

        return {
            "status": "ok",
            "version": "0.3.0",
            "model": settings.llm_model,
            "kb_docs": retriever.vector_store.count(),
            "redis": "connected" if redis_ok else "unavailable",
        }

    @app.get("/metrics")
    async def metrics():
        """Prometheus 指标端点。"""
        return Response(content=get_metrics(), media_type="text/plain; charset=utf-8")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "src.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
