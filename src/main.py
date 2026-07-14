from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from loguru import logger
from src.config import get_settings
from src.api.routes import upload, chat
from src.rag.retriever import retriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting DataInsight AI...")

    try:
        retriever.build_knowledge_base()
    except Exception as e:
        logger.warning(f"Knowledge base build skipped: {e}")

    yield

    logger.info("Shutting down DataInsight AI...")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="DataInsight AI",
        description="智能数据分析 Agent 平台",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(upload.router)
    app.include_router(chat.router)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "model": settings.llm_model,
            "kb_docs": retriever.vector_store.count(),
        }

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
