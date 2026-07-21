"""arq worker——独立进程执行 LangGraph 分析任务。"""
from __future__ import annotations

import asyncio
from typing import Any
from arq import create_pool
from arq.connections import RedisSettings, ArqRedis
from arq.worker import create_worker
from redis.asyncio import Redis
from loguru import logger

from src.config import get_settings
from src.orchestrator.state import AgentState
from src.tasks.models import TaskCancelledError
from src.tasks.checkpoint import load_checkpoint, delete_checkpoint, check_cancelled
from src.tasks.progress import publish_progress
from src.tasks.concurrency import acquire_slot, release_slot
from src.tasks.manager import task_manager
from src.db.redis_client import init_redis, close_redis, get_redis

settings = get_settings()


# ── Job 函数 ──────────────────────────────────────────────

async def execute_analysis_job(ctx: dict, task_id: str, initial_state: dict) -> dict:
    """
    arq job 入口——执行完整的 LangGraph 分析流水线。

    生命周期：
    1. 检查/加载 checkpoint（支持断点恢复）
    2. 获取并发槽位
    3. 运行 graph（每个节点自动 checkpoint）
    4. 保存结果到 SQLite
    5. 清理 checkpoint + 释放槽位
    """
    redis: Redis = ctx.get("redis") or get_redis()
    state = dict(initial_state)
    state["task_id"] = task_id
    state["max_verify_iterations"] = 3

    # 注入 redis 引用供 checkpoint 使用
    state["_redis"] = redis

    logger.info(f"[Worker] Starting job: task_id={task_id}, query={state.get('user_query', '')[:100]}")

    # ── 断点恢复 ──────────────────────────────────────
    checkpoint = await load_checkpoint(task_id, redis)
    if checkpoint:
        logger.info(f"[Worker] Resuming from checkpoint: last_node={checkpoint.get('_last_node', '?')}")
        # 保留一些 checkpoint 中没有的字段
        checkpoint["task_id"] = task_id
        checkpoint["_redis"] = redis
        state = checkpoint

    # ── 并发控制 ──────────────────────────────────────
    acquired = await acquire_slot(redis)
    if not acquired:
        logger.warning(f"[Worker] Concurrency limit, re-enqueuing task {task_id}")
        # 延迟 5 秒后重新入队
        await asyncio.sleep(5)
        from arq.jobs import Job
        job = Job(task_id, ctx.get("arq_redis"))
        # 简单重试：直接重排队
        raise RuntimeError("Concurrency limit, will retry")

    # ── 运行 Graph ────────────────────────────────────
    try:
        # 检查是否已被取消
        try:
            await check_cancelled(task_id, redis)
        except TaskCancelledError:
            await task_manager.set_cancelled(task_id)
            await publish_progress(task_id, "cancelled", redis=redis)
            return {"task_id": task_id, "status": "cancelled"}

        # 使用 checkpointed graph
        from src.orchestrator.graph import build_checkpointed_graph
        graph = build_checkpointed_graph(redis)

        # v2.1: active_analyses 放到 worker 级别管理，避免 gauge 泄漏
        from src.utils.metrics import active_analyses, analysis_duration
        import time as _time
        start = _time.monotonic()
        active_analyses.inc()

        result = await graph.ainvoke(state)

        elapsed = _time.monotonic() - start
        active_analyses.dec()

        # ── 持久化结果 ──────────────────────────────
        session_id = result.get("session_id", "")
        final_response = result.get("final_response", "")
        intent = result.get("intent", "")

        # 同步 SQLite 操作（在 worker 中）
        from src.db.crud import save_conversation, save_report
        import asyncio as _asyncio
        loop = _asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            save_conversation,
            session_id,
            state.get("user_query", ""),
            intent,
            final_response,
            {"elapsed": round(elapsed, 2), "task_id": task_id, "timings": result.get("trace_timings", {})},
        )

        if result.get("report_markdown"):
            await loop.run_in_executor(
                None,
                save_report,
                session_id,
                result.get("report_markdown", ""),
            )

        # 记录 Prometheus
        from src.utils.metrics import analysis_requests
        analysis_requests.labels(intent=intent or "unknown", status="success").inc()
        if intent:
            analysis_duration.labels(intent=intent).observe(elapsed)

        # ── 标记完成 ──────────────────────────────────
        await task_manager.set_result(task_id, result)
        await delete_checkpoint(task_id, redis)
        await publish_progress(task_id, "completed", result=final_response, intent=intent, redis=redis)

        logger.info(f"[Worker] Task {task_id} completed in {elapsed:.1f}s (intent={intent})")
        return {"task_id": task_id, "status": "completed", "elapsed": elapsed}

    except TaskCancelledError:
        await task_manager.set_cancelled(task_id)
        await publish_progress(task_id, "cancelled", redis=redis)
        return {"task_id": task_id, "status": "cancelled"}

    except Exception as e:
        logger.error(f"[Worker] Task {task_id} failed: {e}", exc_info=True)

        from src.utils.metrics import analysis_requests
        analysis_requests.labels(intent="unknown", status="error").inc()

        await task_manager.set_error(task_id, str(e))
        await publish_progress(task_id, "failed", error=str(e), redis=redis)

        # arq 看到异常会根据 max_retries 决定是否重试
        raise

    finally:
        await release_slot(redis)

    return {"task_id": task_id, "status": "unknown"}


# ── Worker 生命周期回调 ───────────────────────────────────

async def on_worker_start(ctx: dict) -> None:
    """arq worker 启动时初始化 Redis 连接。"""
    redis = await init_redis()
    if redis:
        ctx["redis"] = redis
        ctx["arq"] = ctx.get("redis")  # arq 内部连接
    logger.info("arq worker started — DataInsight AI analysis worker ready")


async def on_worker_shutdown(ctx: dict) -> None:
    """arq worker 关闭时清理。"""
    await close_redis()
    logger.info("arq worker shutdown complete")


# ── Worker Settings ────────────────────────────────────────

class WorkerSettings:
    """arq Worker 配置类。由 `arq src.tasks.worker.WorkerSettings` 启动。"""

    # Redis 连接
    redis_settings = RedisSettings.from_dsn(settings.redis_url) if settings.redis_url else RedisSettings()

    # Job 函数注册
    functions = [execute_analysis_job]

    # 并发控制
    max_jobs = settings.max_concurrent_analyses  # 默认 5

    # 超时
    job_timeout = settings.arq_job_timeout  # 默认 600s
    keep_result = settings.task_result_ttl  # 默认 3600s

    # 健康检查
    health_check_interval = 30

    # 允许 job 级别的重试（distinct from 内部 tenacity retry）
    max_retries = settings.arq_retry_attempts  # 默认 1

    # 启动/关闭回调
    on_startup = on_worker_start
    on_shutdown = on_worker_shutdown


# ── 直接运行（python -m src.tasks.worker） ─────────────────

if __name__ == "__main__":
    import sys
    logger.info(f"Starting arq worker: redis={settings.redis_url}, max_jobs={settings.max_concurrent_analyses}")

    worker = create_worker(WorkerSettings)
    try:
        asyncio.run(worker.async_run())
    except KeyboardInterrupt:
        logger.info("Worker stopped by keyboard interrupt")
    except Exception as e:
        logger.exception(f"Worker crashed: {e}")
        sys.exit(1)
