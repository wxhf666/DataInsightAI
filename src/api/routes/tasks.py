"""任务状态/进度/取消 API 端点。"""
from __future__ import annotations

import json
import asyncio
from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.responses import StreamingResponse
from redis.asyncio import Redis
from loguru import logger

from src.tasks.manager import task_manager
from src.tasks.models import TaskInfo
from src.db.redis_client import get_redis, get_redis_or_raise

router = APIRouter(prefix="/task", tags=["tasks"])


@router.get("/{task_id}", response_model=TaskInfo)
async def get_task(task_id: str):
    """获取任务状态。前端轮询此端点获取进度。"""
    task = await task_manager.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return task


@router.get("/{task_id}/stream")
async def stream_task(task_id: str):
    """SSE 实时推送任务进度——真流式。
    订阅 Redis pub/sub channel，每个节点完成后实时推送事件。
    """
    redis = await get_redis_or_raise()

    async def event_generator():
        channel = f"progress:{task_id}"
        pubsub = redis.pubsub()
        await pubsub.subscribe(channel)

        try:
            # 先发送当前状态
            task = await task_manager.get_task(task_id)
            if task:
                yield f"data: {json.dumps({'event': 'status', 'task_id': task_id, 'status': task.status.value, 'current_node': task.current_node, 'progress': task.progress}, ensure_ascii=False)}\n\n"

            # 订阅实时事件
            while True:
                message = await pubsub.get_message(timeout=30.0, ignore_subscribe_messages=True)
                if message:
                    yield f"data: {message['data']}\n\n"

                    # 检查是否为终态事件
                    try:
                        data = json.loads(message["data"])
                        if data.get("event") in ("completed", "failed", "cancelled"):
                            break
                    except (json.JSONDecodeError, KeyError):
                        pass
                else:
                    # 超时心跳
                    yield f"data: {json.dumps({'event': 'heartbeat', 'task_id': task_id})}\n\n"

        except asyncio.CancelledError:
            logger.info(f"SSE stream for task {task_id} cancelled by client")
        except Exception as e:
            logger.error(f"SSE stream error for {task_id}: {e}")
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{task_id}/cancel")
async def cancel_task(task_id: str):
    """取消正在执行的任务。"""
    success = await task_manager.cancel_task(task_id)
    if not success:
        raise HTTPException(status_code=400, detail=f"Cannot cancel task {task_id}: not found or already completed")
    return {"task_id": task_id, "status": "cancelled"}
