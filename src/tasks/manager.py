"""TaskManager——任务生命周期的 Redis CRUD 操作。"""
from __future__ import annotations

import time
import uuid
from typing import Optional, Any
from redis.asyncio import Redis
from loguru import logger

from src.tasks.models import TaskStatus, TaskInfo
from src.db.redis_client import get_redis

# Redis key 前缀
KEY_PREFIX = "task"
CANCEL_PREFIX = "cancel"
CHECKPOINT_PREFIX = "checkpoint"
PROGRESS_PREFIX = "progress"

# 节点进度映射（每个节点的权重）
NODE_PROGRESS = {
    "intent": 0.05,
    "retrieve": 0.10,
    "plan": 0.20,
    "executor": 0.50,
    "verify": 0.10,
    "analysis": 0.60,
    "sql": 0.60,
    "document": 0.60,
    "resume": 0.60,
    "report": 0.10,
    "finalize": 0.05,
}


class TaskManager:
    """管理任务在 Redis 中的完整生命周期。"""

    def __init__(self) -> None:
        self._redis: Optional[Redis] = None

    @property
    def redis(self) -> Redis:
        if self._redis is None:
            self._redis = get_redis()
            if self._redis is None:
                raise RuntimeError("Redis is not available")
        return self._redis

    # ── 创建任务 ──────────────────────────────────────────

    async def create_task(
        self,
        session_id: str,
        user_query: str,
        initial_state: dict[str, Any],
    ) -> str:
        """创建任务记录到 Redis，返回 task_id。"""
        task_id = uuid.uuid4().hex[:12]
        now = time.time()

        data = {
            "task_id": task_id,
            "session_id": session_id,
            "status": TaskStatus.QUEUED.value,
            "user_query": user_query[:500],
            "progress": 0.0,
            "current_node": "",
            "intent": "",
            "error": "",
            "created_at": str(now),
            "updated_at": str(now),
        }

        key = f"{KEY_PREFIX}:{task_id}"
        await self.redis.hset(key, mapping=data)
        await self.redis.expire(key, 86400)  # 24h TTL

        logger.info(f"Task created: {task_id} (session={session_id}, query={user_query[:80]})")
        return task_id

    # ── 状态更新 ──────────────────────────────────────────

    async def set_running(self, task_id: str) -> None:
        """标记任务为执行中。"""
        await self._update(task_id, {
            "status": TaskStatus.RUNNING.value,
            "updated_at": str(time.time()),
        })
        logger.info(f"Task {task_id} → running")

    async def update_progress(self, task_id: str, node_name: str, progress: float) -> None:
        """更新任务进度和当前节点。"""
        await self._update(task_id, {
            "current_node": node_name,
            "progress": str(round(progress, 3)),
            "updated_at": str(time.time()),
        })

    async def update_intent(self, task_id: str, intent: str) -> None:
        """更新意图分类结果。"""
        await self._update(task_id, {"intent": intent})

    async def set_result(self, task_id: str, result: dict[str, Any]) -> None:
        """标记任务完成并存储结果摘要。"""
        final_response = result.get("final_response", "")[:2000]
        intent = result.get("intent", "")

        await self._update(task_id, {
            "status": TaskStatus.COMPLETED.value,
            "progress": "1.0",
            "current_node": "finalize",
            "intent": intent,
            "result": final_response,
            "updated_at": str(time.time()),
        })
        logger.info(f"Task {task_id} → completed")

    async def set_error(self, task_id: str, error_msg: str) -> None:
        """标记任务失败。"""
        await self._update(task_id, {
            "status": TaskStatus.FAILED.value,
            "error": error_msg[:1000],
            "updated_at": str(time.time()),
        })
        logger.error(f"Task {task_id} → failed: {error_msg[:200]}")

    async def set_cancelled(self, task_id: str) -> None:
        """标记任务已取消。"""
        await self._update(task_id, {
            "status": TaskStatus.CANCELLED.value,
            "updated_at": str(time.time()),
        })
        logger.info(f"Task {task_id} → cancelled")

    # ── 查询 ──────────────────────────────────────────────

    async def get_task(self, task_id: str) -> Optional[TaskInfo]:
        """从 Redis 获取任务完整状态。"""
        key = f"{KEY_PREFIX}:{task_id}"
        data = await self.redis.hgetall(key)
        if not data:
            return None

        return TaskInfo(
            task_id=data.get("task_id", task_id),
            session_id=data.get("session_id", ""),
            status=TaskStatus(data.get("status", "queued")),
            user_query=data.get("user_query", ""),
            progress=float(data.get("progress", 0)),
            current_node=data.get("current_node", ""),
            intent=data.get("intent", ""),
            result={"final_response": data.get("result", "")} if data.get("result") else None,
            error=data.get("error") or None,
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    # ── 取消 ──────────────────────────────────────────────

    async def cancel_task(self, task_id: str) -> bool:
        """设置取消标志。worker 在下个 checkpoint 检查并终止。"""
        key = f"{KEY_PREFIX}:{task_id}"
        exists = await self.redis.exists(key)
        if not exists:
            return False

        cancel_key = f"{CANCEL_PREFIX}:{task_id}"
        await self.redis.set(cancel_key, "1", ex=86400)

        await self._update(task_id, {
            "status": TaskStatus.CANCELLED.value,
            "updated_at": str(time.time()),
        })
        logger.info(f"Task {task_id} cancellation requested")
        return True

    async def is_cancelled(self, task_id: str) -> bool:
        """检查任务是否已被取消。"""
        cancel_key = f"{CANCEL_PREFIX}:{task_id}"
        return bool(await self.redis.exists(cancel_key))

    # ── 清理 ──────────────────────────────────────────────

    async def cleanup(self, task_id: str) -> None:
        """清理任务相关的所有 Redis key。"""
        keys_to_delete = [
            f"{KEY_PREFIX}:{task_id}",
            f"{CANCEL_PREFIX}:{task_id}",
            f"{CHECKPOINT_PREFIX}:{task_id}:*",
        ]
        for pattern in keys_to_delete:
            if "*" in pattern:
                async for key in self.redis.scan_iter(match=pattern):
                    await self.redis.delete(key)
            else:
                await self.redis.delete(pattern)

    # ── 内部方法 ──────────────────────────────────────────

    async def _update(self, task_id: str, fields: dict[str, str]) -> None:
        """原子更新任务字段。"""
        key = f"{KEY_PREFIX}:{task_id}"
        if fields:
            await self.redis.hset(key, mapping=fields)


# 单例
task_manager = TaskManager()
