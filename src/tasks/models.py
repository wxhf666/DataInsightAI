"""任务队列数据模型。"""
from __future__ import annotations

from enum import Enum
from typing import Optional, Any
from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskInfo(BaseModel):
    task_id: str
    session_id: str = ""
    status: TaskStatus = TaskStatus.QUEUED
    user_query: str = ""
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    current_node: str = ""
    intent: str = ""
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""


class TaskSubmitResponse(BaseModel):
    task_id: str
    status: str = "queued"
    session_id: str = ""


class TaskCancelledError(Exception):
    """任务被取消时抛出的异常。"""
    def __init__(self, task_id: str):
        self.task_id = task_id
        super().__init__(f"Task {task_id} was cancelled")
