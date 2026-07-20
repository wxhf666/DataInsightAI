from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any
from loguru import logger


class BaseAgent(ABC):
    name: str = "base"

    @abstractmethod
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        pass

    async def execute_with_trace(self, state: dict[str, Any]) -> dict[str, Any]:
        """带耗时追踪的 execute 包装。Graph 节点应调用此方法而非 execute 直接。"""
        start = time.monotonic()
        request_id = state.get("request_id", "-")
        session_id = state.get("session_id", "-")
        trace_logger = logger.bind(request_id=request_id, session_id=session_id, agent=self.name, elapsed=0)

        trace_logger.info(f"[{self.name}] Starting")
        try:
            result = await self.execute(state)
            elapsed = time.monotonic() - start
            trace_logger.bind(elapsed=round(elapsed, 3)).info(
                f"[{self.name}] Completed in {elapsed:.2f}s"
            )

            # 记录节点耗时到 trace_timings
            timings = state.get("trace_timings", {})
            timings[self.name] = round(elapsed, 3)
            result["trace_timings"] = timings

            return result
        except Exception as e:
            elapsed = time.monotonic() - start
            trace_logger.bind(elapsed=round(elapsed, 3)).error(
                f"[{self.name}] Failed after {elapsed:.2f}s: {e}"
            )
            raise

    def log_start(self, state: dict[str, Any]) -> None:
        logger.info(f"[{self.name}] Starting execution")
        logger.debug(f"[{self.name}] Input state keys: {list(state.keys())}")

    def log_end(self, result: dict[str, Any]) -> None:
        logger.info(f"[{self.name}] Execution complete")
        logger.debug(f"[{self.name}] Output keys: {list(result.keys())}")
