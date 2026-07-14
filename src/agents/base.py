from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
from loguru import logger


class BaseAgent(ABC):
    name: str = "base"

    @abstractmethod
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        pass

    def log_start(self, state: dict[str, Any]) -> None:
        logger.info(f"[{self.name}] Starting execution")
        logger.debug(f"[{self.name}] Input state keys: {list(state.keys())}")

    def log_end(self, result: dict[str, Any]) -> None:
        logger.info(f"[{self.name}] Execution complete")
        logger.debug(f"[{self.name}] Output keys: {list(result.keys())}")
