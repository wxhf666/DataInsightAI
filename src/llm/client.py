"""LLM 客户端——支持重试、超时、Token 统计、Function Calling。"""
from __future__ import annotations

from typing import AsyncGenerator
import httpx
from openai import AsyncOpenAI, APIError, APITimeoutError, APIConnectionError, RateLimitError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)
from loguru import logger
from src.config import get_settings
from src.utils.metrics import llm_tokens, llm_call_duration
import time

RETRYABLE_ERRORS = (APITimeoutError, APIConnectionError, RateLimitError)


class LLMClient:
    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        self._model: str = ""
        self._max_retries: int = 3

    # ── Lazy init ──────────────────────────────────────
    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            settings = get_settings()
            self._client = AsyncOpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                timeout=httpx.Timeout(settings.llm_timeout, connect=settings.llm_connect_timeout),
            )
            self._model = settings.llm_model
            self._max_retries = settings.llm_max_retries
        return self._client

    @property
    def model(self) -> str:
        if self._model == "":
            self._model = get_settings().llm_model
        return self._model

    # ── Chat (with retry) ──────────────────────────────
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(RETRYABLE_ERRORS),
        before_sleep=before_sleep_log(logger, "WARNING"),
    )
    async def _call_with_retry(self, messages: list[dict], temperature: float, max_tokens: int) -> dict:
        """底层 LLM 调用——tenacity 自动重试可恢复错误。"""
        return await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        """标准聊天接口——自动重试 + 指标采集。"""
        logger.info(f"Calling LLM: {self.model}, messages count: {len(messages)}")
        start = time.monotonic()

        try:
            response = await self._call_with_retry(messages, temperature, max_tokens)
        except Exception as e:
            logger.error(f"LLM call failed after {self._max_retries} retries: {e}")
            raise

        elapsed = time.monotonic() - start
        content = response.choices[0].message.content or ""

        # 指标采集
        usage = response.usage
        if usage:
            llm_tokens.labels(agent="llm", type="input").inc(usage.prompt_tokens or 0)
            llm_tokens.labels(agent="llm", type="output").inc(usage.completion_tokens or 0)
        llm_call_duration.labels(agent="llm").observe(elapsed)

        logger.info(f"LLM response ({elapsed:.2f}s): {content[:200]}...")
        return content

    # ── Chat with Tool (Function Calling) ──────────────
    async def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> dict:
        """支持 Function Calling 的聊天接口。返回 tool_calls 或文本。"""
        logger.info(f"Calling LLM (tools): model={self.model}, tools={[t['function']['name'] for t in tools]}")
        start = time.monotonic()

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice="auto",
            )
        except Exception as e:
            logger.error(f"Tool call failed: {e}")
            raise

        elapsed = time.monotonic() - start
        msg = response.choices[0].message

        # 指标
        usage = response.usage
        if usage:
            llm_tokens.labels(agent="planner", type="input").inc(usage.prompt_tokens or 0)
            llm_tokens.labels(agent="planner", type="output").inc(usage.completion_tokens or 0)
        llm_call_duration.labels(agent="planner").observe(elapsed)

        if msg.tool_calls:
            logger.info(f"LLM tool_calls ({elapsed:.2f}s): {[tc.function.name for tc in msg.tool_calls]}")
            return {
                "type": "tool_calls",
                "tool_calls": [
                    {"name": tc.function.name, "arguments": tc.function.arguments}
                    for tc in msg.tool_calls
                ],
            }
        else:
            content = msg.content or ""
            logger.info(f"LLM text response ({elapsed:.2f}s): {content[:200]}...")
            return {"type": "text", "content": content}

    # ── Streaming ──────────────────────────────────────
    async def chat_stream(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> AsyncGenerator[str, None]:
        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
        except Exception as e:
            logger.error(f"Stream call failed: {e}")
            raise


llm_client = LLMClient()
