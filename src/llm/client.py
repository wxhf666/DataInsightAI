from __future__ import annotations

from typing import AsyncGenerator
import httpx
from openai import AsyncOpenAI
from src.config import get_settings
from loguru import logger

LLM_TIMEOUT = 120.0


class LLMClient:
    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        self._model: str = ""

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            settings = get_settings()
            self._client = AsyncOpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                timeout=httpx.Timeout(LLM_TIMEOUT, connect=10.0),
            )
            self._model = settings.llm_model
        return self._client

    @property
    def model(self) -> str:
        if self._model == "":
            self._model = get_settings().llm_model
        return self._model

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        logger.info(f"Calling LLM: {self.model}, messages count: {len(messages)}")
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content or ""
            logger.info(f"LLM response: {content[:200]}...")
            return content
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise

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
