from __future__ import annotations

import os
from typing import List
from loguru import logger
from src.config import get_settings


class Embedder:
    def __init__(self) -> None:
        self._model = None

    @property
    def model(self):
        if self._model is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            from sentence_transformers import SentenceTransformer
            settings = get_settings()
            logger.info(f"Loading embedding model from local cache: {settings.embedding_model}")
            self._model = SentenceTransformer(
                settings.embedding_model,
                device=settings.embedding_device,
                local_files_only=True,
            )
            self._dimension = self._model.get_embedding_dimension()
            logger.info(f"Embedding dimension: {self._dimension}")
        return self._model

    @property
    def dimension(self) -> int:
        _ = self.model
        return self._dimension

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode([text], normalize_embeddings=True)
        return embedding[0].tolist()
