from __future__ import annotations

from typing import List
from loguru import logger
from src.rag.document_loader import DocumentLoader
from src.rag.chunker import TextChunker
from src.rag.embedder import Embedder
from src.rag.vector_store import VectorStore


class Retriever:
    def __init__(self) -> None:
        self.loader = DocumentLoader()
        self.chunker = TextChunker()
        self.embedder = Embedder()
        self.vector_store = VectorStore()
        self._built = False

    def build_knowledge_base(self, force_rebuild: bool = False) -> None:
        if force_rebuild:
            self.vector_store.clear()

        if self.vector_store.count() > 0 and not force_rebuild:
            logger.info(f"Knowledge base already has {self.vector_store.count()} documents, skipping build")
            self._built = True
            return

        documents = self.loader.load_all()
        if not documents:
            logger.warning("No documents found in knowledge_base/")
            return

        chunks = self.chunker.chunk_documents(documents)
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [f"doc_{i}" for i in range(len(texts))]

        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedder.embed_documents(texts)

        self.vector_store.add_documents(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        self._built = True
        logger.info(f"Knowledge base built: {len(texts)} documents indexed")

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        if not self._built:
            logger.warning("Knowledge base not built, returning empty context")
            return []

        query_embedding = self.embedder.embed_query(query)
        results = self.vector_store.search(query_embedding, top_k=top_k)

        documents = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]

        logger.info(f"Retrieved {len(documents)} docs for query: {query[:100]}")
        for doc, dist in zip(documents, distances):
            logger.debug(f"  distance={dist:.4f}, preview={doc[:80]}...")

        return documents


retriever = Retriever()
