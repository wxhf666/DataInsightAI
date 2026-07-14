from __future__ import annotations

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger


class TextChunker:
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: list[str] | None = None,
    ) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or ["\n\n", "\n", "。", ".", " ", ""],
            length_function=len,
        )

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        chunks = self.splitter.split_documents(documents)
        logger.info(f"Split {len(documents)} docs into {len(chunks)} chunks "
                     f"(size={self.splitter._chunk_size}, overlap={self.splitter._chunk_overlap})")
        return chunks

    def chunk_text(self, text: str) -> List[str]:
        return self.splitter.split_text(text)
