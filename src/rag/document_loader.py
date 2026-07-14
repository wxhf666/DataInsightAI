from __future__ import annotations

from pathlib import Path
from typing import List
from loguru import logger
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    UnstructuredMarkdownLoader,
    TextLoader,
)
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


class DocumentLoader:
    def __init__(self, knowledge_dir: str = "knowledge_base"):
        self.knowledge_dir = Path(knowledge_dir)

    def load_all(self) -> List[Document]:
        documents: List[Document] = []
        logger.info(f"Loading documents from: {self.knowledge_dir.absolute()}")

        for filepath in self.knowledge_dir.rglob("*"):
            if not filepath.is_file():
                continue
            ext = filepath.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            try:
                docs = self._load_single(filepath)
                documents.extend(docs)
                logger.info(f"Loaded: {filepath.name} ({len(docs)} chunks)")
            except Exception as e:
                logger.error(f"Failed to load {filepath}: {e}")

        logger.info(f"Total documents loaded: {len(documents)}")
        return documents

    def _load_single(self, filepath: Path) -> List[Document]:
        ext = filepath.suffix.lower()
        if ext == ".pdf":
            loader = PyMuPDFLoader(str(filepath))
        elif ext == ".md":
            loader = UnstructuredMarkdownLoader(str(filepath))
        elif ext == ".txt":
            loader = TextLoader(str(filepath), encoding="utf-8")
        else:
            return []

        return loader.load()
