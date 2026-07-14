from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.rag.chunker import TextChunker
from src.rag.document_loader import DocumentLoader


def test_chunker():
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    text = "这是测试文本。" * 20
    chunks = chunker.chunk_text(text)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 100


def test_document_loader_basic():
    loader = DocumentLoader(knowledge_dir="knowledge_base")
    documents = loader.load_all()
    assert isinstance(documents, list)
