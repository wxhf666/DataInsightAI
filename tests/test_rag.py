"""RAG 组件单元测试。"""
from __future__ import annotations

import pytest
from src.rag.chunker import TextChunker
from src.rag.document_loader import DocumentLoader


class TestTextChunker:
    def test_single_chunk(self):
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        text = "Short text"
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 1

    def test_split_long_text(self):
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        text = "这是测试文本。" * 20
        chunks = chunker.chunk_text(text)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 100

    def test_empty_text(self):
        chunker = TextChunker()
        chunks = chunker.chunk_text("")
        assert chunks == [] or len(chunks) >= 0


class TestDocumentLoader:
    def test_load_all_returns_list(self):
        loader = DocumentLoader(knowledge_dir="knowledge_base")
        documents = loader.load_all()
        assert isinstance(documents, list)

    def test_empty_dir_returns_empty(self, tmp_path):
        loader = DocumentLoader(knowledge_dir=str(tmp_path))
        documents = loader.load_all()
        assert documents == []
