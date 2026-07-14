from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.rag.retriever import retriever

if __name__ == "__main__":
    print("Building knowledge base...")
    retriever.build_knowledge_base(force_rebuild=True)
    count = retriever.vector_store.count()
    print(f"Done. {count} documents indexed.")
