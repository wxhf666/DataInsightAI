from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.db.models import get_engine, Base

if __name__ == "__main__":
    engine = get_engine()
    Base.metadata.create_all(engine)
    print("Database initialized successfully.")
