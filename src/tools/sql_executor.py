from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
import pandas as pd
from loguru import logger


class SQLExecutor:
    def __init__(self) -> None:
        self._temp_db = Path("temp_data.db")

    async def execute(self, sql: str, filepath: str | Path) -> dict[str, Any]:
        try:
            filepath = Path(filepath)
            if not filepath.exists():
                return {"success": False, "error": f"File not found: {filepath}"}

            df = self._load_to_df(filepath)

            conn = sqlite3.connect(str(self._temp_db))
            try:
                df.to_sql("data_table", conn, if_exists="replace", index=False)
                cursor = conn.execute(sql)
                columns = [desc[0] for desc in cursor.description] if cursor.description else []
                rows = [list(row) for row in cursor.fetchall()]
            finally:
                conn.close()

            logger.info(f"SQL executed: {len(rows)} rows returned")
            return {"success": True, "columns": columns, "rows": rows}
        except Exception as e:
            logger.error(f"SQL execution error: {e}")
            return {"success": False, "error": str(e), "columns": [], "rows": []}

    @staticmethod
    def _load_to_df(filepath: Path) -> pd.DataFrame:
        ext = filepath.suffix.lower()
        if ext == ".csv":
            return pd.read_csv(filepath)
        elif ext in (".xlsx", ".xls"):
            return pd.read_excel(filepath)
        elif ext == ".json":
            return pd.read_json(filepath)
        raise ValueError(f"Unsupported format for SQL: {ext}")


sql_executor = SQLExecutor()
