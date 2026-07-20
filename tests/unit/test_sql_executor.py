"""SQL 执行器单元测试。"""
from __future__ import annotations

import pytest
from src.tools.sql_executor import SQLExecutor


class TestSQLExecutor:
    @pytest.mark.asyncio
    async def test_basic_query(self, sample_csv):
        executor = SQLExecutor()
        result = await executor.execute(
            "SELECT COUNT(*) as cnt FROM data_table",
            str(sample_csv),
        )
        assert result["success"] is True
        assert result["columns"] == ["cnt"]
        assert result["rows"][0][0] == 5

    @pytest.mark.asyncio
    async def test_group_by(self, sample_csv):
        executor = SQLExecutor()
        result = await executor.execute(
            "SELECT category, SUM(sales) as total FROM data_table GROUP BY category",
            str(sample_csv),
        )
        assert result["success"] is True
        assert len(result["rows"]) > 0

    @pytest.mark.asyncio
    async def test_invalid_sql(self, sample_csv):
        executor = SQLExecutor()
        result = await executor.execute(
            "SELECT * FROM nonexistent_table",
            str(sample_csv),
        )
        assert result["success"] is False

    @pytest.mark.asyncio
    async def test_file_not_found(self):
        executor = SQLExecutor()
        result = await executor.execute("SELECT 1", "/nonexistent/path.csv")
        assert result["success"] is False
        assert "File not found" in result["error"]
