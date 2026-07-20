"""共享 fixture：mock LLM、临时数据库、测试数据文件。"""
from __future__ import annotations

import os
import sys
import uuid
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pandas as pd


# ── Path setup ───────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory) -> Path:
    """创建临时测试数据目录，包含示例 CSV。"""
    d = tmp_path_factory.mktemp("test_data")
    csv_path = d / "test_sample.csv"
    df = pd.DataFrame({
        "category": ["A", "B", "A", "C", "B"],
        "sales": [100, 200, 150, 300, 250],
        "date": pd.date_range("2024-01-01", periods=5),
    })
    df.to_csv(csv_path, index=False)
    return d


@pytest.fixture
def sample_csv(test_data_dir) -> Path:
    return test_data_dir / "test_sample.csv"


@pytest.fixture
def sample_schema() -> dict:
    return {
        "columns": ["category", "sales", "date"],
        "dtypes": {"category": "object", "sales": "int64", "date": "datetime64[ns]"},
        "row_count": 5,
        "null_counts": {"category": 0, "sales": 0, "date": 0},
        "sample_data": [
            {"category": "A", "sales": 100, "date": "2024-01-01"},
        ],
    }


@pytest.fixture
def base_state(sample_csv, sample_schema) -> dict:
    """最小可用的 AgentState。"""
    return {
        "user_query": "分析销售额分布",
        "filepath": str(sample_csv.absolute()),
        "schema_info": sample_schema,
        "rag_context": "",
        "intent": "",
        "sub_tasks": [],
        "intent_reasoning": "",
        "analysis_code": "",
        "analysis_output": "",
        "analysis_results": {},
        "analysis_success": False,
        "sql_query": "",
        "sql_columns": [],
        "sql_results": [],
        "sql_success": False,
        "report_markdown": "",
        "report_generated": False,
        "charts": [],
        "error": None,
        "final_response": "",
    }


@pytest.fixture
def mock_llm_response():
    """创建 mock LLM 响应的工厂函数。"""

    def _make(content: str) -> MagicMock:
        mock = MagicMock()
        mock.choices = [MagicMock()]
        mock.choices[0].message = MagicMock()
        mock.choices[0].message.content = content
        return mock

    return _make


@pytest.fixture
def mock_llm_client(monkeypatch):
    """Mock LLMClient.chat，返回预设内容。"""

    async def _mock_chat(self, messages, temperature=0.3, max_tokens=4096):
        return '{"intent": "exploratory_analysis", "sub_tasks": ["descriptive stats"], "reasoning": "test"}'

    from src.llm import client as llm_module
    monkeypatch.setattr(llm_module.LLMClient, "chat", _mock_chat)
    return _mock_chat


@pytest.fixture
def temp_db_path(tmp_path) -> Path:
    return tmp_path / "test_app.db"
