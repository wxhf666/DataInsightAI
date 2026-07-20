"""Agent 层单元测试。"""
from __future__ import annotations

import pytest
from src.agents.intent_agent import IntentAgent
from src.agents.data_analysis_agent import DataAnalysisAgent
from src.agents.sql_agent import SQLAgent
from src.agents.reporter_agent import ReporterAgent


class TestIntentAgent:
    def test_creation(self):
        agent = IntentAgent()
        assert agent.name == "intent_agent"

    def test_json_parse_failure_graceful(self, monkeypatch):
        """当 LLM 返回非 JSON 时，应回到默认意图而非崩溃。"""
        async def mock_chat_bad(self, messages, temperature=0.3, max_tokens=4096):
            return "not a json response"

        monkeypatch.setattr(
            "src.llm.client.LLMClient.chat", mock_chat_bad
        )
        agent = IntentAgent()
        # execute 需要一个合理的 state
        import asyncio
        result = asyncio.run(agent.execute({
            "user_query": "hello",
            "schema_info": {},
        }))
        assert result["intent"] == "exploratory_analysis"
        assert len(result["sub_tasks"]) == 1


class TestDataAnalysisAgent:
    def test_creation(self):
        agent = DataAnalysisAgent()
        assert agent.name == "data_analysis_agent"

    def test_extract_code_valid(self):
        text = "```python\nimport pandas as pd\nprint(df.head())\n```"
        code = DataAnalysisAgent._extract_code(text)
        assert "import pandas as pd" in code

    def test_extract_code_no_code_block(self):
        assert DataAnalysisAgent._extract_code("no code here") == ""

    def test_extract_code_multiline(self):
        text = "here is code:\n```python\na = 1\nb = 2\nprint(a + b)\n```\ndone"
        code = DataAnalysisAgent._extract_code(text)
        assert "a = 1" in code
        assert "b = 2" in code


class TestSQLAgent:
    def test_creation(self):
        agent = SQLAgent()
        assert agent.name == "sql_agent"

    def test_extract_sql_valid(self):
        text = "```sql\nSELECT * FROM data_table LIMIT 10\n```"
        sql = SQLAgent._extract_sql(text)
        assert "SELECT *" in sql

    def test_extract_sql_no_block(self):
        assert SQLAgent._extract_sql("no sql here") == ""

    def test_build_table_schema(self):
        schema = {"dtypes": {"id": "int64", "name": "object", "price": "float64"}}
        result = SQLAgent._build_table_schema(schema)
        assert "INTEGER" in result
        assert "TEXT" in result
        assert "REAL" in result


class TestReporterAgent:
    def test_creation(self):
        agent = ReporterAgent()
        assert agent.name == "reporter_agent"
