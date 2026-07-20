"""Tool 注册表——定义可用工具及其参数 schema，供 LLM Function Calling 使用。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Any

from src.tools.python_executor import python_executor
from src.tools.sql_executor import sql_executor
from src.tools.chart_generator import chart_generator


@dataclass
class Tool:
    name: str
    description: str
    func: Callable
    parameters: dict  # JSON Schema
    category: str = "analysis"


# ── 工具定义 ────────────────────────────────────────────────

TOOLS: dict[str, Tool] = {
    "python_analysis": Tool(
        name="python_analysis",
        description="对上传的数据文件执行 Python (pandas/numpy/scipy/sklearn) 统计分析。生成可执行的 Python 代码并在沙箱中运行。适用于复杂的数据转换、统计检验、机器学习建模。",
        func=python_executor.execute,
        category="analysis",
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "可执行的 Python 代码。DataFrame 变量名为 df（已预加载），分析结果打印输出，中间结果存入 results 字典。",
                },
                "description": {
                    "type": "string",
                    "description": "此次分析的简要说明",
                },
            },
            "required": ["code"],
        },
    ),
    "sql_query": Tool(
        name="sql_query",
        description="对上传的数据表执行 SQLite 查询。表名为 data_table。适用于聚合统计、筛选、排序、分组计算。",
        func=sql_executor.execute,
        category="query",
        parameters={
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "要执行的 SQL 查询语句。表名为 data_table。",
                },
                "description": {
                    "type": "string",
                    "description": "查询目的说明",
                },
            },
            "required": ["sql"],
        },
    ),
    "chart_generate": Tool(
        name="chart_generate",
        description="根据分析结果生成图表。支持柱状图、折线图、饼图、散点图、热力图。返回可嵌入 HTML 的图表代码。",
        func=chart_generator.auto_chart,
        category="visualization",
        parameters={
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "pie", "scatter", "heatmap"],
                    "description": "图表类型",
                },
                "data": {
                    "type": "object",
                    "description": "图表数据",
                },
                "title": {
                    "type": "string",
                    "description": "图表标题",
                },
            },
            "required": ["chart_type", "data"],
        },
    ),
}


def get_tools_for_llm(categories: list[str] | None = None) -> list[dict]:
    """生成 OpenAI Function Calling 格式的 tools 列表。"""
    tools = []
    for name, tool in TOOLS.items():
        if categories is None or tool.category in categories:
            tools.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            })
    return tools


def get_tool_func(name: str) -> Callable | None:
    """根据名称获取工具函数。"""
    tool = TOOLS.get(name)
    return tool.func if tool else None


__all__ = ["TOOLS", "Tool", "get_tools_for_llm", "get_tool_func"]
