from __future__ import annotations

import json
from typing import Any
from pyecharts.charts import Bar, Line, Pie, Scatter, HeatMap
from pyecharts import options as opts
from loguru import logger


class ChartGenerator:
    @staticmethod
    def generate_bar(
        data: dict,
        title: str = "",
        x_name: str = "x",
        y_name: str = "y",
    ) -> str:
        x_data = list(data.keys())
        y_data = list(data.values())

        bar = (
            Bar()
            .add_xaxis(x_data)
            .add_yaxis(y_name, y_data)
            .set_global_opts(
                title_opts=opts.TitleOpts(title=title),
                xaxis_opts=opts.AxisOpts(name=x_name),
                yaxis_opts=opts.AxisOpts(name=y_name),
            )
        )
        return bar.render_embed()

    @staticmethod
    def generate_line(
        x_data: list,
        y_series: dict[str, list],
        title: str = "",
    ) -> str:
        line = Line().add_xaxis(x_data)
        for name, values in y_series.items():
            line.add_yaxis(name, values)
        line.set_global_opts(title_opts=opts.TitleOpts(title=title))
        return line.render_embed()

    @staticmethod
    def generate_pie(
        data: list[tuple],
        title: str = "",
    ) -> str:
        pie = (
            Pie()
            .add("", data)
            .set_global_opts(title_opts=opts.TitleOpts(title=title))
            .set_series_opts(label_opts=opts.LabelOpts(formatter="{b}: {c}"))
        )
        return pie.render_embed()

    @staticmethod
    def auto_chart(analysis_results: dict[str, Any]) -> list[dict[str, str]]:
        charts = []
        for key, value in analysis_results.items():
            try:
                if isinstance(value, dict) and len(value) > 1:
                    chart_html = ChartGenerator.generate_bar(value, title=key)
                    charts.append({"name": key, "type": "bar", "html": chart_html})
            except Exception as e:
                logger.warning(f"Failed to auto-generate chart for {key}: {e}")
        return charts


chart_generator = ChartGenerator()
