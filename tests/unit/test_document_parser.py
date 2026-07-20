"""文档解析器单元测试。"""
from __future__ import annotations

import pytest
from pathlib import Path
from src.utils.document_parser import DocumentParser


class TestDocumentParser:
    def test_is_document_file(self):
        assert DocumentParser.is_document_file("report.pdf") is True
        assert DocumentParser.is_document_file("report.docx") is True
        assert DocumentParser.is_document_file("report.doc") is True
        assert DocumentParser.is_document_file("data.csv") is False
        assert DocumentParser.is_document_file("data.xlsx") is False

    def test_is_tabular_file(self):
        assert DocumentParser.is_tabular_file("data.csv") is True
        assert DocumentParser.is_tabular_file("data.xlsx") is True
        assert DocumentParser.is_tabular_file("report.pdf") is False

    def test_parse_unsupported_format(self):
        with pytest.raises(ValueError, match="Unsupported document format"):
            DocumentParser.parse(Path("test.xyz"))

    def test_parse_simple_txt_as_pdf_fails(self, tmp_path):
        """txt 文件伪装成 pdf 扩展名——应触发解析错误。"""
        fake_pdf = tmp_path / "fake.pdf"
        fake_pdf.write_text("This is not a real PDF file")
        # pymupdf 会报错
        with pytest.raises(Exception):
            DocumentParser.parse(fake_pdf)
