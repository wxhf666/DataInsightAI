"""文档解析器——从 PDF/Word 中提取文本和表格。"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd
from loguru import logger


class DocumentParser:
    """解析 PDF / Word 文档，提取文本内容和嵌入表格。"""

    # ── 公共入口 ──────────────────────────────────────
    @staticmethod
    def parse(filepath: Path) -> dict[str, Any]:
        """解析文档，返回 {text, tables, page_count, metadata}。"""
        ext = filepath.suffix.lower()
        if ext == ".pdf":
            return DocumentParser._parse_pdf(filepath)
        elif ext in (".docx", ".doc"):
            return DocumentParser._parse_docx(filepath)
        else:
            raise ValueError(f"Unsupported document format: {ext}")

    # ── PDF ───────────────────────────────────────────
    @staticmethod
    def _parse_pdf(filepath: Path) -> dict[str, Any]:
        import fitz  # pymupdf

        doc = fitz.open(str(filepath))
        full_text: list[str] = []
        all_tables: list[pd.DataFrame] = []

        for page_num, page in enumerate(doc):
            # 提取文本
            text = page.get_text("text")
            if text.strip():
                full_text.append(text)

            # 提取表格
            tables = page.find_tables()
            for table in tables:
                try:
                    data = table.extract()
                    if data and len(data) > 1:
                        df = pd.DataFrame(data[1:], columns=data[0])
                        all_tables.append(df)
                except Exception as e:
                    logger.debug(f"Table extraction failed on page {page_num}: {e}")

        doc.close()

        # 合并所有表格
        merged_tables = pd.concat(all_tables, ignore_index=True) if all_tables else pd.DataFrame()

        result = {
            "file_type": "pdf",
            "text": "\n".join(full_text),
            "text_length": len("\n".join(full_text)),
            "tables": merged_tables,
            "table_count": len(all_tables),
            "table_rows": len(merged_tables),
            "page_count": len(doc) if hasattr(doc, '__len__') else len(full_text),
        }
        logger.info(
            f"PDF parsed: {result['page_count']} pages, "
            f"{result['text_length']} chars, {result['table_count']} tables"
        )
        return result

    # ── Word ──────────────────────────────────────────
    @staticmethod
    def _parse_docx(filepath: Path) -> dict[str, Any]:
        from docx import Document

        doc = Document(str(filepath))

        # 提取所有段落文本
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n".join(paragraphs)

        # 提取所有表格
        all_tables: list[pd.DataFrame] = []
        for table in doc.tables:
            try:
                data = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    data.append(cells)
                if data:
                    df = pd.DataFrame(data[1:], columns=data[0]) if len(data) > 1 else pd.DataFrame(data)
                    all_tables.append(df)
            except Exception as e:
                logger.debug(f"Word table extraction failed: {e}")

        merged_tables = pd.concat(all_tables, ignore_index=True) if all_tables else pd.DataFrame()

        result = {
            "file_type": "docx",
            "text": full_text,
            "text_length": len(full_text),
            "tables": merged_tables,
            "table_count": len(all_tables),
            "table_rows": len(merged_tables),
            "page_count": len(doc.paragraphs),
        }
        logger.info(
            f"DOCX parsed: {len(paragraphs)} paragraphs, "
            f"{result['text_length']} chars, {result['table_count']} tables"
        )
        return result

    # ── 判断文档类型 ──────────────────────────────────
    @staticmethod
    def is_document_file(filename: str) -> bool:
        ext = Path(filename).suffix.lower()
        return ext in (".pdf", ".docx", ".doc")

    @staticmethod
    def is_tabular_file(filename: str) -> bool:
        ext = Path(filename).suffix.lower()
        return ext in (".csv", ".xlsx", ".xls", ".json", ".txt")


document_parser = DocumentParser()
