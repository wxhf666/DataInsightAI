"""文件上传接口——支持表格数据 + PDF/Word 文档。"""
from __future__ import annotations

import uuid
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File
from loguru import logger
from src.utils.file_handler import (
    validate_file,
    save_upload,
    load_dataframe,
    get_schema_info,
    DOCUMENT_EXTENSIONS,
)
from src.utils.document_parser import document_parser
from src.config import get_settings

settings = get_settings()
router = APIRouter(prefix="/upload", tags=["upload"])


def _is_document(filename: str) -> bool:
    return Path(filename).suffix.lower() in DOCUMENT_EXTENSIONS


@router.post("")
async def upload_file(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    if not validate_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail="不支持的文件类型。允许: .csv, .xlsx, .xls, .json, .txt, .pdf, .docx, .doc",
        )

    content = await file.read()
    if len(content) > settings.max_upload_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"文件过大。最大: {settings.max_upload_size_mb}MB",
        )

    # 按 session 隔离存储
    session_id = uuid.uuid4().hex[:12]
    saved_name = f"{uuid.uuid4().hex}_{file.filename}"
    filepath = save_upload(content, saved_name, session_id=session_id)

    # ── 文档类型：解析文本 + 表格 ────────────────────
    if _is_document(file.filename):
        try:
            doc = document_parser.parse(filepath)
        except Exception as e:
            logger.error(f"Failed to parse document: {e}")
            raise HTTPException(status_code=400, detail=f"文档解析失败: {e}")

        logger.info(
            f"Document uploaded: {saved_name}, type={doc['file_type']}, "
            f"text={doc['text_length']}chars, tables={doc['table_count']}"
        )

        # 构建 schema：如果文档包含表格，也提供表格 schema
        table_schema = None
        if doc["table_count"] > 0 and not doc["tables"].empty:
            table_schema = get_schema_info(doc["tables"])

        return {
            "file_id": saved_name,
            "filename": file.filename,
            "filepath": str(filepath.absolute()),
            "file_type": doc["file_type"],
            "is_document": True,
            "doc_info": {
                "text_length": doc["text_length"],
                "text_preview": doc["text"][:1000],
                "page_count": doc.get("page_count", 0),
                "table_count": doc["table_count"],
                "table_rows": doc["table_rows"],
            },
            "schema": table_schema or {
                "columns": [],
                "dtypes": {},
                "row_count": 0,
                "null_counts": {},
                "sample_data": [],
            },
        }

    # ── 表格类型：原有逻辑 ───────────────────────────
    try:
        df = load_dataframe(filepath)
        schema = get_schema_info(df)
    except Exception as e:
        logger.error(f"Failed to parse file: {e}")
        raise HTTPException(status_code=400, detail=f"文件解析失败: {e}")

    logger.info(f"File uploaded: {saved_name}, rows={schema['row_count']}")

    return {
        "file_id": saved_name,
        "filename": file.filename,
        "filepath": str(filepath.absolute()),
        "file_type": "tabular",
        "is_document": False,
        "schema": schema,
    }


@router.post("/jd")
async def upload_jd(file: UploadFile = File(...)):
    """上传 JD（职位描述）文件——解析为纯文本，供简历匹配分析使用。"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    content = await file.read()
    if len(content) > settings.max_upload_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"文件过大。最大: {settings.max_upload_size_mb}MB",
        )

    filename = file.filename.lower()
    ext = Path(filename).suffix

    # 解析不同格式
    if ext == ".pdf":
        try:
            import io
            import fitz
            doc = fitz.open(stream=content, filetype="pdf")
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"PDF 解析失败: {e}")
    elif ext in (".docx", ".doc"):
        try:
            import io
            from docx import Document as DocxDoc
            doc = DocxDoc(io.BytesIO(content))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Word 解析失败: {e}")
    elif ext in (".txt", ".md"):
        text = content.decode("utf-8", errors="replace")
    else:
        raise HTTPException(status_code=400, detail="JD 文件仅支持 PDF/Word/TXT/MD 格式")

    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="JD 文件内容为空")

    logger.info(f"JD uploaded: {filename}, length={len(text)} chars")

    return {
        "filename": file.filename,
        "jd_text": text,
        "jd_length": len(text),
        "jd_preview": text[:500],
    }
