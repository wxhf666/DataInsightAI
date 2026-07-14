from __future__ import annotations

import uuid
from fastapi import APIRouter, HTTPException, UploadFile, File
from loguru import logger
from src.utils.file_handler import (
    validate_file,
    save_upload,
    load_dataframe,
    get_schema_info,
)
from src.config import get_settings

settings = get_settings()
router = APIRouter(prefix="/upload", tags=["upload"])


@router.post("")
async def upload_file(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    if not validate_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: .csv, .xlsx, .xls, .json, .txt",
        )

    content = await file.read()
    if len(content) > settings.max_upload_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Max size: {settings.max_upload_size_mb}MB",
        )

    saved_name = f"{uuid.uuid4().hex}_{file.filename}"
    filepath = save_upload(content, saved_name)

    try:
        df = load_dataframe(filepath)
        schema = get_schema_info(df)
    except Exception as e:
        logger.error(f"Failed to parse file: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {e}")

    logger.info(f"File uploaded successfully: {saved_name}, rows={schema['row_count']}")

    return {
        "file_id": saved_name,
        "filename": file.filename,
        "filepath": str(filepath.absolute()),
        "schema": schema,
    }
