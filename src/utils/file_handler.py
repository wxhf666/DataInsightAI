from __future__ import annotations

import os
import shutil
from pathlib import Path
import pandas as pd
from loguru import logger

UPLOAD_DIR = Path("uploads")
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".txt"}


def init_upload_dir() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Upload directory ready: {UPLOAD_DIR.absolute()}")


def validate_file(filename: str) -> bool:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        logger.warning(f"Rejected file type: {ext}")
        return False
    return True


def save_upload(file_content: bytes, filename: str) -> Path:
    init_upload_dir()
    filepath = UPLOAD_DIR / filename
    filepath.write_bytes(file_content)
    logger.info(f"Saved upload: {filepath}")
    return filepath


def load_dataframe(filepath: Path) -> pd.DataFrame:
    ext = filepath.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(filepath)
    elif ext in (".xlsx", ".xls"):
        return pd.read_excel(filepath)
    elif ext == ".json":
        return pd.read_json(filepath)
    elif ext == ".txt":
        return pd.read_csv(filepath, sep="\t")
    raise ValueError(f"Unsupported file format: {ext}")


def get_schema_info(df: pd.DataFrame) -> dict:
    return {
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "row_count": len(df),
        "null_counts": df.isnull().sum().to_dict(),
        "sample_data": df.head(5).to_dict(orient="records"),
    }


def cleanup_upload(filepath: Path) -> None:
    if filepath.exists():
        filepath.unlink()
        logger.info(f"Cleaned up upload: {filepath}")
