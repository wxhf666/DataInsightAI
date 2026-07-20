"""数据库初始化脚本——使用 Alembic 迁移替代直接建表。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from loguru import logger


def main():
    project_root = Path(__file__).parent.parent
    logger.info("Running Alembic migrations...")
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.error(f"Migration failed:\n{result.stderr}")
        sys.exit(1)
    logger.info(f"Migration complete:\n{result.stdout}")


if __name__ == "__main__":
    main()
