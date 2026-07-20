"""向后兼容模块——实际配置已迁移到 src/config/ 包。"""
from __future__ import annotations

# Re-export from new config package
from src.config import Settings, get_settings  # noqa: F401, E402
