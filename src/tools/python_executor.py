from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import os
from pathlib import Path
from typing import Any
from loguru import logger
from src.config import get_settings

settings = get_settings()

WRAPPER_TEMPLATE = """
import pandas as pd
import numpy as np
import json
from pathlib import Path

df = pd.read_csv(r"{filepath}")
results = {{}}

{user_code}

print("__RESULTS_START__")
print(json.dumps(results, default=str, ensure_ascii=False))
print("__RESULTS_END__")
"""


class PythonExecutor:
    async def execute(self, code: str, filepath: str | Path) -> dict[str, Any]:
        safe_code = self._sanitize(code)
        wrapper = WRAPPER_TEMPLATE.format(
            filepath=str(Path(filepath).absolute()),
            user_code=safe_code,
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(wrapper)
            tmp_path = f.name

        try:
            result = await self._run_subprocess(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        return result

    async def _run_subprocess(self, script_path: str) -> dict[str, Any]:
        import signal

        proc = None
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"

            proc = await asyncio.create_subprocess_exec(
                "python", script_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,  # 创建新进程组，便于超时时 kill 整棵进程树
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=settings.sandbox_timeout,
            )

            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            if proc.returncode != 0:
                return {"success": False, "stdout": stdout_str, "stderr": stderr_str}

            user_results = self._extract_results(stdout_str)
            return {
                "success": True,
                "stdout": stdout_str,
                "stderr": stderr_str,
                "results": user_results,
            }
        except asyncio.TimeoutError:
            # 超时：kill 整个进程组，确保不留孤儿进程
            if proc is not None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
            logger.error(f"Script execution timed out ({settings.sandbox_timeout}s)")
            return {"success": False, "stdout": "", "stderr": "Execution timed out"}
        except Exception as e:
            import traceback
            logger.error(f"Execution error: {e}\n{traceback.format_exc()}")
            if proc is not None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
            return {"success": False, "stdout": "", "stderr": str(e)}

    @staticmethod
    def _extract_results(stdout: str) -> dict:
        try:
            start = stdout.rfind("__RESULTS_START__")
            end = stdout.rfind("__RESULTS_END__")
            if start != -1 and end != -1:
                json_str = stdout[start + len("__RESULTS_START__"):end].strip()
                return json.loads(json_str)
        except (json.JSONDecodeError, Exception):
            pass
        return {}

    @staticmethod
    def _sanitize(code: str) -> str:
        dangerous = ["os.system", "subprocess", "eval(", "exec(", "__import__",
                      "open(", "shutil.rmtree", "os.remove", "os.unlink", "socket"]
        for keyword in dangerous:
            if keyword in code:
                logger.warning(f"Potentially dangerous code detected: {keyword}")
        return code


python_executor = PythonExecutor()
