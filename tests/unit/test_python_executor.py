"""Python 沙箱执行器单元测试。"""
from __future__ import annotations

import pytest
from src.tools.python_executor import PythonExecutor


class TestPythonExecutorSanitize:
    def test_dangerous_os_system(self, caplog):
        executor = PythonExecutor()
        code = "os.system('rm -rf /')"
        sanitized = executor._sanitize(code)
        assert sanitized == code  # sanitize 只告警，不修改代码
        # loguru 记录到 caplog 需要额外设置，此处仅验证不崩溃

    def test_dangerous_eval(self):
        executor = PythonExecutor()
        code = "eval('__import__(\"os\").system(\"ls\")')"
        sanitized = executor._sanitize(code)
        assert sanitized == code  # 不修改，但会告警

    def test_safe_code_passes(self):
        executor = PythonExecutor()
        code = "df.describe()\nprint('hello')\nresults['mean'] = df['sales'].mean()"
        sanitized = executor._sanitize(code)
        assert sanitized == code

    def test_all_dangerous_keywords_present(self):
        executor = PythonExecutor()
        dangerous = [
            "os.system", "subprocess", "eval(", "exec(", "__import__",
            "open(", "shutil.rmtree", "os.remove", "os.unlink", "socket"
        ]
        for keyword in dangerous:
            assert keyword in executor._sanitize(f"x = {keyword}('test')")


class TestPythonExecutorExtract:
    def test_extract_valid_json(self):
        stdout = "some output\n__RESULTS_START__\n{\"mean\": 5.0}\n__RESULTS_END__\nmore output"
        result = PythonExecutor._extract_results(stdout)
        assert result == {"mean": 5.0}

    def test_extract_no_markers(self):
        assert PythonExecutor._extract_results("just output") == {}

    def test_extract_invalid_json(self):
        stdout = "__RESULTS_START__\nnot json\n__RESULTS_END__"
        assert PythonExecutor._extract_results(stdout) == {}


class TestPythonExecutorExecute:
    @pytest.mark.asyncio
    async def test_simple_code(self, sample_csv):
        """执行简单 pandas 代码，验证结果提取。"""
        executor = PythonExecutor()
        code = "print('shape:', df.shape)\nresults['col_count'] = len(df.columns)"
        result = await executor.execute(code, str(sample_csv))
        assert result["success"] is True
        assert "shape" in result["stdout"]
        assert result["results"]["col_count"] == 3

    @pytest.mark.asyncio
    async def test_syntax_error(self, sample_csv):
        executor = PythonExecutor()
        code = "this is not valid python"
        result = await executor.execute(code, str(sample_csv))
        assert result["success"] is False
        assert result["stderr"] != ""
