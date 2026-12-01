"""「现跑」验证：光明源码与 Python 源码都真跑一遍，拿 stdout 当证据。

光明侧走编译器的 Python 后端：``LightParser`` → ``PythonCodeGenerator`` → ``exec``。
这是 ``light ai check --json --run`` 同一套后端，只是省掉了每条样本 ~0.7s 的进程启动；
第一次 exec 的 ~9s 是运行时模块导入，进程内只付一次。
"""

from __future__ import annotations

import io
import os
import sys
import time
import traceback
from contextlib import redirect_stdout
from typing import Any, Dict, Optional, Tuple

DEFAULT_LIGHT_ROOT = os.environ.get("LIGHT_ROOT") or r"G:\dswork\duan-light-merge\light-merge"


def _ensure_light_path(root: str) -> None:
    for sub in ("", "src", "antlrparser"):
        path = root if not sub else os.path.join(root, sub)
        if path not in sys.path:
            sys.path.insert(0, path)


class _CappedIO(io.StringIO):
    """stdout 上限 4000 字：被破坏的循环可能刷出几 MB，截断后仍保留证据。"""

    def __init__(self, limit: int = 4000) -> None:
        super().__init__()
        self.limit = limit
        self.truncated = False

    def write(self, s: str) -> int:  # noqa: D401 - 覆盖 StringIO
        if self.tell() >= self.limit:
            self.truncated = True
            return len(s)
        chunk = s[: max(0, self.limit - self.tell())]
        super().write(chunk)
        if len(chunk) < len(s):
            self.truncated = True
        return len(s)


class LightRunner:
    """进程内跑光明源码：返回 ``{ok, rc, stdout, stage, error, ms}``。"""

    def __init__(self, light_root: str = DEFAULT_LIGHT_ROOT) -> None:
        self.light_root = light_root
        _ensure_light_path(light_root)
        from light_parser_v3 import LightParser  # noqa: WPS433
        from code_generator import PythonCodeGenerator  # noqa: WPS433

        self._parser_cls = LightParser
        self._gen_cls = PythonCodeGenerator
        self._warmed = False

    def _warmup(self) -> None:
        """先跑一个最小程序，把运行时模块导入的一次性开销挡在计时之外。"""
        if self._warmed:
            return
        code = self.python_source("设 温 为 1\n打印 温\n")
        if code:
            try:
                with redirect_stdout(io.StringIO()):
                    exec(compile(code[1], "<warmup>", "exec"), {"__name__": "__warmup__"})
            except Exception:  # noqa: BLE001 - 预热失败不影响后续判定
                pass
        self._warmed = True

    def python_source(self, light_source: str) -> Optional[Tuple[str, str]]:
        """光明源码 → 生成的 Python 源码；解析/代码生成失败返回 None。"""
        try:
            module = self._parser_cls().parse(light_source)
            if module is None:
                return None
            return light_source, self._gen_cls().generate(module)
        except Exception:  # noqa: BLE001 - 语法/代码生成失败都算 parse 阶段失败
            return None

    def run(self, light_source: str, timeout_ms: int = 3000,
            max_line_events: int = 400_000) -> Dict[str, Any]:
        self._warmup()
        started = time.perf_counter()
        parsed = self.python_source(light_source)
        if parsed is None:
            return {"ok": False, "rc": 1, "stdout": "", "stage": "语法",
                    "error": "parse_or_codegen_failed", "ms": _ms(started)}
        code = parsed[1]
        buf = _CappedIO()
        # 只有含 `当` 的程序才可能死循环：装 trace 会让 exec 慢 2-3 倍，别给所有样本付这笔钱
        guard = _LineGuard(max_line_events, 2.0) if "当 " in light_source else None
        try:
            if guard is not None:
                sys.settrace(guard.trace)
            with redirect_stdout(buf):
                exec(compile(code, "<light>", "exec"), {"__name__": "__main__"})
        except _LoopBudgetExceeded:
            return {"ok": False, "rc": 124, "stdout": buf.getvalue(), "stage": "超时",
                    "error": f"执行超过 {max_line_events} 步（疑似死循环）", "ms": _ms(started)}
        except Exception as exc:  # noqa: BLE001 - 运行期错误就是要记录的证据
            return {"ok": False, "rc": 1, "stdout": buf.getvalue(), "stage": "运行",
                    "error": f"{type(exc).__name__}: {exc}"[:200], "ms": _ms(started)}
        finally:
            if guard is not None:
                sys.settrace(None)
        out = buf.getvalue()
        if _ms(started) > timeout_ms:
            return {"ok": False, "rc": 124, "stdout": out, "stage": "超时",
                    "error": f"超过 {timeout_ms}ms", "ms": _ms(started)}
        return {"ok": True, "rc": 0, "stdout": out, "stage": "运行", "error": "", "ms": _ms(started)}


class PythonRunner:
    """进程内跑 Python 源码（翻译对照用）。"""

    def run(self, source: str) -> Dict[str, Any]:
        started = time.perf_counter()
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                exec(compile(source, "<py>", "exec"), {"__name__": "__main__"})
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "rc": 1, "stdout": buf.getvalue(),
                    "error": f"{type(exc).__name__}: {exc}"[:200], "ms": _ms(started)}
        return {"ok": True, "rc": 0, "stdout": buf.getvalue(), "error": "", "ms": _ms(started)}


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


class _LoopBudgetExceeded(RuntimeError):
    """执行步数超预算：当作「死循环」，样本记超时证据。"""


class _LineGuard:
    """按行事件计数，拦住死循环；只在含 ``当`` 的程序上启用。"""

    def __init__(self, limit: int, seconds: float = 2.0) -> None:
        self.limit = limit
        self.seconds = seconds
        self.count = 0
        self.started = time.perf_counter()

    def trace(self, frame, event, arg):  # noqa: ANN001 - sys.settrace 协议
        if event == "line":
            self.count += 1
            # 步数 + 墙钟双闸：乘法嵌套可能步数没到、但单步很慢（如大整数），
            # 只靠计数会漏；任一超标都按「死循环」拦下，避免拖住整个批量。
            if self.count > self.limit:
                raise _LoopBudgetExceeded()
            if self.count % 2048 == 0 and time.perf_counter() - self.started > self.seconds:
                raise _LoopBudgetExceeded()
        return self.trace
