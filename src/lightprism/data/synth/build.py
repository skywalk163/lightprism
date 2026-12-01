"""装配五路来源 → ``data/train_v2``，并做清单与验收。

口径说明（与 T-0576 一致）：token 按**字符数**计。中文源码里 1 字约 1 token，
这样算出来的数字只会偏保守；manifest 里同时记录字符数与样本数。
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .emit import to_light, to_python
from .generate import CATEGORIES, FAMILY_CAP, SOURCES, sample_program
from .model import canonical_hash, skeleton, skeleton_hash
from .verify import LightRunner, PythonRunner

#: 各路来源的字符预算（合计 = 150M）。
TOKEN_BUDGET: Dict[str, int] = {
    "light_source": 3_000_000,
    "translation": 30_000_000,
    "syntax_synth": 80_000_000,
    "task_program": 25_000_000,
    "decision_err": 4_000_000,
}
#: 总 token 下限（卡面）。
MIN_TOTAL_TOKENS = 150_000_000
#: checker 通过率下限。
MIN_PASS_RATE = 0.70
#: 与评测集 5-gram 重合率上限。
MAX_EVAL_OVERLAP = 0.05
#: 单模板家族样本占比上限。
MAX_FAMILY_SHARE = FAMILY_CAP
#: AST 骨架种类下限。
MIN_SKELETONS = 50_000
#: 每类（含通用）占比下限。
MIN_CATEGORY_SHARE = 0.05

CATEGORY_TASKS = {
    "数学运算": ("计算两个数的和与积并打印", "把两个整数相加相乘后输出结果"),
    "字符串处理": ("定义若干文本变量并逐条打印", "把字符串依次输出到标准输出"),
    "列表操作": ("遍历整数列表求和并打印首元素", "对列表做累加，再打印第一个和第二个元素"),
    "条件分支": ("比较两个数的大小并按条件打印不同文本", "用如果/否则判断两数关系"),
    "循环迭代": ("用当循环累加计数，再遍历列表乘以二", "写一个循环累加并逐项翻倍的例子"),
    "函数封装": ("定义段落函数求和并返回两倍结果", "把加法封进段落并调用它"),
    "通用程序": ("混合赋值、条件与循环的练习程序", "一个包含多种语句类型的综合示例"),
}


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


# --------------------------------------------------------------------------
# 样本构造
# --------------------------------------------------------------------------
def make_record(source: str, category: str, family: str, task: str, light: str,
                python: str, evidence: Dict[str, Any]) -> Dict[str, Any]:
    text = task + "\n" + light + "\n" + str(evidence.get("stdout") or "")
    record = {
        "sample_id": f"{source}-{_stable_seed(source, light):012x}",
        "source": source,
        "category": category,
        "family": family,
        "task": task,
        "code": light,
        "language": "light",
        "expected_stdout": str(evidence.get("stdout") or ""),
        "evidence": {
            "ok": bool(evidence.get("ok")),
            "rc": int(evidence.get("rc", 1)),
            "stage": evidence.get("stage", ""),
            "error": evidence.get("error", ""),
            "ms": int(evidence.get("ms", 0)),
            "sha256": hashlib.sha256(light.encode("utf-8")).hexdigest(),
            "runner": "light_parser_v3+PythonCodeGenerator",
        },
        "chars": len(text),
        "skeleton": skeleton_hash_from_source(light),
    }
    if python:
        record["python"] = python
    return record


def skeleton_hash_from_source(light: str) -> str:
    """源码级骨架：按行归一（去字面量/标识符），给没 AST 的真实文件也用。"""
    lines = []
    for line in light.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        head = stripped.split("：")[0].split("(")[0]
        head = "".join(ch if not ch.isalnum() else "#" for ch in head)
        lines.append(f"{indent}:{head}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def _task_text(category: str, index: int) -> str:
    base = CATEGORY_TASKS[category]
    return f"{base[index % len(base)]}（示例 {index // len(base) + 1}）"


def _family_of(program: Sequence[tuple], source: str) -> str:
    """模板家族 = 来源 + 前若干语句类型 + 规模档：同一「写法套路」，不是同一份代码。"""
    kinds = [stmt[0] for stmt in program[:4]]
    return f"{source}:{len(program) // 10}:{'-'.join(kinds)}"


# --------------------------------------------------------------------------
# 生成任务（父进程按需产出，验证在子进程）
# --------------------------------------------------------------------------
def gen_syntax(index: int) -> Dict[str, Any]:
    category = CATEGORIES[index % len(CATEGORIES)]
    program = sample_program(_stable_seed("syntax", index) % (2**31), category,
                             size=random.Random(index).randint(34, 52))
    light = to_light(program)
    return {"source": "syntax_synth", "category": category, "light": light,
            "python": "", "task": _task_text(category, index),
            "family": _family_of(program, "syntax_synth")}


def gen_translation(index: int) -> Dict[str, Any]:
    category = CATEGORIES[index % len(CATEGORIES)]
    program = sample_program(_stable_seed("trans", index) % (2**31), category,
                             size=random.Random(index + 11).randint(30, 46))
    return {"source": "translation", "category": category, "light": to_light(program),
            "python": to_python(program), "task": _task_text(category, index),
            "family": _family_of(program, "translation")}


def gen_task_program(index: int) -> Dict[str, Any]:
    category = CATEGORIES[index % len(CATEGORIES)]
    program = sample_program(_stable_seed("task", index) % (2**31), category,
                             size=random.Random(index + 23).randint(26, 40))
    return {"source": "task_program", "category": category, "light": to_light(program),
            "python": "", "task": _task_text(category, index),
            "family": _family_of(program, "task_program")}


def gen_mutation(index: int) -> Dict[str, Any]:
    """真跑失败的样本：拿合成程序做一次真实破坏，再让 checker 自己报错。"""
    program = sample_program(_stable_seed("mut", index) % (2**31),
                             CATEGORIES[index % len(CATEGORIES)],
                             size=random.Random(index + 31).randint(10, 24))
    light = to_light(program)
    rng = random.Random(index + 7)
    lines = light.splitlines()
    if len(lines) < 3:
        return {"source": "decision_err", "category": "通用程序", "light": light,
                "python": "", "task": "运行这段光明代码并报告结果", "family": "decision_err:empty"}
    pos = rng.randrange(len(lines))
    # 大多数破坏要「一定」打穿解析：随机删个冒号常常照样能跑，等于白烧验证时间
    kind = "append_else" if rng.random() < 0.7 else rng.choice(
        ("drop_colon", "break_assign", "bad_keyword", "unclosed"))
    if kind == "drop_colon":
        lines[pos] = lines[pos].replace("：", "")
    elif kind == "break_assign":
        lines[pos] = lines[pos].replace(" 为 ", " ", 1) if " 为 " in lines[pos] else lines[pos] + " 加"
    elif kind == "bad_keyword":
        lines[pos] = lines[pos].replace("设 ", "设定 ", 1) if lines[pos].strip().startswith("设 ") else "否则 " + lines[pos]
    elif kind == "append_else":
        # `否则` 没有配对的 `如果`：解析器必然报错，是真实的语法失败
        lines.append("否则 1")
    else:
        lines = lines[: max(1, pos)]
    return {"source": "decision_err", "category": "通用程序", "light": "\n".join(lines) + "\n",
            "python": "", "task": "运行这段光明代码并报告结果", "family": f"decision_err:{kind}"}


GENERATORS = {
    "syntax_synth": gen_syntax,
    "translation": gen_translation,
    "task_program": gen_task_program,
    "decision_err": gen_mutation,
}


# --------------------------------------------------------------------------
# 子进程验证
# --------------------------------------------------------------------------
_RUNNER: Optional[LightRunner] = None
_PY_RUNNER = PythonRunner()


def _init_worker(light_root: str) -> None:
    global _RUNNER
    _RUNNER = LightRunner(light_root)


def _verify(item: Dict[str, Any]) -> Dict[str, Any]:
    assert _RUNNER is not None
    result = _RUNNER.run(item["light"])
    item = dict(item)
    item["evidence"] = result
    if item["source"] == "translation":
        py = _PY_RUNNER.run(item["python"]) if result["ok"] else {"ok": False}
        item["python_stdout"] = py.get("stdout", "")
        item["translation_match"] = bool(result["ok"] and py.get("ok")
                                         and py.get("stdout") == result["stdout"])
    return item


def _counts_toward_budget(source: str, item: Dict[str, Any]) -> bool:
    """预算口径：正常来源按「通过」计，decision_err 按「真实失败」计。

    decision_err 要的就是跑不通的样本，若仍按 ok 计预算，失败样本永远不计账，
    只能一路跑到 max_tasks，等于把整卡时间耗在这一路上。
    """
    ev = item.get("evidence") or {}
    if source == "decision_err":
        return (not ev.get("ok")) and ev.get("stage") in ("语法", "运行")
    return bool(ev.get("ok"))


def _collect_tasks(source: str, quota: int, light_root: str, workers: int,
                   base_index: int = 0, max_tasks: int = 400_000,
                   gen=None, gen_kwargs=None) -> List[Dict[str, Any]]:
    """按字符预算批量验证：够量就停，失败样本也返回（用于统计通过率）。"""
    gen = gen or GENERATORS[source]
    kwargs = dict(gen_kwargs or {})
    out: List[Dict[str, Any]] = []
    chars = 0
    batch = 512
    index = base_index
    if workers <= 1:
        runner = LightRunner(light_root)
        while chars < quota and len(out) < max_tasks:
            for i in range(batch):
                item = gen(index + i, **kwargs)
                result = runner.run(item["light"])
                item = dict(item)
                item["evidence"] = result
                if item["source"] == "translation":
                    py = _PY_RUNNER.run(item["python"]) if result["ok"] else {"ok": False}
                    item["translation_match"] = bool(
                        result["ok"] and py.get("ok") and py.get("stdout") == result["stdout"])
                item["chars"] = (len(item["task"]) + len(item["light"])
                                 + len(item.get("python", ""))
                                 + len(result.get("stdout", "")))
                out.append(item)
                if result["ok"]:
                    chars += item["chars"]
            index += batch
            if len(out) % 1024 < batch:
                print(f"[{source}] 已跑 {len(out)} 条，收 {chars:,} 字符", flush=True)
            if chars >= quota:
                break
        return out
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(light_root,)) as pool:
        while chars < quota and len(out) < max_tasks:
            items = [gen(index + i, **kwargs) for i in range(batch)]
            index += batch
            for item in pool.map(_verify, items, chunksize=32):
                item["chars"] = len(item["task"]) + len(item["light"]) + len(item.get("python", "")) + len(item["evidence"].get("stdout", ""))
                out.append(item)
                if item["evidence"]["ok"]:
                    chars += item["chars"]
            if chars >= quota:
                break
    return out


# --------------------------------------------------------------------------
# 真实 .light 文件（light_source / task_program 的真实程序来源）
# --------------------------------------------------------------------------
BANNED_IN_REAL_FILE = (
    "LSP", "lsp", "服务器", "socket", "input(", "argparse", "subprocess",
    "os.system", "当 真", "while True", "断点", "调试器",
    # 真实仓里的并发/异步示例会起任务、刷屏、挂住；只留纯计算的示例文件
    "异步", "并发", "频道", "工人", "竞速", "等待", "输入(", "服务器", "运行.py", "http", "socket",
    # 真实仓里的 `当 ...` 循环没有步数上限，现跑可能几十秒到挂死；合成侧不受此限
    "当 ",
)


def safe_real_file(text: str) -> bool:
    """真实仓文件里混着 LSP 服务、交互脚本：它们会挂住现跑，必须挡在门外。"""
    if any(token in text for token in BANNED_IN_REAL_FILE):
        return False
    return True


def iter_light_files(light_root: Path) -> Iterable[Path]:
    for path in light_root.rglob("*.light"):
        if any(part in {".git", ".venv", "__pycache__", "dist", "build"} for part in path.parts):
            continue
        yield path


def _clean_light(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines()).strip() + "\n"


def collect_light_source(light_root: Path, quota: int, workers: int) -> List[Dict[str, Any]]:
    """真实仓内 .light：去重 → 现跑 → 通过才收。"""
    seen: set = set()
    items: List[Dict[str, Any]] = []
    for path in iter_light_files(light_root):
        try:
            text = _clean_light(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            continue
        if len(text) < 60 or len(text) > 12000:
            continue
        if not safe_real_file(text):
            continue
        key = canonical_hash(text)
        if key in seen:
            continue
        seen.add(key)
        rel = path.relative_to(light_root)
        items.append({"source": "light_source", "category": "通用程序",
                      "light": text, "python": "",
                      "task": f"阅读并运行仓内示例：{str(rel).replace(chr(92), '/')}",
                      "family": f"light_source:{rel.parent.name}"})
    out: List[Dict[str, Any]] = []
    chars = 0
    import time as _time

    deadline = _time.time() + 600  # 真实仓文件最多跑 10 分钟，剩下额度交给合成来源
    if workers <= 1:
        runner = LightRunner(str(light_root))
        for item in items:
            if _time.time() > deadline:
                break
            result = runner.run(item["light"])
            item = dict(item)
            item["evidence"] = result
            item["chars"] = len(item["task"]) + len(item["light"]) + len(result.get("stdout", ""))
            out.append(item)
            if result["ok"]:
                chars += item["chars"]
            if chars >= quota:
                break
        return out
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(str(light_root),)) as pool:
        for item in pool.map(_verify, items, chunksize=8):
            item["chars"] = len(item["task"]) + len(item["light"]) + len(item["evidence"].get("stdout", ""))
            out.append(item)
            if item["evidence"]["ok"]:
                chars += item["chars"]
            if chars >= quota:
                break
    return out

