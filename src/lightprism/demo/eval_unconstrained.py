# -*- coding: utf-8 -*-
"""T-0558 · 无约束评测工具链：关掉结构约束 + 外部 checker 复核。

## 为什么要有这个脚本

``demo/infer_demo.py`` 的 ``load_demo_generator`` 默认 ``constrain_structure=True``：
``<CODE>`` / ``</CODE>`` / ``<V:…>`` 全由解码器状态机强制吐出，所以「结构合法 6/6」
只能证明**解码器**会补齐骨架，不能证明**模型**学会了结构；而模型自己生成的
``<V:PASS>`` 只是学着写出来的标签——300m_2000 的 6 条错误代码全部生成了 ``PASS``。

因此本脚本的口径是：

* **裸生成**：``constrain_structure=False``（默认，且 CLI 里没有把它打开的参数），
  只保留空槽 ``-inf`` 掩码（那是词表槽位卫生，不是结构约束，可用
  ``--no-mask-empty-slots`` 一起关掉做更极端的对照，产物里会记下当时用的是哪种）；
* **语义正确性另算**：把抽出来的 ``<CODE>`` 交给 ``light ai check --json --no-corpus
  --run``（复用 ``exporters/light_check.py`` 的调用约定，带 ``--run`` 真跑），
  需要比对期望输出时再跑一次 ``light run`` 取程序 stdout；
* **``<V:PASS>`` 不计分**：``semantic_ok`` 只在「外部 checker 判 ok」**且**
  「stdout 与固定 prompt 的期望一致」时为 ``True``。没有期望输出的 prompt
  一律记 ``semantic_ok=False``（``reason="no_expectation"``），宁可少算，不许虚高。
* ``light`` 仓不在路径上时记 ``checker="unavailable"``，摘要里必须如实写
  「语义未复核」，绝不把 ``V:PASS`` 折算成通过。

## 产物

* ``<out-dir>/unconstrained_eval_<label>.json``：**整批固定 prompt 集**、每条原始生成
  文本、逐条指标与结论，别人拿同一份 JSON 就能复跑同一批；
* ``<out-dir>/unconstrained_eval_<label>.md``：Markdown 摘要表（含两列结构合法率）。

## 用法

    PYTHONPATH=src python -m lightprism.demo.eval_unconstrained \\
        --ckpt lightprism_runs/300m_2000/model.pt --label 300m_2000 --out-dir reports

``--tasks-file`` 可换成自己的 JSON（``[{"id": ..., "task": ..., "expected_stdout": ...}]``）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "DEFAULT_PROMPTS",
    "PROMPT_COUNT_MIN",
    "EvalConfig",
    "ExternalChecker",
    "control_density",
    "repetition_stats",
    "has_code_pair",
    "has_validation",
    "evaluate_text",
    "semantic_ok",
    "run_eval",
    "summarize",
    "write_artifacts",
    "build_arg_parser",
    "main",
]

#: 固定 prompt 集至少要有这么多条，低于它直接报错（卡面要求 ≥6）。
PROMPT_COUNT_MIN = 6

#: 默认固定 prompt 集。``expected_stdout`` 为 ``None`` 表示该条没有可比对的期望
#: 输出——这种条目**永远**不会被记成语义通过（不猜）。
DEFAULT_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "sort-files",
        "task": "把 文件列表 = [\"b.txt\", \"a.txt\", \"c.txt\"] 按字典序排序，然后逐行打印每个文件名",
        "expected_stdout": "a.txt\nb.txt\nc.txt",
        "covers": "文件排序",
    },
    {
        "id": "json-field",
        "task": "读取 配置.json 里的 名字 字段并打印出来",
        "expected_stdout": None,
        "covers": "读 JSON 字段（期望值取决于被测文件，不做硬比对）",
    },
    {
        "id": "fix-add",
        "task": "修正这段代码并打印结果：def add(a, b) return a + b；调用 打印(加(1, 2))",
        "expected_stdout": "3",
        "covers": "修 def add(a, b) return a + b",
    },
    {
        "id": "list-sort",
        "task": "把 数字列表 = [3, 1, 2] 从小到大排序，然后打印排序后的列表内容",
        "expected_stdout": "1 2 3",
        "covers": "列表排序",
    },
    {
        "id": "even-check",
        "task": "判断 7 是否为偶数，是就打印 真，否则打印 假",
        "expected_stdout": "假",
        "covers": "判断偶数",
    },
    {
        "id": "text-replace",
        "task": "把文本 \"abcabc\" 里的 \"ab\" 全部替换成 \"xy\"，然后打印替换后的文本",
        "expected_stdout": "xycxyc",
        "covers": "文本替换",
    },
]

_CODE_RE = re.compile(r"<CODE>(.*?)</CODE>", re.S)
_VALIDATION_RE = re.compile(r"<V:[^>]+>")
_VPASS_RE = re.compile(r"<V:PASS>")
_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# 纯逻辑：都能在不装 torch 的前提下单测
# ---------------------------------------------------------------------------
def load_prompts(tasks_file: str | Path | None = None) -> List[Dict[str, Any]]:
    """读固定 prompt 集；默认用 :data:`DEFAULT_PROMPTS`。"""
    if tasks_file is None:
        prompts = [dict(p) for p in DEFAULT_PROMPTS]
    else:
        raw = json.loads(Path(tasks_file).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("prompts") or raw.get("tasks") or []
        prompts = []
        for i, item in enumerate(raw):
            if not isinstance(item, dict) or not item.get("task"):
                raise ValueError(f"prompt 集第 {i + 1} 条缺少 task 字段: {item!r}")
            prompts.append({
                "id": str(item.get("id") or f"task-{i + 1}"),
                "task": str(item["task"]),
                "expected_stdout": item.get("expected_stdout"),
                "covers": item.get("covers") or "",
            })
    if len(prompts) < PROMPT_COUNT_MIN:
        raise ValueError(
            f"固定 prompt 集至少要有 {PROMPT_COUNT_MIN} 条，收到 {len(prompts)} 条")
    ids = [p["id"] for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"prompt id 重复: {ids}")
    return prompts


def has_code_pair(text: str) -> bool:
    """是否有**恰好一对** ``<CODE>…</CODE>``。"""
    t = text or ""
    return (t.count("<CODE>") == 1 and t.count("</CODE>") == 1
            and t.index("<CODE>") < t.index("</CODE>"))


def has_validation(text: str) -> bool:
    return bool(_VALIDATION_RE.search(text or ""))


def structure_legal(text: str) -> bool:
    """与 ``infer_demo.structure_legal`` 同口径：成对 ``<CODE>`` 且以 ``<V:…>`` 收尾。

    本模块不 import ``infer_demo``（它会拉 torch），所以这里照同一套判据重写一遍；
    两处口径必须一致，否则「有约束 / 无约束」两列不可比。
    """
    t = text or ""
    if "<TASK>" in t or "</TASK>" in t:
        return False
    if not has_code_pair(t):
        return False
    tail = t[t.index("</CODE>") + len("</CODE>"):]
    return bool(_VALIDATION_RE.search(tail))


def extract_code(text: str) -> str:
    """只取 ``<CODE>`` 内容；没有标记就是空。"""
    m = _CODE_RE.search(text or "")
    return m.group(1).strip() if m else ""


def control_density(kinds: Sequence[str]) -> Dict[str, Any]:
    """控制 token 密度：**决策 token 数 / 总 token 数**（卡面口径）。

    同时给出控制 token 总体（结构 + 决策 + 验证）占比，便于和 12.97% 那批老数据对照。
    """
    total = len(kinds)
    decision = sum(1 for k in kinds if k == "decision")
    structure = sum(1 for k in kinds if k == "structure")
    validation = sum(1 for k in kinds if k == "validation")
    control = decision + structure + validation
    return {
        "total_tokens": total,
        "decision_tokens": decision,
        "structure_tokens": structure,
        "validation_tokens": validation,
        "control_tokens": control,
        "decision_density": (decision / total) if total else 0.0,
        "control_density": (control / total) if total else 0.0,
    }


def repetition_stats(ids: Sequence[int], min_run: int = 6,
                     distinct_floor: float = 0.15) -> Dict[str, Any]:
    """重复退化：连续同 token 长跑 + 词表多样性。

    * ``longest_run`` ≥ ``min_run`` → 退化（典型形态：一屏空格 / 同一个字）；
    * ``distinct_ratio`` < ``distinct_floor`` 且 token 数 ≥ 16 → 退化（换着花样复读）。
    """
    seq = list(ids)
    longest = 0
    run = 0
    prev = None
    for tid in seq:
        if isinstance(tid, int) and tid == prev:
            run += 1
        else:
            run = 1
            prev = tid
        longest = max(longest, run)
    distinct = len(set(seq))
    ratio = (distinct / len(seq)) if seq else 0.0
    degenerate = longest >= int(min_run) or (
        len(seq) >= 16 and ratio < float(distinct_floor))
    return {
        "longest_same_token_run": longest,
        "distinct_tokens": distinct,
        "distinct_ratio": ratio,
        "degenerate": bool(degenerate),
    }


def evaluate_text(ids: Sequence[int], text: str, kinds: Sequence[str],
                  *, min_run: int = 6) -> Dict[str, Any]:
    """一条生成的结构 / 密度 / 退化指标（不含语义结论）。"""
    kinds = list(kinds)
    code = extract_code(text)
    density = control_density(kinds)
    rep = repetition_stats(ids, min_run=min_run)
    return {
        "generated_tokens": len(ids) if ids else len(kinds),
        "code_pair": has_code_pair(text),
        "has_validation": has_validation(text),
        "vpass_generated": bool(_VPASS_RE.search(text or "")),
        "code_empty": not bool(code),
        "code": code,
        "structure_legal": structure_legal(text),
        "density": density,
        "repetition": rep,
    }


def _norm_stdout(text: str | None) -> str:
    """stdout 比对口径：按行去尾空白、丢空行。**比 format 更宽松，不会虚高通过**。"""
    if text is None:
        return ""
    lines = [_WS_RE.sub(" ", ln).strip() for ln in str(text).replace("\r\n", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln)


def semantic_ok(*, check_pass: bool, stdout: str | None,
                expected_stdout: str | None) -> Dict[str, Any]:
    """语义通过的**唯一**定义：外部 checker 判 ok **且** stdout 和期望一致。

    ``<V:PASS>`` 不参与判断——模型自己写的标签不算证据。
    """
    if expected_stdout is None:
        return {"semantic_ok": False, "reason": "no_expectation",
                "stdout_match": None}
    if not check_pass:
        return {"semantic_ok": False, "reason": "checker_failed",
                "stdout_match": None}
    match = _norm_stdout(stdout) == _norm_stdout(expected_stdout)
    return {
        "semantic_ok": bool(match),
        "reason": "ok" if match else "stdout_mismatch",
        "stdout_match": bool(match),
    }


# ---------------------------------------------------------------------------
# 外部 checker：light ai check + light run
# ---------------------------------------------------------------------------
class ExternalChecker:
    """``light ai check --json --no-corpus --run`` 的真值检查，外加跑一次取 stdout。

    调用约定与 :class:`lightprism.exporters.light_check.LightChecker` 一致（同一个
    解释器、同一组参数、``cwd=light_root``、临时 ``.light`` 文件）；这里没有直接调
    ``check_source`` 是因为它把子进程 stdout（被测程序输出）丢掉了，而本脚本要拿
    stdout 和固定期望比对。
    """

    def __init__(self, light_root: str | Path | None, *,
                 timeout: float = 120.0, run_timeout: int = 30,
                 enabled: bool = True) -> None:
        self.light_root = Path(light_root).expanduser() if light_root else None
        self.timeout = float(timeout)
        self.run_timeout = int(run_timeout)
        self.enabled = bool(enabled)
        self.checks = 0
        self.unavailable_reason = ""

    # ---- 可用性 -------------------------------------------------------
    def available(self) -> bool:
        if not self.enabled:
            self.unavailable_reason = "checker_disabled"
            return False
        if self.light_root is None:
            self.unavailable_reason = "no_light_root"
            return False
        if not (self.light_root / "cli" / "light.py").is_file():
            self.unavailable_reason = (
                f"light 仓不可用（找不到 {self.light_root / 'cli' / 'light.py'}）")
            return False
        return True

    # ---- 主入口 -------------------------------------------------------
    def check(self, source: str) -> Dict[str, Any]:
        """返回 ``{checker, check_pass, validation, diagnostics, stdout, error}``。"""
        if not self.available():
            return {"checker": "unavailable", "check_pass": False,
                    "validation": "", "diagnostics": [],
                    "stdout": None, "error": self.unavailable_reason}
        self.checks += 1
        with tempfile.NamedTemporaryFile("w", suffix=".light", encoding="utf-8",
                                         delete=False) as fh:
            fh.write(source)
            path = Path(fh.name)
        try:
            payload, err = self._ai_check(path)
            if payload is None:
                return {"checker": "error", "check_pass": False, "validation": "",
                        "diagnostics": [], "stdout": None, "error": err}
            ok = bool(payload.get("ok"))
            stdout = None
            if ok:  # 只有 checker 放行才值得再跑一次拿程序输出
                stdout, run_err = self._run_program(path)
                if run_err:
                    return {"checker": "error", "check_pass": False, "validation": "",
                            "diagnostics": list(payload.get("diagnostics") or []),
                            "stdout": None, "error": run_err}
            return {
                "checker": "ok" if ok else "fail",
                "check_pass": ok,
                "validation": "",
                "diagnostics": list(payload.get("diagnostics") or []),
                "stdout": stdout,
                "error": "",
            }
        finally:
            try:
                path.unlink()
            except OSError:
                pass

    # ---- 子进程 -------------------------------------------------------
    def _ai_check(self, path: Path) -> tuple[dict | None, str]:
        cmd = [sys.executable, "-X", "utf8", "-m", "cli.light", "ai", "check",
               "--json", "--no-corpus", "--run", "--timeout", str(self.run_timeout),
               str(path)]
        try:
            proc = subprocess.run(cmd, cwd=str(self.light_root), capture_output=True,
                                  text=True, encoding="utf-8", errors="replace",
                                  timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return None, f"light ai check 超时（{self.timeout}s）"
        except OSError as exc:
            return None, f"无法启动子进程: {exc}"
        payload = _parse_json(proc.stdout)
        if payload is None:
            return None, (f"stdout 不是合法 JSON（rc={proc.returncode}）: "
                          f"{proc.stdout[:200]}")
        return payload, ""

    def _run_program(self, path: Path) -> tuple[str | None, str]:
        cmd = [sys.executable, "-X", "utf8", "-m", "cli.light", "run", str(path)]
        try:
            proc = subprocess.run(cmd, cwd=str(self.light_root), capture_output=True,
                                  text=True, encoding="utf-8", errors="replace",
                                  timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return None, f"light run 超时（{self.timeout}s）"
        except OSError as exc:
            return None, f"无法启动子进程: {exc}"
        if proc.returncode != 0:
            return None, f"light run 非零退出（rc={proc.returncode}）: {(proc.stderr or '')[:200]}"
        return proc.stdout, ""


def _parse_json(text: str) -> dict | None:
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            return None
    return payload if isinstance(payload, dict) else None


# ---------------------------------------------------------------------------
# 评测主体
# ---------------------------------------------------------------------------
def verdict_for(*, metrics: Dict[str, Any], check: Dict[str, Any],
                expected_stdout: str | None) -> Dict[str, Any]:
    """一条样本的语义结论（唯一入口，方便测试把口径改坏来验证护栏）。

    口径红线就在这里：看 checker 的 ``check_pass`` 与程序 stdout，
    **不看**模型自己写的 ``<V:PASS>``。
    """
    return semantic_ok(check_pass=bool(check.get("check_pass")),
                       stdout=check.get("stdout"),
                       expected_stdout=expected_stdout)


@dataclass
class EvalConfig:
    max_new_tokens: int = 64
    min_repeat_run: int = 6
    constrained_baseline: bool = True
    mask_empty_slots: bool = True
    label: str = "model"


def _kinds_of(generator: Any, ids: Sequence[int]) -> List[str]:
    """给每个生成 token 打 kind（structure/decision/validation/text）。"""
    kind_of = getattr(generator, "token_kind_of", None)
    if callable(kind_of):
        return [str(kind_of(i)) for i in ids]
    tokenizer = getattr(generator, "tokenizer", None)
    kind_of = getattr(tokenizer, "kind_of", None)
    if callable(kind_of):
        return [str(kind_of(i)) for i in ids]
    vocab = getattr(generator, "vocab", None)
    kind_of = getattr(vocab, "kind_of", None)
    if callable(kind_of):
        return [str(kind_of(i)) for i in ids]
    return ["unknown"] * len(list(ids))


def _generate(generator: Any, task: str, max_new_tokens: int) -> Dict[str, Any]:
    out = generator.generate(task, max_new_tokens=max_new_tokens)
    ids = [int(i) for i in (out.get("ids") or [])]
    text = str(out.get("text") or "")
    return {"ids": ids, "text": text, "truncated": bool(out.get("truncated")),
            "structure_ok": bool(out.get("structure_ok"))}


def run_eval(generator_factory: Callable[..., Any], prompts: Sequence[Dict[str, Any]],
             cfg: EvalConfig, checker: ExternalChecker) -> Dict[str, Any]:
    """跑完整一轮：无约束裸生成（主列）+ 可选的有约束对照列。

    ``generator_factory(**kwargs)`` 必须接受 ``constrain_structure`` /
    ``mask_empty_slots`` / ``max_new_tokens``；测试里换成假生成器即可，不依赖 torch。
    """
    samples: Dict[str, List[Dict[str, Any]]] = {"unconstrained": []}
    if cfg.constrained_baseline:
        samples["constrained"] = []

    created: Dict[str, Any] = {}
    for condition in samples:
        constrain = condition == "constrained"
        created[condition] = generator_factory(
            constrain_structure=constrain,
            mask_empty_slots=cfg.mask_empty_slots,
            max_new_tokens=cfg.max_new_tokens,
        )

    for prompt in prompts:
        for condition, generator in created.items():
            out = _generate(generator, prompt["task"], cfg.max_new_tokens)
            kinds = _kinds_of(generator, out["ids"])
            metrics = evaluate_text(out["ids"], out["text"], kinds,
                                    min_run=cfg.min_repeat_run)
            # 只有无约束主列做语义复核：约束列是产品口径，语义也不是它证明的
            if condition == "unconstrained" and not metrics["code_empty"]:
                check = checker.check(metrics["code"])
            elif condition == "unconstrained":
                check = {"checker": "skipped", "check_pass": False, "validation": "",
                         "diagnostics": [], "stdout": None, "error": "empty_code"}
            else:
                check = {"checker": "not_run", "check_pass": False, "validation": "",
                         "diagnostics": [], "stdout": None, "error": ""}
            verdict = verdict_for(metrics=metrics, check=check,
                                  expected_stdout=prompt.get("expected_stdout"))
            samples[condition].append({
                "id": prompt["id"],
                "task": prompt["task"],
                "expected_stdout": prompt.get("expected_stdout"),
                "covers": prompt.get("covers") or "",
                "raw_text": out["text"],
                "ids": out["ids"],
                "truncated": out["truncated"],
                **metrics,
                "checker": check["checker"],
                "check_pass": bool(check["check_pass"]),
                "check_error": check.get("error") or "",
                "stdout": check.get("stdout"),
                "semantic_ok": verdict["semantic_ok"],
                "semantic_reason": verdict["reason"],
            })
    return samples


def summarize(samples: Dict[str, List[Dict[str, Any]]],
              checker: ExternalChecker) -> Dict[str, Any]:
    """把卡面要求的那几个数算出来（每列分开，不合并不代换）。"""
    def _rate(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
        n = len(rows)
        hit = sum(1 for r in rows if r.get(key))
        return {"n": n, "hit": hit, "rate": (hit / n) if n else 0.0}

    unconstrained = samples.get("unconstrained", [])
    constrained = samples.get("constrained", [])
    n = len(unconstrained)
    # 空代码段的样本根本没东西可复核，不能把它们算成「checker 没跑到」
    checkable = sum(1 for r in unconstrained if not r["code_empty"])
    checked = sum(1 for r in unconstrained if r["checker"] in ("ok", "fail"))
    semantic = sum(1 for r in unconstrained if r["semantic_ok"])
    densities = [r["density"]["decision_density"] for r in unconstrained]
    controls = [r["density"]["control_density"] for r in unconstrained]
    vpass = sum(1 for r in unconstrained if r["vpass_generated"])
    degenerate = sum(1 for r in unconstrained if r["repetition"]["degenerate"])
    empty_code = sum(1 for r in unconstrained if r["code_empty"])

    if not checker.enabled:
        status = "unavailable"
    elif checked == checkable:
        status = "ok"
    elif checked == 0:
        status = "unavailable"
    else:
        status = "partial"
    if checkable == 0:
        note = "无语义可复核：全部代码段为空（语义正确率按全分母计 0）"
        reviewed = False
    elif checked == checkable:
        note = f"语义已复核（分母 = {checkable} 条非空代码段；空代码段按不通过计）"
        reviewed = True
    else:
        note = "语义未复核（checker 不可用或未覆盖全部非空代码段）"
        reviewed = False

    summary = {
        "prompts": n,
        "structure_legal_constrained": (
            _rate(constrained, "structure_legal") if constrained else None),
        "structure_legal_unconstrained": _rate(unconstrained, "structure_legal"),
        "code_pair_unconstrained": _rate(unconstrained, "code_pair"),
        "semantic_ok": {"n": n, "hit": semantic,
                        "rate": (semantic / n) if n else 0.0},
        "checkable": checkable,
        "checker_checked": checked,
        "checker_status": status,
        "checker_unavailable_reason": checker.unavailable_reason,
        "vpass_generated": vpass,
        # 口径红线：模型自己写的 ``<V:PASS>`` 永远不折算成通过
        "vpass_counted_as_pass": 0,
        "degenerate": degenerate,
        "empty_code": empty_code,
        "mean_decision_density": (sum(densities) / n) if n else 0.0,
        "mean_control_density": (sum(controls) / n) if n else 0.0,
        "semantic_reviewed": reviewed,
        "semantic_note": note,
    }
    return summary


def studied(checked: int, n: int) -> bool:
    """全部样本都被外部 checker 复核过才算「语义已复核」。"""
    return bool(n) and checked == n


# ---------------------------------------------------------------------------
# 产物
# ---------------------------------------------------------------------------
def _md_table(rows: List[Dict[str, Any]]) -> List[str]:
    lines = [
        "| # | prompt | 结构合法 | 代码段 | 决策密度 | 生成 <V:PASS> | 重复退化 | checker | 语义 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| {id} | {task} | {legal} | {code} | {dens:.2%} | {vp} | {deg} | {ck} | {sem} |".format(
            id=r["id"],
            task=r["task"].replace("|", "\\|")[:36],
            legal="✅" if r["structure_legal"] else "❌",
            code="空" if r["code_empty"] else "有",
            dens=r["density"]["decision_density"],
            vp="是" if r["vpass_generated"] else "否",
            deg="是" if r["repetition"]["degenerate"] else "否",
            ck=r["checker"],
            sem="通过" if r["semantic_ok"] else "不通过",
        ))
    return lines


def write_artifacts(out_dir: str | Path, label: str, cfg: EvalConfig, *,
                    meta: Dict[str, Any], prompts: Sequence[Dict[str, Any]],
                    samples: Dict[str, List[Dict[str, Any]]],
                    summary: Dict[str, Any]) -> Dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "lightprism.unconstrained_eval/1",
        "label": label,
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": {
            "max_new_tokens": cfg.max_new_tokens,
            "min_repeat_run": cfg.min_repeat_run,
            "constrained_baseline": cfg.constrained_baseline,
            "mask_empty_slots": cfg.mask_empty_slots,
            "constrain_structure": False,
        },
        "meta": meta,
        # 固定 prompt 集整批写进产物：别人复跑必须是同一批
        "prompt_set": [dict(p) for p in prompts],
        "summary": summary,
        "samples": samples,
    }
    json_path = out / f"unconstrained_eval_{label}.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    md: List[str] = [
        f"# 无约束评测 · {label}",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- checkpoint：`{meta.get('ckpt', '')}`",
        f"- 口径：`constrain_structure=False`（裸生成），外部 checker = `{meta.get('checker_cmd', '')}`",
        f"- checker 状态：**{summary['checker_status']}**"
        + (f"（{summary['checker_unavailable_reason']}）"
           if summary["checker_unavailable_reason"] else ""),
        "",
        "## 汇总",
        "",
        "| 指标 | 有约束（产品列） | 无约束（能力列） |",
        "|---|---|---|",
    ]
    cs = summary["structure_legal_constrained"]
    us = summary["structure_legal_unconstrained"]
    md.append(f"| 结构合法率 | {_pct(cs)} | {_pct(us)} |")
    md.append(f"| 语义正确率 | — | {summary['semantic_ok']['hit']}"
              f"/{summary['semantic_ok']['n']} = {summary['semantic_ok']['rate']:.2%} |")
    md.append(f"| 决策 token 密度（均值） | — | {summary['mean_decision_density']:.2%} |")
    md.append(f"| 控制 token 密度（均值） | — | {summary['mean_control_density']:.2%} |")
    md.append(f"| 生成 `<V:PASS>` 条数 | — | {summary['vpass_generated']} |")
    md.append(f"| 其中被记成通过 | — | **{summary['vpass_counted_as_pass']}** |")
    md.append(f"| 外部 checker 复核条数 | — | {summary['checker_checked']}/{summary['prompts']} |")
    md.append(f"| 重复退化条数 | — | {summary['degenerate']} |")
    md.append(f"| 空代码段条数 | — | {summary['empty_code']} |")
    md += ["", f"> {summary['semantic_note']}", "", "## 无约束逐条", ""]
    md += _md_table(samples.get("unconstrained", []))
    if samples.get("constrained"):
        md += ["", "## 有约束对照（产品列，不能当能力）", ""]
        md += _md_table(samples["constrained"])
    md += ["", "## 固定 prompt 集", ""]
    for p in prompts:
        if p.get("expected_stdout") is not None:
            md.append(f"- `{p['id']}`：{p['task']}"
                      f"（期望 stdout：{p['expected_stdout']!r}）")
        else:
            md.append(f"- `{p['id']}`：{p['task']}（无固定期望输出）")
    md_path = out / f"unconstrained_eval_{label}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def _pct(stat: Optional[Dict[str, Any]]) -> str:
    if not stat:
        return "—"
    return f"{stat['hit']}/{stat['n']} = {stat['rate']:.2%}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m lightprism.demo.eval_unconstrained",
        description="关掉结构约束裸生成 + 外部 checker 复核的评测口径（T-0558）")
    ap.add_argument("--ckpt", required=True, help="checkpoint 路径")
    ap.add_argument("--label", default="model", help="模型标签（决定产物文件名）")
    ap.add_argument("--out-dir", default="reports", help="产物目录")
    ap.add_argument("--tasks-file", default=None, help="自定义固定 prompt 集 JSON")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--min-repeat-run", type=int, default=6,
                    help="连续同 token 达到多少步判重复退化")
    ap.add_argument("--no-constrained-baseline", action="store_true",
                    help="不跑有约束对照列（省一半时间）")
    ap.add_argument("--no-mask-empty-slots", action="store_true",
                    help="连空槽 -inf 掩码也关掉（最极端裸生成）")
    ap.add_argument("--light-root", default=None,
                    help="light 仓根目录（含 cli/light.py）；默认取 $LIGHT_ROOT")
    ap.add_argument("--checker-timeout", type=float, default=120.0)
    ap.add_argument("--run-timeout", type=int, default=30)
    ap.add_argument("--no-checker", action="store_true",
                    help="不调外部 checker（语义列全部记未复核）")
    return ap


def _default_factory(ckpt: str, device: str) -> Callable[..., Any]:
    def factory(**kwargs: Any) -> Any:
        from .infer_demo import load_demo_generator
        return load_demo_generator(ckpt, device=device, **kwargs)
    return factory


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    prompts = load_prompts(args.tasks_file)
    cfg = EvalConfig(
        max_new_tokens=args.max_new_tokens,
        min_repeat_run=args.min_repeat_run,
        constrained_baseline=not args.no_constrained_baseline,
        mask_empty_slots=not args.no_mask_empty_slots,
        label=args.label,
    )
    light_root = args.light_root
    if light_root is None:
        import os
        light_root = os.environ.get("LIGHT_ROOT") or None
    checker = ExternalChecker(light_root, timeout=args.checker_timeout,
                              run_timeout=args.run_timeout,
                              enabled=not args.no_checker)

    print(f"[eval] 裸生成（constrain_structure=False），prompt {len(prompts)} 条，"
          f"max_new_tokens={cfg.max_new_tokens}")
    factory = _default_factory(args.ckpt, args.device)
    samples = run_eval(factory, prompts, cfg, checker)
    summary = summarize(samples, checker)

    meta = {
        "ckpt": str(Path(args.ckpt).expanduser()),
        "device": args.device,
        "checker_cmd": ("python -X utf8 -m cli.light ai check --json --no-corpus "
                        "--run --timeout N <file>；期望输出比对用 python -X utf8 "
                        "-m cli.light run <file>"),
        "checker_root": str(checker.light_root) if checker.light_root else "",
        "checker_enabled": checker.enabled,
        "python": sys.version.split()[0],
        "argv": list(sys.argv[1:] if argv is None else argv),
    }
    paths = write_artifacts(args.out_dir, args.label, cfg, meta=meta,
                            prompts=prompts, samples=samples, summary=summary)

    cs = summary["structure_legal_constrained"]
    us = summary["structure_legal_unconstrained"]
    print("\n===== 评测口径（固定 prompt 集，无约束主列） =====")
    print(f"结构合法率（有约束）：{_pct(cs)}")
    print(f"结构合法率（无约束）：{_pct(us)}")
    print(f"语义正确率：{summary['semantic_ok']['hit']}/{summary['semantic_ok']['n']}"
          f" = {summary['semantic_ok']['rate']:.2%}（{summary['semantic_note']}）")
    print(f"决策 token 密度：{summary['mean_decision_density']:.2%}"
          f"（控制 token 密度 {summary['mean_control_density']:.2%}）")
    print(f"生成 <V:PASS> 条数：{summary['vpass_generated']}"
          f"（被记成通过：{summary['vpass_counted_as_pass']}）")
    print(f"外部 checker 复核：{summary['checker_checked']}/{summary['prompts']}"
          f"（{summary['checker_status']}）")
    print(f"重复退化：{summary['degenerate']}；空代码段：{summary['empty_code']}")
    print(f"\n产物：{paths['json']}\n      {paths['markdown']}")
    if summary["checker_status"] != "ok":
        print("[注意] 语义未复核：checker 不可用或不完整，本次语义正确率不能当作模型能力。")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
