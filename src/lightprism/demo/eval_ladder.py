# -*- coding: utf-8 -*-
"""T-0578：四级评测阶梯（L0~L3）+ 参考解体检 + ckpt×level 评测矩阵。

设计要点
--------
1. **先证明题可做**：每题都带 ``reference``（光明参考解）与 ``expect``（期望 stdout）。
   ``--ref-check`` 把参考解交给真 checker（``light ai check --json --run``）跑一遍，
   要求 100% 通过且 stdout 与 ``expect`` 逐字一致；只要有一条不一致，rc=1。
   ``expect`` 本身来自独立的 Python 参考实现（见题集的 ``source`` 字段），不是
   拿光明自己的输出回填，避免循环论证。
2. **四级各判各的**：L0 只看结构（能否解析、跑通），L1/L2/L3 判语义
   （stdout 与 expect 一致）。口径分列上报，不合并。
3. **盲 PASS 单列**：模型自己吐 ``<V:PASS>`` 但语义不通过的条数，不算通过。
4. **控制密度**：决策 token / 总 token（与 ``eval_unconstrained`` 同口径）。
5. **污染指纹**：每题 ``ast_hash`` + ``ngrams5``，供 T-0577 训练池反查。
6. **矩阵**：ckpt × level，贪心 + 3 个采样 seed，给 Wilson 95% 区间。

CPU-only 时推理慢，``--limit`` / ``--levels`` 可缩样本；报告里必须写明真实跑过的规模。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "load_tasks",
    "load_all",
    "wilson_interval",
    "ref_check",
    "evaluate_samples",
    "run_matrix",
    "build_arg_parser",
    "main",
]

LEVELS = ("L0", "L1", "L2", "L3")
LEVEL_DESC = {
    "L0": "单函数 4~8 行，只判结构",
    "L1": "15~30 行，判语义",
    "L2": "40~80 行多函数，判语义",
    "L3": "六类真实任务，判语义",
}
DEFAULT_TASKS = Path(__file__).resolve().parents[3] / "data" / "eval" / "ladder"


# ---------------------------------------------------------------------------
# 题集
# ---------------------------------------------------------------------------
def load_tasks(tasks_dir: str | Path) -> List[Dict[str, Any]]:
    """读 ``L*.json``，按 level 拼接；缺文件直接报错（不许静默少层）。"""
    root = Path(tasks_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"题集目录不存在: {root}")
    tasks: List[Dict[str, Any]] = []
    for level in LEVELS:
        path = root / f"{level}.json"
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {level} 题集: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{path} 不是非空列表")
        for item in raw:
            task = dict(item)
            task.setdefault("level", level)
            task["level"] = level
            for key in ("id", "prompt", "reference", "expect"):
                if not str(task.get(key) or "").strip():
                    raise ValueError(f"{path} 里 {task.get('id')!r} 缺字段 {key}")
            tasks.append(task)
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"题 id 重复: {dup[:5]}")
    return tasks


def load_all(tasks_dir: str | Path = DEFAULT_TASKS) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {lv: [] for lv in LEVELS}
    for task in load_tasks(tasks_dir):
        out[task["level"]].append(task)
    return out


def wilson_interval(k: int, n: int, z: float = 1.96) -> Dict[str, float]:
    """Wilson 95% 区间；n=0 返回全 0，不抛异常。"""
    if n <= 0:
        return {"low": 0.0, "high": 0.0, "p": 0.0}
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return {"low": max(0.0, center - half), "high": min(1.0, center + half), "p": p}


# ---------------------------------------------------------------------------
# 参考解体检查
# ---------------------------------------------------------------------------
def _norm_stdout(text: str | None) -> str:
    import re

    if text is None:
        return ""
    lines = [re.sub(r"\s+", " ", ln).strip()
             for ln in str(text).replace("\r\n", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln)


def _load_light_stack(light_root: str | Path):
    """把 light 仓的两个编译层挂进 ``sys.path`` 并返回 (parser, generator)。

    走的是同一套 ``LightParser`` + ``PythonCodeGenerator``，只是省掉 CLI 冷启动；
    ``--ref-check-mode external`` 才走 ``light ai check`` 子进程。
    """
    root = Path(light_root)
    for p in (root, root / "src", root / "antlrparser"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from light_parser_v3 import LightParser  # type: ignore
    from code_generator import PythonCodeGenerator  # type: ignore

    return LightParser(), PythonCodeGenerator()


class InProcChecker:
    """进程内参考解执行器：解析 → 生成 Python → exec，抓 stdout。

    接口与 :class:`ExternalChecker` 对齐（``check(source) -> dict``），
    这样 ``ref_check`` 不必关心到底是子进程还是进程内。
    """

    def __init__(self, light_root: str | Path, *, timeout: float = 20.0) -> None:
        self.light_root = Path(light_root)
        self.timeout = timeout
        self._stack = None
        self.checks = 0
        #: ``redirect_stdout`` 改的是进程级 stdout，多线程会串台，必须串行跑
        self.serial = True

    def available(self) -> bool:
        try:
            self._stack = self._stack or _load_light_stack(self.light_root)
        except Exception as exc:  # noqa: BLE001
            self._error = f"light 编译层不可用: {exc}"
            return False
        return True

    def check(self, source: str) -> Dict[str, Any]:
        import io
        from contextlib import redirect_stdout

        if not self.available():
            return {"check_pass": False, "stdout": None, "error": getattr(self, "_error", "")}
        self.checks += 1
        parser, generator = self._stack
        buf = io.StringIO()
        try:
            module = parser.parse(source)
            code = generator.generate(module)
            with redirect_stdout(buf):
                exec(compile(code, "<ref>", "exec"), {"__name__": "__main__"})
        except Exception as exc:  # noqa: BLE001 - 参考解跑挂就是失败，不吞
            return {"check_pass": False, "stdout": None,
                    "error": f"{type(exc).__name__}: {exc}"[:200]}
        return {"check_pass": True, "stdout": buf.getvalue(), "error": ""}


def ref_check(tasks: Sequence[Dict[str, Any]], checker: Any, *,
              limit: Optional[int] = None, verbose: bool = False,
              workers: int = 4) -> Dict[str, Any]:
    """逐题跑参考解，返回汇总 + 明细。

    ``checker`` 需有 ``.check(source) -> {check_pass, stdout, error}``，
    可以是 :class:`InProcChecker`（默认，秒级）或
    :class:`lightprism.demo.eval_unconstrained.ExternalChecker`（``light ai check``
    子进程，单条十来秒，用线程池并行）。
    """
    items = list(tasks)[:limit] if limit else list(tasks)
    if getattr(checker, "serial", False):
        # 进程内执行器共享 parser/generator 并且要劫持全局 stdout，只能串行
        workers = 1
    t0 = time.time()

    def _one(idx_task):
        idx, task = idx_task
        # 单条 `light ai check` 要冷启解释器，机器忙时会偶发非零退出；失败重试一次，
        # 只有连着两次不成才判失败（避免基础设施抖动污染「参考解 100%」的结论）。
        for attempt in range(2):
            res = checker.check(task["reference"])
            ok = bool(res.get("check_pass"))
            stdout = res.get("stdout")
            match = ok and _norm_stdout(stdout) == _norm_stdout(task["expect"])
            if match:
                break
        row = {
            "id": task["id"],
            "level": task["level"],
            "category": task.get("category", ""),
            "check_pass": ok,
            "stdout_match": bool(match),
            "error": res.get("error", ""),
            "ok": bool(match),
        }
        if verbose or not match:
            print(f"[{idx}/{len(items)}] {task['id']} ok={match} "
                  f"check={ok} err={res.get('error', '')[:120]}", flush=True)
        return idx, row

    rows: List[Dict[str, Any]] = []
    if workers and workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            for idx, row in pool.map(_one, list(enumerate(items, 1))):
                rows.append(row)
                if idx % 20 == 0:
                    print(f"  …ref-check {idx}/{len(items)} "
                          f"({time.time() - t0:.0f}s)", flush=True)
    else:
        for pair in enumerate(items, 1):
            rows.append(_one(pair)[1])
    total = len(rows)
    passed = sum(1 for r in rows if r["ok"])
    by_level: Dict[str, Dict[str, Any]] = {}
    for lv in LEVELS:
        sel = [r for r in rows if r["level"] == lv]
        if not sel:
            continue
        k = sum(1 for r in sel if r["ok"])
        by_level[lv] = {"pass": k, "n": len(sel), "rate": k / len(sel)}
    return {
        "mode": "ref-check",
        "samples": total,
        "pass": passed,
        "rate": (passed / total) if total else 0.0,
        "by_level": by_level,
        "failures": [r for r in rows if not r["ok"]][:20],
        "elapsed_s": round(time.time() - t0, 1),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 生成侧评测
# ---------------------------------------------------------------------------
@dataclass
class EvalOptions:
    max_new_tokens: int = 160
    temperature: float = 0.0
    top_k: int = 0
    limit_per_level: Optional[int] = None
    levels: Sequence[str] = LEVELS
    constrain_structure: bool = True


def _kinds_of(generator: Any, ids: Sequence[int]) -> List[str]:
    """把 id 序列映射成 kind（structure/decision/validation/text）。"""
    layout = getattr(generator, "tokenizer", None)
    layout = getattr(layout, "layout", None)
    out = []
    for tid in ids:
        try:
            out.append(layout.kind_of(int(tid)))
        except Exception:  # noqa: BLE001 - 非控制 token 当成 text
            out.append("text")
    return out


def _control_density(kinds: Sequence[str]) -> Dict[str, Any]:
    total = len(kinds)
    decision = sum(1 for k in kinds if k == "decision")
    control = sum(1 for k in kinds if k in ("decision", "structure", "validation"))
    return {
        "total_tokens": total,
        "decision_tokens": decision,
        "control_tokens": control,
        "decision_density": (decision / total) if total else 0.0,
        "control_density": (control / total) if total else 0.0,
    }


def _code_of(text: str) -> str:
    from .eval_unconstrained import extract_code

    return extract_code(text)


def evaluate_samples(generator: Any, tasks: Sequence[Dict[str, Any]],
                     checker: Any, opts: EvalOptions, *,
                     seed: Optional[int] = None,
                     progress_every: int = 10) -> Dict[str, Any]:
    """跑一批题：生成 → 取代码 → checker → 比 stdout，逐条落明细。

    L0 只判结构（能解析并跑通），L1~L3 判语义（stdout 与 expect 一致）。
    """
    import torch

    if seed is not None:
        torch.manual_seed(seed)
    try:
        generator.core.cfg.temperature = float(opts.temperature)
        generator.core.cfg.top_k = int(opts.top_k)
    except Exception:  # noqa: BLE001
        pass

    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, task in enumerate(tasks, 1):
        gen = generator.generate(task["prompt"], max_new_tokens=opts.max_new_tokens)
        text = str(gen.get("text") or "")
        kinds = _kinds_of(generator, gen.get("ids") or [])
        code = _code_of(text)
        check = {"check_pass": False, "stdout": None, "error": "empty_code"}
        if code:
            check = checker.check(code)
        empty = not code.strip()
        struct_ok = bool(check.get("check_pass"))
        sem_ok = struct_ok and _norm_stdout(check.get("stdout")) == _norm_stdout(task["expect"])
        rows.append({
            "id": task["id"],
            "level": task["level"],
            "category": task.get("category", ""),
            "generated_tokens": int(gen.get("generated_tokens") or 0),
            "truncated": bool(gen.get("truncated")),
            "structure_ok": bool(gen.get("structure_ok")),
            "empty_code": bool(empty),
            "check_pass": bool(struct_ok),
            "stdout_match": bool(sem_ok),
            "blind_pass": bool("<V:PASS>" in text and not sem_ok),
            "density": _control_density(kinds),
            "text_head": text[:200],
            "code_head": code[:200],
            "error": check.get("error", ""),
        })
        if progress_every and i % progress_every == 0:
            print(f"  …{i}/{len(tasks)} elapsed={time.time() - t0:.0f}s", flush=True)
    return {"rows": rows, "elapsed_s": round(time.time() - t0, 2), "seed": seed,
            "temperature": opts.temperature}


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """按 level 汇总：结构率、语义率、空代码、截断、控制密度、盲 PASS、分类别。"""
    out: Dict[str, Any] = {}

    def _stat(sel: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(sel)
        sem = sum(1 for r in sel if r["stdout_match"])
        struct = sum(1 for r in sel if r["check_pass"])
        dens = [r["density"]["decision_density"] for r in sel]
        ctrl = [r["density"]["control_density"] for r in sel]
        cats: Dict[str, Dict[str, Any]] = {}
        for r in sel:
            c = cats.setdefault(r["category"] or "未分类", {"n": 0, "pass": 0})
            c["n"] += 1
            c["pass"] += 1 if r["stdout_match"] else 0
        return {
            "n": n,
            "structure": struct,
            "structure_rate": (struct / n) if n else 0.0,
            "semantic": sem,
            "semantic_rate": (sem / n) if n else 0.0,
            "semantic_wilson95": wilson_interval(sem, n),
            "empty_code": sum(1 for r in sel if r["empty_code"]),
            "empty_code_rate": (sum(1 for r in sel if r["empty_code"]) / n) if n else 0.0,
            "truncated": sum(1 for r in sel if r["truncated"]),
            "blind_pass": sum(1 for r in sel if r["blind_pass"]),
            "decision_density_mean": (sum(dens) / n) if n else 0.0,
            "control_density_mean": (sum(ctrl) / n) if n else 0.0,
            "categories": cats,
        }

    for lv in LEVELS:
        sel = [r for r in rows if r["level"] == lv]
        if sel:
            out[lv] = _stat(sel)
    out["ALL"] = _stat(list(rows))
    return out


def run_matrix(ckpts: Sequence[str], tasks: Sequence[Dict[str, Any]], checker: Any,
               opts: EvalOptions, *, seeds: Sequence[int] = (), out_dir: Optional[Path] = None,
               tag: str = "") -> Dict[str, Any]:
    """ckpt × level 矩阵：每个 ckpt 先贪心，再按 ``seeds`` 采样。"""
    from .infer_demo import load_demo_generator

    report: Dict[str, Any] = {"options": vars(opts), "blocks": []}
    for ckpt in ckpts:
        # 权重文件都叫 model.pt，用目录名（300m_2000 / 300m_ab_a …）区分
        name = Path(ckpt).parent.name if Path(ckpt).name == "model.pt" else Path(ckpt).name
        print(f"[ckpt] 加载 {ckpt}", flush=True)
        t0 = time.time()
        generator = load_demo_generator(
            ckpt, max_new_tokens=opts.max_new_tokens,
            constrain_structure=opts.constrain_structure)
        load_s = round(time.time() - t0, 1)
        print(f"[ckpt] 就绪 {load_s}s", flush=True)
        runs = [("greedy", None, 0.0)]
        runs += [(f"seed{s}", int(s), 0.7) for s in seeds]
        for label, seed, temp in runs:
            run_opts = EvalOptions(**{**vars(opts), "temperature": temp})
            res = evaluate_samples(generator, tasks, checker, run_opts, seed=seed)
            summary = summarize_rows(res["rows"])
            block = {
                "ckpt": str(ckpt),
                "ckpt_name": name,
                "run": label,
                "seed": seed,
                "temperature": temp,
                "load_s": load_s,
                "elapsed_s": res["elapsed_s"],
                "summary": summary,
                "rows": res["rows"],
            }
            report["blocks"].append(block)
            allp = summary["ALL"]
            print(f"[{name} {label}] sem={allp['semantic']}/{allp['n']} "
                  f"({allp['semantic_rate']:.1%}) struct={allp['structure_rate']:.1%} "
                  f"empty={allp['empty_code']} {res['elapsed_s']}s", flush=True)
            if out_dir:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"matrix_{name}_{label}{tag}.json").write_text(
                    json.dumps(block, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def fingerprint_dump(tasks: Sequence[Dict[str, Any]], path: str | Path) -> Path:
    """导出污染指纹（ast_hash + ngrams5），供 T-0577 训练池反查。"""
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(tasks),
        "items": [{
            "id": t["id"], "level": t["level"], "category": t.get("category", ""),
            "ast_hash": t.get("ast_hash", ""), "ngrams5": t.get("ngrams5", []),
        } for t in tasks],
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 连续性集（旧 36 条）
# ---------------------------------------------------------------------------
def load_continuity(path: str | Path) -> List[Dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("tasks") or raw.get("prompts") or []
    out = []
    for item in raw:
        out.append({
            "id": str(item.get("id")),
            "level": "CONT",
            "category": str(item.get("category") or item.get("covers") or ""),
            "prompt": str(item.get("prompt") or item.get("task") or ""),
            "expect": str(item.get("expected_stdout") or item.get("expect") or ""),
            "reference": str(item.get("reference") or ""),
        })
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="T-0578 四级评测阶梯")
    p.add_argument("--tasks", default=str(DEFAULT_TASKS), help="题集目录（含 L0~L3.json）")
    p.add_argument("--ref-check", action="store_true", help="参考解体检查（必须 100%）")
    p.add_argument("--ref-check-mode", choices=["inproc", "external"], default="inproc",
                   help="inproc=进程内跑参考解（默认，秒级）；external=light ai check 子进程")
    p.add_argument("--external-sample", type=int, default=0,
                   help="在 inproc 体检之外，再抽 N 条走 light ai check 复核")
    p.add_argument("--light-root", default="", help="light 仓根目录（checker 用）")
    p.add_argument("--limit", type=int, default=0, help="参考解体检查只跑前 N 条")
    p.add_argument("--workers", type=int, default=4, help="参考解体检查并行度")
    p.add_argument("--fingerprints-out", default="", help="导出污染指纹 json")
    p.add_argument("--ckpt", action="append", default=[], help="checkpoint，可重复")
    p.add_argument("--out", default="", help="矩阵结果输出目录")
    p.add_argument("--levels", default=",".join(LEVELS))
    p.add_argument("--limit-per-level", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--seeds", default="1,2,3", help="采样复跑 seed；空串=只跑贪心")
    p.add_argument("--matrix", action="store_true", help="跑 ckpt × level 评测矩阵")
    p.add_argument("--continuity", default="", help="旧 36 条连续性集 json")
    p.add_argument("--baseline", default="", help="T-0568 基线结果 json（对比用）")
    p.add_argument("--json", default="", help="把整体结果写到这个 json")
    return p


def _light_root(args: argparse.Namespace) -> str:
    if args.light_root:
        return args.light_root
    # 先看本 worktree，再回落到主仓的 light-merge（worktree 里通常没有它的副本）
    candidate = Path(args.tasks).resolve().parents[2] / "light-merge"
    fallback = Path(args.tasks).resolve().parents[5] / "light-merge"
    return str(candidate if (candidate / "cli" / "light.py").is_file() else fallback)


def _checker(args: argparse.Namespace, mode: Optional[str] = None) -> Any:
    mode = mode or getattr(args, "ref_check_mode", "inproc")
    root = _light_root(args)
    if mode == "external":
        from .eval_unconstrained import ExternalChecker

        return ExternalChecker(root)
    return InProcChecker(root)


def _stratified(tasks: Sequence[Dict[str, Any]], total: int) -> List[Dict[str, Any]]:
    """按层均匀抽 ``total`` 条（层内取前若干条，顺序稳定可复跑）。"""
    per = max(1, total // len(LEVELS))
    picked: List[Dict[str, Any]] = []
    for lv in LEVELS:
        picked.extend([t for t in tasks if t["level"] == lv][:per])
    return picked


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    tasks = load_tasks(args.tasks)
    by_level = {lv: [t for t in tasks if t["level"] == lv] for lv in LEVELS}
    print("题集：" + ", ".join(f"{lv}={len(by_level[lv])}" for lv in LEVELS) +
          f"，合计 {len(tasks)}")

    payload: Dict[str, Any] = {"tasks": {lv: len(by_level[lv]) for lv in LEVELS}}

    if args.fingerprints_out:
        p = fingerprint_dump(tasks, args.fingerprints_out)
        print(f"指纹已写入 {p}")
        payload["fingerprints"] = str(p)

    rc = 0
    if args.ref_check:
        checker = _checker(args)
        if not checker.available():
            print(f"[error] checker 不可用：{getattr(checker, 'unavailable_reason', '')}")
            return 2
        res = ref_check(tasks, checker, limit=args.limit or None, workers=args.workers)
        print(f"参考解体检查：{res['pass']}/{res['samples']} 通过 "
              f"（{res['rate']:.1%}，{res['elapsed_s']}s）")
        for lv, s in res["by_level"].items():
            print(f"  {lv}: {s['pass']}/{s['n']}")
        payload["ref_check"] = {k: v for k, v in res.items() if k != "rows"}
        if res["rate"] < 1.0:
            rc = 1

        if args.external_sample:
            ext = _checker(args, mode="external")
            if not ext.available():
                print(f"[error] 外部 checker 不可用：{getattr(ext, 'unavailable_reason', '')}")
                return 2
            sample = _stratified(tasks, args.external_sample)
            ext_res = ref_check(sample, ext, workers=args.workers)
            print(f"外部复核（light ai check）：{ext_res['pass']}/{ext_res['samples']} "
                  f"（{ext_res['rate']:.1%}，{ext_res['elapsed_s']}s）")
            payload["ref_check_external"] = {k: v for k, v in ext_res.items() if k != "rows"}
            if ext_res["rate"] < 1.0:
                rc = 1

    if args.continuity:
        cont = load_continuity(args.continuity)
        print(f"连续性集：{len(cont)} 条")
        payload["continuity_count"] = len(cont)
        if args.ckpt:
            from .infer_demo import load_demo_generator

            checker = _checker(args)
            opts = EvalOptions(max_new_tokens=args.max_new_tokens)
            for ckpt in args.ckpt:
                # 连续性对照必须和 T-0568 同口径：裸生成（不接状态机）+ max-new-tokens=160
                gen = load_demo_generator(ckpt, max_new_tokens=opts.max_new_tokens,
                                          constrain_structure=False)
                res = evaluate_samples(gen, cont, checker, opts, seed=None)
                summary = summarize_rows(res["rows"])
                payload.setdefault("continuity", {})[Path(ckpt).name] = summary["ALL"]
                payload.setdefault("continuity_rows", {})[Path(ckpt).name] = res["rows"]
                print(f"[{Path(ckpt).name}] 旧 36 条语义通过 "
                      f"{summary['ALL']['semantic']}/{summary['ALL']['n']} "
                      f"（{summary['ALL']['semantic_rate']:.1%}）")
                if args.baseline and Path(args.baseline).is_file():
                    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
                    payload["continuity_baseline"] = base

    if args.ckpt and args.matrix:
        sel: List[Dict[str, Any]] = []
        for lv in [s for s in args.levels.split(",") if s]:
            part = by_level.get(lv, [])
            if args.limit_per_level:
                part = part[:args.limit_per_level]
            sel.extend(part)
        checker = _checker(args)
        if not checker.available():
            print(f"[error] checker 不可用：{getattr(checker, 'unavailable_reason', '')}")
            return 2
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        opts = EvalOptions(max_new_tokens=args.max_new_tokens,
                           limit_per_level=args.limit_per_level or None,
                           levels=tuple(args.levels.split(",")))
        out_dir = Path(args.out) if args.out else None
        report = run_matrix(args.ckpt, sel, checker, opts, seeds=seeds, out_dir=out_dir)
        payload["matrix"] = [
            {k: v for k, v in blk.items() if k != "rows"} for blk in report["blocks"]
        ]
        if out_dir:
            (out_dir / "matrix_full.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"结果已写入 {p}")
    return rc


if __name__ == "__main__":
    sys.exit(main())



