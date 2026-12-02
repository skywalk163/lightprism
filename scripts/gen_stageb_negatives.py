# -*- coding: utf-8 -*-
"""T-0614：给 Stage B 生成带真证据的 FAIL 负例。

池子里几乎没有失败样本（Stage B 0 条、v2 0 条、decisions 28 条、err_tasks 25 条），
而 T-0576 的红线要求 FAIL ≥30%。本脚本对现有 Light 代码做**确定性故障注入**，
逐条跑 ``light ai check --json --no-corpus`` 取证，只收真实失败：

* 每条 FAIL 必须带 ``diagnostics[].code`` 与原始 message；
* ``L0000``（BOM/编码类）不算有效失败，直接丢；
* 按（诊断码 + 代码骨架）去重，单源最多 ``--max-per-source`` 条；
* 与评测集做 5-gram 重合检查，命中即弃；
* 输出可直接喂给 ``build_stageb_ablation.py --negatives``。

用法::

    python scripts/gen_stageb_negatives.py \
        --source data/unified/translation_tasks.jsonl \
        --out lightprism_runs/stageb_ablation/negatives.jsonl \
        --target 2000 --jobs 8 --light-root ../light-merge

    python scripts/gen_stageb_negatives.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

MUTATIONS = (
    "delete_line",
    "bump_number",
    "drop_bracket",
    "drop_quote",
    "drop_colon",
    "undefined_call",
    "bad_index",
    "swap_operator",
)

#: 编码/BOM 类诊断不算有效失败。
IGNORED_CODES = {"L0000"}

_NUM_RE = re.compile(r"(?<![\w.])(\d+)(?![\w.])")
_OP_SWAPS = (("加", "减"), ("减", "加"), ("且", "或"), ("或", "且"))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sources_from_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """从 Stage B / translation 行里取 Light 代码，按代码去重。"""
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        code = str(row.get("light") or row.get("code") or "").strip()
        if not code:
            continue
        key = hashlib.sha256(code.encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "instruction": str(row.get("instruction") or row.get("task") or "").strip(),
            "light": code,
            "source": str(row.get("source") or ""),
            "category": str(row.get("category") or ""),
            "sha256": str(row.get("sha256") or key),
        })
    return out


def mutate(code: str, kind: str, rng: random.Random) -> Optional[str]:
    """返回注入故障后的代码；无法注入时返回 None。"""
    lines = code.splitlines()
    body = [ln for ln in lines if ln.strip()]
    if kind == "delete_line":
        if len(body) < 2:
            return None
        idx = rng.randrange(1, len(body))
        keep = list(lines)
        target = body[idx]
        for i, ln in enumerate(keep):
            if ln == target:
                del keep[i]
                break
        return "\n".join(keep) + "\n"
    if kind == "bump_number":
        m = _NUM_RE.search(code)
        if not m:
            return None
        n = int(m.group(1))
        return code[: m.start()] + str(n + 1) + code[m.end():]
    if kind == "drop_bracket":
        positions = [i for i, ch in enumerate(code) if ch in ")]}"]
        if not positions:
            return None
        i = rng.choice(positions[:3])
        return code[:i] + code[i + 1:]
    if kind == "drop_quote":
        positions = [i for i, ch in enumerate(code) if ch in "\"'"]
        if not positions:
            return None
        i = rng.choice(positions[:3])
        return code[:i] + code[i + 1:]
    if kind == "drop_colon":
        for token in (":", "："):
            if token in code:
                return code.replace(token, "", 1)
        return None
    if kind == "undefined_call":
        return code.rstrip() + "\n打印 未定义函数甲(1)\n"
    if kind == "undefined_var":
        return code.rstrip() + "\n打印 未定义变量甲\n"
    if kind == "bad_index":
        return code.rstrip() + "\n设 越界甲 为 [1]\n打印(越界甲[99])\n"
    if kind == "swap_operator":
        for old, new in _OP_SWAPS:
            if old in code:
                return code.replace(old, new, 1)
        return None
    return None


def skeleton(code: str) -> str:
    """代码骨架：数字归一、空白压缩，用于同构去重。"""
    norm = _NUM_RE.sub("N", code)
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def parse_checker_output(stdout: str) -> Optional[Dict[str, Any]]:
    """取最后一条合法 JSON（CLI 可能先打进度行）。"""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def real_checker(light_root: Path, timeout: int = 25, run: bool = True) -> Callable[[str], Dict[str, Any]]:
    """返回一个用真实 ``light ai check`` 取证的 runner。

    ``run=True`` 时带 ``--run``，能取到运行时诊断（如 L3001 索引越界）；
    运行超时的候选会返回 ``L0000``，由调用方当无效失败丢弃。
    """
    def run_code(code: str) -> Dict[str, Any]:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".light", delete=False, encoding="utf-8")
        try:
            tmp.write(code.rstrip("\n") + "\n")
            tmp.close()
            cmd = [sys.executable, "-m", "cli.light", "ai", "check", "--json",
                   "--no-corpus"]
            if run:
                cmd.append("--run")
            cmd += ["--timeout", str(timeout), tmp.name]
            proc = subprocess.run(
                cmd, cwd=str(light_root), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout + 30,
            )
            payload = parse_checker_output(proc.stdout)
            if payload is None:
                return {"ok": False, "error": "no_json", "diagnostics": []}
            return payload
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return run_code


def load_eval_grams(eval_dir: Path, n: int = 5) -> set[str]:
    grams: set[str] = set()
    if not eval_dir.is_dir():
        return grams
    for path in sorted(eval_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else data.get("tasks") or []
        for item in items:
            for key in ("prompt", "reference", "task"):
                text = str(item.get(key) or "")
                for i in range(0, max(0, len(text) - n + 1)):
                    grams.add(text[i:i + n])
    return grams


def contaminated(code: str, grams: set[str], n: int = 5,
                 threshold: float = 0.5, min_hits: int = 8) -> bool:
    if not grams:
        return False
    hits = 0
    total = 0
    for i in range(0, max(0, len(code) - n + 1)):
        total += 1
        if code[i:i + n] in grams:
            hits += 1
    if total == 0:
        return False
    return hits >= min_hits and hits / total >= threshold


def generate(sources: Sequence[Dict[str, Any]], runner: Callable[[str], Dict[str, Any]],
             *, target: int, jobs: int = 4, seed: int = 20261202,
             max_per_source: int = 5, eval_grams: Optional[set[str]] = None,
             progress_every: int = 200) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """对每个源按 MUTATIONS 顺序注入，真跑 checker，收有效失败。"""
    rng = random.Random(seed)
    candidates: List[Tuple[Dict[str, Any], str, str]] = []
    for src in sources:
        for kind in MUTATIONS:
            mutated = mutate(src["light"], kind, rng)
            if mutated:
                candidates.append((src, kind, mutated))
    rng.shuffle(candidates)

    accepted: List[Dict[str, Any]] = []
    seen_skeleton: set[str] = set()
    per_source: Dict[str, int] = {}
    stats = {"candidates": len(candidates), "checked": 0, "rejected": {}, "accepted": 0}

    def reject(reason: str) -> None:
        stats["rejected"][reason] = stats["rejected"].get(reason, 0) + 1

    def work(item: Tuple[Dict[str, Any], str, str]):
        src, kind, code = item
        payload = runner(code)
        return src, kind, code, payload

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = [pool.submit(work, item) for item in candidates]
        for fut in as_completed(futures):
            if len(accepted) >= target:
                for f in futures:
                    f.cancel()
                break
            src, kind, code, payload = fut.result()
            stats["checked"] += 1
            if stats["checked"] % progress_every == 0:
                print(f"[gen] checked={stats['checked']} accepted={len(accepted)}", flush=True)
            if payload.get("ok") is not False:
                reject("checker_ok")
                continue
            diags = payload.get("diagnostics") or []
            codes = [str(d.get("code") or "") for d in diags if isinstance(d, dict)]
            codes = [c for c in codes if c and c not in IGNORED_CODES]
            if not codes:
                reject("no_valid_code")
                continue
            if eval_grams and contaminated(code, eval_grams):
                reject("eval_contamination")
                continue
            key = skeleton(code)
            if key in seen_skeleton:
                reject("duplicate_skeleton")
                continue
            sid = src.get("sha256") or hashlib.sha256(src["light"].encode("utf-8")).hexdigest()
            if per_source.get(sid, 0) >= max_per_source:
                reject("source_cap")
                continue
            seen_skeleton.add(key)
            per_source[sid] = per_source.get(sid, 0) + 1
            msg = str(diags[0].get("message") or "")
            accepted.append({
                "kind": "light",
                "instruction": src.get("instruction") or "修复下面这段光明代码里的错误",
                "light": code,
                "verdict": "FAIL",
                "diagnostic_code": codes[0],
                "diagnostic_message": msg,
                "source": f"mutation:{kind}",
                "source_id": sid,
                "category": src.get("category") or "",
                "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                "evidence": f"{codes[0]}:{msg}"[:300],
            })

    stats["accepted"] = len(accepted)
    stats["sources"] = len(sources)
    stats["by_code"] = _count(accepted, "diagnostic_code")
    stats["by_mutation"] = _count(accepted, "source")
    stats["target_reached"] = len(accepted) >= target
    return accepted, stats


def _count(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for row in rows:
        k = str(row.get(key) or "")
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------------------
# 自检：fake checker，不依赖 light 仓与集群
# ---------------------------------------------------------------------------
def _selftest() -> int:
    prog = "设 甲 为 1\n设 乙 为 2\n打印 甲 加 乙\n"
    sources = [
        {"instruction": "累加", "light": prog, "sha256": "s0"},
        {"instruction": "取列表元素", "light": "设 甲 为 [1, 2]\n打印(甲[0])\n", "sha256": "s1"},
        {"instruction": "条件分支", "light": "设 甲 为 3\n若 甲 大于 2:\n打印 甲\n", "sha256": "s2"},
        {"instruction": "字符串", "light": "设 名 为 '小明'\n打印 名\n", "sha256": "s3"},
    ]

    def fake(code: str) -> Dict[str, Any]:
        if "未定义变量甲" in code:
            return {"ok": False, "diagnostics": [{"code": "L2001", "message": "未定义标识符"}]}
        if "越界甲" in code:
            return {"ok": False, "diagnostics": [{"code": "L3001", "message": "列表索引越界"}]}
        return {"ok": False, "diagnostics": [{"code": "L1001", "message": "语法错误"}]}

    rows, stats = generate(sources, fake, target=6, jobs=4, max_per_source=2)
    assert len(rows) == 6, (len(rows), stats)
    assert all(r["verdict"] == "FAIL" and r["diagnostic_code"] for r in rows)
    assert all(r["diagnostic_code"] != "L0000" for r in rows)
    assert len({r["sha256"] for r in rows}) == len(rows), "负例不许重复"
    assert stats["by_code"], stats

    # 单源封顶
    per: Dict[str, int] = {}
    for r in rows:
        per[r["source_id"]] = per.get(r["source_id"], 0) + 1
    assert all(v <= 2 for v in per.values()), per

    # L0000 不算有效失败
    rows2, _ = generate(sources, lambda code: {"ok": False, "diagnostics": [{"code": "L0000"}]},
                        target=3, jobs=2)
    assert rows2 == []
    print("selftest OK：注入/真证据/去重/单源封顶/L0000 过滤")
    return 0


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-0614 Stage B FAIL 负例生成")
    ap.add_argument("--source", type=Path, help="含 light 代码的 jsonl")
    ap.add_argument("--out", type=Path, help="输出 negatives.jsonl")
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-per-source", type=int, default=5)
    ap.add_argument("--light-root", type=Path, default=None)
    ap.add_argument("--eval-dir", type=Path, default=None)
    ap.add_argument("--timeout", type=int, default=8, help="单条 checker 超时秒数")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--no-run", action="store_true", help="只做语法检查（默认带 --run 取运行时诊断）")
    ap.add_argument("--max-sources", type=int, default=0,
                    help=">0 时只取前 N 个源（小样验证用）")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.source or not args.out:
        ap.error("需要 --source 与 --out（或 --selftest）")
    if args.light_root is None:
        ap.error("需要 --light-root（light 仓根目录，含 cli.light）")

    sources = sources_from_rows(read_jsonl(args.source))
    if args.max_sources > 0:
        sources = sources[: args.max_sources]
    if not sources:
        print("REFUSED: 源数据里没有 light 代码", file=sys.stderr)
        return 2
    grams = load_eval_grams(args.eval_dir) if args.eval_dir else set()
    rows, stats = generate(sources, real_checker(args.light_root, timeout=args.timeout,
                                                 run=not args.no_run),
                           target=args.target,
                           jobs=args.jobs, seed=args.seed,
                           max_per_source=args.max_per_source, eval_grams=grams)
    write_jsonl(args.out, rows)
    audit = args.out.with_suffix(".audit.json")
    audit.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0 if rows else 3


if __name__ == "__main__":
    raise SystemExit(main())