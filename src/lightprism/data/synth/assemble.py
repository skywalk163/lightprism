"""五路来源 → 最终数据集：流式验证、去重、家族上限、评测隔离、清单。"""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .build import (
    GENERATORS,
    TOKEN_BUDGET,
    _collect_tasks,
    _family_of,
    _task_text,
    collect_light_source,
)
from .generate import CATEGORIES, FAMILY_CAP, SOURCES
from .manifest import (
    cap_families,
    category_stats,
    dedupe,
    eval_overlap,
    five_grams,
    load_jsonl,
    sha256_file,
    write_jsonl,
)
from .model import canonical_hash, skeleton_hash


def _to_row(item: Dict[str, Any]) -> Dict[str, Any]:
    """验证结果 → 落盘行（统一 ``code`` / ``expected_stdout`` / ``chars``）。"""
    ev = item.get("evidence") or {}
    row = {
        "sample_id": "",
        "source": item["source"],
        "category": item["category"],
        "family": item["family"],
        "task": item["task"],
        "code": item["light"],
        "language": "light",
        "expected_stdout": str(ev.get("stdout") or "")[:4000],
        "evidence": {"ok": bool(ev.get("ok")), "rc": int(ev.get("rc", 1)),
                     "stage": ev.get("stage", ""), "error": ev.get("error", ""),
                     "ms": int(ev.get("ms", 0))},
    }
    if item.get("python"):
        row["python"] = item["python"]
    if item.get("translation_match"):
        row["translation_match"] = True
    row["chars"] = len(row["task"]) + len(row["code"]) + len(row["expected_stdout"])
    return row


def _write(path: Path, rows: Iterable[Dict[str, Any]], append: bool = False) -> int:
    mode = "a" if append else "w"
    n = 0
    with path.open(mode, encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def _source_quota(source: str) -> int:
    return TOKEN_BUDGET.get(source, 0)


def build_dataset(out_dir: Path, light_root: Path, workers: int = 8,
                  target_tokens: int | None = None,
                  eval_texts: Sequence[str] = (),
                  log=print) -> Dict[str, Any]:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "_raw"
    raw_dir.mkdir(exist_ok=True)

    base_total = sum(TOKEN_BUDGET.values())
    factor = (target_tokens / base_total) if target_tokens else 1.0
    quota_map = {k: max(1, int(v * factor)) for k, v in TOKEN_BUDGET.items()}

    attempts: Counter = Counter()
    passes: Counter = Counter()
    source_chars: Counter = Counter()
    raw_files: List[Path] = []

    # 1) 四条合成来源（先合成，真实仓文件放到进程池之后跑）
    for source in ("syntax_synth", "translation", "task_program", "decision_err"):
        quota = quota_map[source]
        base = 0
        collected: List[Dict[str, Any]] = []
        chars = 0
        done_path = raw_dir / f"{source}.jsonl"
        if done_path.is_file() and done_path.stat().st_size > 0:
            # 断点续跑：上一轮已经落盘的来源直接复用，不再重跑一遍现跑验证
            collected = list(load_jsonl(done_path))
            chars = sum(int(i.get("chars") or 0) for i in collected)
            raw_files.append(done_path)
            attempts[source] += len(collected)
            passes[source] += len(collected)
            source_chars[source] = chars
            log(f"[{source}] 复用已有 {len(collected)} 条，{chars:,} 字符")
            continue
        while chars < quota and base < 4_000_000:
            batch = _collect_tasks(source, quota - chars, str(light_root), workers, base_index=base)
            base += len(batch) if batch else 400_000
            for item in batch:
                attempts[source] += 1
                ev = item["evidence"]
                if source == "decision_err":
                    # 错误样本要的正是「真实失败」：必须带真实诊断，且不能是刷屏的死循环
                    keep = ((not ev["ok"]) and ev.get("error")
                            and ev.get("stage") in ("语法", "运行")
                            and len(str(ev.get("stdout") or "")) <= 2000
                            and item["chars"] <= 8000)
                elif source == "translation":
                    keep = ev["ok"] and item.get("translation_match")
                else:
                    keep = ev["ok"]
                if ev["ok"]:
                    passes[source] += 1
                if keep:
                    collected.append(item)
                    chars += item["chars"]
            if not batch:
                break
            if chars >= quota:
                break
        path = raw_dir / f"{source}.jsonl"
        _write(path, [_to_row(i) for i in collected])
        raw_files.append(path)
        source_chars[source] = sum(i["chars"] for i in collected)
        log(f"[{source}] 收 {len(collected)} 条，{source_chars[source]:,} 字符")

    # 2) 真实仓内 .light（放最后：父进程跑过真实文件后进程池会卡）
    quota = quota_map["light_source"]
    ls_path = raw_dir / "light_source.jsonl"
    items = None
    if ls_path.is_file() and ls_path.stat().st_size > 0:
        rows = list(load_jsonl(ls_path))
        raw_files.append(ls_path)
        attempts["light_source"] += len(rows)
        passes["light_source"] += len(rows)
        source_chars["light_source"] = sum(int(r.get("chars") or 0) for r in rows)
        log(f"[light_source] 复用已有 {len(rows)} 条，{source_chars['light_source']:,} 字符")
    if items is not None:
        items = collect_light_source(light_root, quota, workers)
        for item in items:
            attempts["light_source"] += 1
            if item["evidence"]["ok"]:
                passes["light_source"] += 1
        ok_items = [_to_row(i) for i in items if i["evidence"]["ok"]]
        path = raw_dir / "light_source.jsonl"
        _write(path, ok_items)
        raw_files.append(path)
        source_chars["light_source"] = sum(i["chars"] for i in ok_items)
        log(f"[light_source] {len(ok_items)}/{len(items)} 通过，{source_chars['light_source']:,} 字符")

    # 2.5) 总量兜底：五路收完还差就再补合成样本，每一条都真跑过——
    # 差量不是靠「放宽判据」补的，只靠多跑验证。
    pre_topup = sorted(raw_dir.glob("topup_*.jsonl"))
    raw_chars = sum(source_chars.values())
    for pre in pre_topup:
        rows = list(load_jsonl(pre))
        raw_files.append(pre)
        added = sum(int(r.get("chars") or 0) for r in rows)
        source_chars["syntax_synth"] += added
        raw_chars += added
    if pre_topup:
        log(f"[topup] 复用已有 {len(pre_topup)} 个分片，累计 {raw_chars:,} 字符")
    target_chars = int(target_tokens or base_total)
    topup_round = 0
    while raw_chars < target_chars and topup_round < 16:
        gap = target_chars - raw_chars
        batch = _collect_tasks("syntax_synth", gap, str(light_root), workers,
                               base_index=6_000_000 + topup_round * 500_000)
        rows = [_to_row(i) for i in batch if i["evidence"]["ok"]]
        if not rows:
            break
        path = raw_dir / f"topup_{topup_round}.jsonl"
        _write(path, rows)
        raw_files.append(path)
        attempts["syntax_synth"] += len(batch)
        passes["syntax_synth"] += len(rows)
        added = sum(r["chars"] for r in rows)
        source_chars["syntax_synth"] += added
        raw_chars += added
        topup_round += 1
        log(f"[topup] 补 {len(rows)} 条，累计 {raw_chars:,} 字符")

    # 3) 去重 + 家族上限 + 评测隔离（流式）
    seen: set = set()
    family_counts: Counter = Counter()
    kept: List[Dict[str, Any]] = []
    dedup_dropped = 0
    eval_hits: List[Dict[str, Any]] = []
    eval_grams = [five_grams(t) for t in eval_texts if len(str(t or "")) >= 20]

    for path in raw_files:
        for row in load_jsonl(path):
            key = canonical_hash(row["code"])
            if key in seen:
                dedup_dropped += 1
                continue
            seen.add(key)
            row["skeleton"] = skeleton_hash_from_code(row["code"])
            row["sample_id"] = f"{row['source']}-{key[:12]}"
            row["chars"] = len(row["task"]) + len(row["code"]) + len(row.get("expected_stdout", ""))
            kept.append(row)

    kept, eval_hits = eval_overlap(kept, eval_texts)
    kept, family_dropped = cap_families(kept, FAMILY_CAP)

    # 4) 类别份额补齐：哪类不足 5%，就再合成该类
    total_chars = sum(r["chars"] for r in kept) or 1
    need = [c for c, b in category_stats(kept).items() if b["share"] < 0.05]
    extra_round = 0
    while need and extra_round < 4:
        extra_round += 1
        for category in need:
            want = int(total_chars * 0.06) or 1_000_000
            base = 1_000_000 * extra_round + CATEGORIES.index(category) * 100_000
            batch = _collect_tasks("syntax_synth", want, str(light_root), workers, base_index=base)
            for item in batch:
                if item["category"] != category or not item["evidence"]["ok"]:
                    continue
                key = canonical_hash(item["light"])
                if key in seen:
                    continue
                seen.add(key)
                seen_key = key
                item["skeleton"] = skeleton_hash_from_code(item["light"])
                item["sample_id"] = f"syntax_synth-{seen_key[:12]}"
                item["chars"] = len(item["task"]) + len(item["light"]) + len(item["evidence"].get("stdout", ""))
                kept.append(item)
                total_chars += item["chars"]
            attempts["syntax_synth"] += len(batch)
        need = [c for c, b in category_stats(kept).items() if b["share"] < 0.05]

    # 5) 落盘 + 清单
    kept, extra_family_dropped = cap_families(kept, FAMILY_CAP)
    family_dropped += extra_family_dropped
    samples_path = out_dir / "samples.jsonl"
    _write(samples_path, kept)
    stats = category_stats(kept)
    total = sum(r["chars"] for r in kept)
    by_source = Counter(r["source"] for r in kept)
    by_source_chars = Counter()
    for r in kept:
        by_source_chars[r["source"]] += r["chars"]
    skeletons = {r["skeleton"] for r in kept}
    families = Counter(r["family"] for r in kept)
    total_attempts = sum(attempts.values())
    total_passes = sum(passes.values())
    manifest = {
        "schema_version": 2,
        "task": "T-0577",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": round(time.time() - started, 1),
        "token_unit": "char",
        "budget": TOKEN_BUDGET,
        "counts": {
            "samples": len(kept),
            "sources": dict(by_source),
            "source_chars": dict(by_source_chars),
            "categories": stats,
            "skeletons": len(skeletons),
            "families": len(families),
            "max_family_share": round(max(families.values()) / max(1, len(kept)), 4),
            "dedup_dropped": dedup_dropped,
            "family_dropped": family_dropped,
            "eval_hits": len(eval_hits),
        },
        "tokens": {
            "total": total,
            "by_source": dict(by_source_chars),
            "mean_per_sample": round(total / max(1, len(kept))),
        },
        "verify": {
            "attempts": total_attempts,
            "passes": total_passes,
            "pass_rate": round(total_passes / max(1, total_attempts), 4),
            "by_source": {
                s: {"attempts": attempts[s], "passes": passes[s],
                    "pass_rate": round(passes[s] / max(1, attempts[s]), 4)}
                for s in SOURCES
            },
            "runner": "LightParser + PythonCodeGenerator + exec（light ai check 同一后端）",
        },
        "eval_isolation": {
            "eval_items": len(eval_texts),
            "hit_rate": round(len(eval_hits) / max(1, len(kept) + len(eval_hits)), 4),
            "examples": eval_hits[:10],
        },
        "files": {
            "samples.jsonl": {"sha256": sha256_file(samples_path),
                              "bytes": samples_path.stat().st_size},
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out_dir / ".gitignore").write_text(
        "# T-0577：大数据本体不入库；manifest / 报告随仓可审计\nsamples.jsonl\n_raw/\n",
        encoding="utf-8", newline="\n")
    return manifest


def skeleton_hash_from_code(code: str) -> str:
    """源码级骨架：只保留「缩进 + 关键字形状」，标识符/字面量全归一。"""
    import hashlib
    import re

    shape: List[str] = []
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        head = re.split(r"[：()\s]", stripped)[0]
        head = "".join(ch if ch in "设打印如果否则当遍历段落返回" else "#" for ch in head)
        shape.append(f"{indent}:{head}")
    return hashlib.sha256("\n".join(shape).encode("utf-8")).hexdigest()[:16]
