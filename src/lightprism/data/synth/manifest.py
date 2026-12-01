"""清单装配 / 校验 / 报告（`build.py` 的后半段）。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .model import canonical_hash

NGRAM = 5


def five_grams(text: str) -> set:
    body = "".join(str(text or "").split())
    if len(body) < NGRAM:
        return set()
    return {body[i:i + NGRAM] for i in range(len(body) - NGRAM + 1)}


def eval_overlap(samples: Sequence[Dict[str, Any]], eval_texts: Sequence[str],
                 threshold: float = 0.5) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """样本 5-gram 对**单条**评测题的最高覆盖率 ≥ 阈值即判污染。"""
    grams = [five_grams(t) for t in eval_texts]
    index: Dict[str, List[int]] = {}
    for i, gs in enumerate(grams):
        for gram in gs:
            index.setdefault(gram, []).append(i)
    kept: List[Dict[str, Any]] = []
    hits: List[Dict[str, Any]] = []
    for sample in samples:
        body = sample["task"] + "\n" + sample["code"]
        counts: Dict[int, int] = {}
        for gram in five_grams(body):
            for idx in index.get(gram, ()):
                counts[idx] = counts.get(idx, 0) + 1
        best_ratio, best_idx = 0.0, -1
        for idx, hit in counts.items():
            ratio = hit / max(1, len(grams[idx]))
            if ratio > best_ratio:
                best_ratio, best_idx = ratio, idx
        if best_ratio >= threshold:
            hits.append({"sample_id": sample["sample_id"], "ratio": round(best_ratio, 3),
                         "eval_item": best_idx})
        else:
            kept.append(sample)
    return kept, hits


def dedupe(samples: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    seen: set = set()
    out: List[Dict[str, Any]] = []
    dropped = 0
    for sample in samples:
        key = canonical_hash(sample["code"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append(sample)
    return out, dropped


def cap_families(samples: Sequence[Dict[str, Any]], cap: float) -> Tuple[List[Dict[str, Any]], int]:
    """同一个模板家族最多占 cap（字符量与条数双口径，和验收口径一致）。

    只卡字符会被「很多小样本」的家族钻空子，只卡条数又会被「很少的长样本」钻空子，
    所以两个预算同时收，收不动为止。
    """
    cur = list(samples)
    dropped_total = 0
    for _ in range(10):
        total_chars = sum(int(s.get("chars") or 0) for s in cur) or 1
        total_count = len(cur) or 1
        char_budget = max(1, int(total_chars * cap * 0.995))
        count_budget = max(1, int(total_count * cap * 0.995))
        used_chars: Counter = Counter()
        used_count: Counter = Counter()
        out: List[Dict[str, Any]] = []
        dropped = 0
        for sample in cur:
            family = sample["family"]
            size = int(sample.get("chars") or 0)
            if used_chars[family] + size > char_budget or used_count[family] + 1 > count_budget:
                dropped += 1
                continue
            used_chars[family] += size
            used_count[family] += 1
            out.append(sample)
        dropped_total += dropped
        cur = out
        if dropped == 0:
            break
    return cur, dropped_total


def category_stats(samples: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    total_chars = sum(s["chars"] for s in samples) or 1
    for sample in samples:
        bucket = stats.setdefault(sample["category"], {"samples": 0, "chars": 0})
        bucket["samples"] += 1
        bucket["chars"] += sample["chars"]
    for bucket in stats.values():
        bucket["share"] = round(bucket["chars"] / total_chars, 4)
    return stats


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

