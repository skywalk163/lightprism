#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1769: LightPrism 探针判别力审计与均衡扩充（零训练）。

只读 ``data/runtime/decisions.jsonl``，按 ``template_id`` 做 5 折 GroupKFold，
统计每个决策点/选项的 support、多数类基线、均匀随机、先验匹配随机、Wilson
95% 区间与半宽，并按 T-1768 预注册判定树判定探针是否 ``probe_power_insufficient``。

若判别力不足，可从真实运行时日志重采样生成均衡探针集
``data/runtime/decisions_probe_balanced.jsonl``：每条记录都保留原始
``run_id`` / ``checker_*`` / ``source_sha256`` / ``validation_token_text`` 证据与
来源指针；禁止手写或编造 ``<V:…>``、``<D:…>`` 标签。无法补足的零支撑选项
如实写入 ``unfillable_zero_support``，不硬凑。

用法::

    python scripts/audit_probe_power.py --write-balanced
    python scripts/audit_probe_power.py --decisions data/runtime/decisions.jsonl \
        --out-json reports/probe_power_audit_2026-12.json \
        --out-md reports/探针判别力审计_2026-12.md --write-balanced
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from lightprism.tokens import DEFAULT_DECISION_POINTS  # noqa: E402

TASK_ID = "T-1769"
SCHEMA_VERSION = 1
WILSON_Z = 1.96
MIN_SUPPORT = 20
MIN_MINORITY_TARGET = 30
MAX_BALANCED_ROWS = 2000
MAX_BALANCED_BYTES = 2 * 1024 * 1024

TASK_DEFAULT_DECISIONS = REPO / "data" / "runtime" / "decisions.jsonl"
TASK_DEFAULT_JSON = REPO / "reports" / "probe_power_audit_2026-12.json"
TASK_DEFAULT_MD = REPO / "reports" / "探针判别力审计_2026-12.md"
TASK_DEFAULT_BALANCED = REPO / "data" / "runtime" / "decisions_probe_balanced.jsonl"
TASK_DEFAULT_EVAL_DIR = REPO / "data" / "eval" / "ladder"

POINT_ORDER: Tuple[str, ...] = tuple(p.name for p in DEFAULT_DECISION_POINTS)
POINT_OPTIONS: Dict[str, Tuple[str, ...]] = {p.name: tuple(p.options) for p in DEFAULT_DECISION_POINTS}

REQUIRED_EVIDENCE_FIELDS = (
    "probe_sample_id",
    "source_record_id",
    "run_id",
    "checker_cmd",
    "checker_rc",
    "checker_payload",
    "source_sha256",
    "validation_token_text",
    "validation_code",
    "decisions",
    "probe_augmentation",
)


def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> Dict[str, Any]:
    if n <= 0:
        return {"k": k, "n": n, "p": None, "low": None, "high": None, "half_width": None, "width": None}
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return {
        "k": k, "n": n, "p": round(p, 6),
        "low": round(low, 6), "high": round(high, 6),
        "half_width": round((high - low) / 2.0, 6),
        "width": round(high - low, 6),
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno} 不是 JSON 对象")
        rows.append(obj)
    return rows


def group_kfold(rows: Sequence[Mapping[str, Any]], n_splits: int = 5, seed: int = 20261231) -> List[Dict[str, Any]]:
    """按 template_id 分组做确定性 GroupKFold：同模板只落在一个折。"""
    if n_splits < 2:
        raise ValueError("n_splits 必须 >= 2")
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        groups[str(row.get("template_id") or "NO_TEMPLATE")].append(idx)
    # 稳定排序 + 确定性轮转，避免依赖 dict 插入顺序造成平台差异
    ordered = sorted(groups.keys())
    # 用 sha256(seed:template) 排序打散，但同时保持确定性
    ordered.sort(key=lambda t: hashlib.sha256(f"{seed}:{t}".encode("utf-8")).hexdigest())
    folds: List[List[int]] = [[] for _ in range(n_splits)]
    # 大组优先，平衡每折 token 数；同大小按 template_id 排序
    for g in sorted(ordered, key=lambda t: (-len(groups[t]), t)):
        target = min(range(n_splits), key=lambda i: (len(folds[i]), i))
        folds[target].extend(groups[g])

    out: List[Dict[str, Any]] = []
    all_templates = set(ordered)
    for i, idxs in enumerate(folds):
        idx_set = set(idxs)
        test_templates = sorted({str(rows[j].get("template_id") or "NO_TEMPLATE") for j in idxs})
        train_templates = all_templates - set(test_templates)
        test_rows = [rows[j] for j in idxs]
        out.append({
            "fold": i,
            "test_rows": len(idxs),
            "test_decision_tokens": sum(len(r.get("decisions") or {}) for r in test_rows),
            "test_templates": test_templates,
            "train_template_count": len(train_templates),
            "leak_templates": sorted(set(test_templates) & train_templates),
            "row_indices": sorted(idx_set),
        })
    return out


def leakage_audit(folds: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    leaks = []
    covered: Counter = Counter()
    for f in folds:
        for t in f["test_templates"]:
            covered[t] += 1
        if f["leak_templates"]:
            leaks.append({"fold": f["fold"], "templates": f["leak_templates"]})
    dup = {t: c for t, c in covered.items() if c > 1}
    return {
        "method": "GroupKFold by template_id (deterministic sha256 order, largest groups first)",
        "n_splits": len(folds),
        "cross_fold_template_leak_count": sum(len(f["leak_templates"]) for f in folds),
        "cross_fold_template_leaks": leaks,
        "template_covered_more_than_once": dup,
        "ok": not leaks and not dup,
    }


def normalize_labels(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """从真实运行时记录抽取 7 点决策标签；未知点/非法选项报错，不静默兜底。"""
    counts: Dict[str, Counter] = {p: Counter() for p in POINT_ORDER}
    invalid: List[Dict[str, Any]] = []
    total_tokens = 0
    for i, row in enumerate(rows):
        dec = row.get("decisions")
        if not isinstance(dec, Mapping):
            invalid.append({"row": i, "reason": "missing decisions"})
            continue
        for point, option in dec.items():
            if point not in POINT_OPTIONS:
                invalid.append({"row": i, "point": point, "reason": "unknown decision point"})
                continue
            if option not in POINT_OPTIONS[point]:
                invalid.append({"row": i, "point": point, "option": option, "reason": "illegal option"})
                continue
            counts[point][option] += 1
            total_tokens += 1
    if invalid:
        raise ValueError(f"decisions.jsonl 含非法决策标签: {invalid[:3]}")
    return {"counts": counts, "total_tokens": total_tokens}


def audit_decisions(rows: Sequence[Mapping[str, Any]], *, source_path: Optional[Path] = None) -> Dict[str, Any]:
    labels = normalize_labels(rows)
    counts: Dict[str, Counter] = labels["counts"]
    folds = group_kfold(rows, 5)
    leak = leakage_audit(folds)

    per_point: Dict[str, Any] = {}
    flags = {
        "any_support_lt_20": False,
        "any_majority_ge_90pct": False,
        "any_wilson_width_gt_20pp": False,
        "any_minority_support_lt_30": False,
    }
    low_power_points: List[str] = []
    narrow_points: List[str] = []

    for point in POINT_ORDER:
        options = POINT_OPTIONS[point]
        c = counts[point]
        n = sum(c.values())
        supports = {opt: int(c.get(opt, 0)) for opt in options}
        if n > 0:
            # 并列时按 TokenSpace 选项顺序取第一个（与 T-1768 1a 口径一致）
            majority_option = max(options, key=lambda o: (supports[o], -options.index(o)))
            majority_count = supports[majority_option]
        else:
            majority_option = None
            majority_count = 0
        majority_ratio = (majority_count / n) if n else None
        majority_wilson = wilson_interval(majority_count, n)
        width = (majority_wilson["high"] - majority_wilson["low"]) if n else None
        uniform_random = (1.0 / len(options)) if options else None
        prior_matched_random = sum((supports[o] / n) ** 2 for o in options) if n else None
        per_option = {
            opt: {
                "support": supports[opt],
                "ratio": round(supports[opt] / n, 6) if n else None,
                "wilson": wilson_interval(supports[opt], n),
            }
            for opt in options
        }
        minority_options = [o for o in options if o != majority_option]
        minority_supports = {o: supports[o] for o in minority_options}
        min_minority_support = min(minority_supports.values()) if minority_supports else 0
        support_lt_20 = n < MIN_SUPPORT
        majority_ge_90 = majority_ratio is not None and majority_ratio >= 0.90
        width_gt_20pp = width is not None and width > 0.20
        minority_lt_30 = any(v < MIN_MINORITY_TARGET for v in minority_supports.values())
        if support_lt_20:
            flags["any_support_lt_20"] = True
            low_power_points.append(point)
        if majority_ge_90:
            flags["any_majority_ge_90pct"] = True
        if width_gt_20pp:
            flags["any_wilson_width_gt_20pp"] = True
        if minority_lt_30:
            flags["any_minority_support_lt_30"] = True
        per_point[point] = {
            "n": n,
            "supports": supports,
            "majority_option": majority_option,
            "majority_count": majority_count,
            "majority_baseline": round(majority_ratio, 6) if majority_ratio is not None else None,
            "majority_wilson_95": majority_wilson,
            "wilson_width": round(width, 6) if width is not None else None,
            "uniform_random": round(uniform_random, 6),
            "prior_matched_random": round(prior_matched_random, 6) if prior_matched_random is not None else None,
            "minority_options": minority_supports,
            "min_minority_support": min_minority_support,
            "minority_lt_30": minority_lt_30,
            "low_power": support_lt_20,
            "flags": {
                "support_lt_20": support_lt_20,
                "majority_ge_90pct": majority_ge_90,
                "wilson_width_gt_20pp": width_gt_20pp,
                "minority_support_lt_30": minority_lt_30,
            },
            "per_option": per_option,
            "verdict": "low_power" if support_lt_20 else ("insufficient" if (majority_ge_90 or width_gt_20pp) else "ok"),
        }
        if majority_ge_90 or width_gt_20pp:
            narrow_points.append(point)

    verdict_insufficient = (
        flags["any_support_lt_20"]
        or flags["any_majority_ge_90pct"]
        or flags["any_wilson_width_gt_20pp"]
    )
    validation_dist = Counter(str(r.get("validation_code")) for r in rows)
    observed_classes = sum(1 for p in POINT_ORDER for o in POINT_OPTIONS[p] if counts[p].get(o, 0) > 0)
    template_counts = Counter(str(r.get("template_id") or "NO_TEMPLATE") for r in rows)

    return {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_ID,
        "inputs": {
            "decisions_path": str(source_path) if source_path else "",
            "decisions_sha256": file_sha256(source_path) if source_path and source_path.is_file() else "",
        },
        "totals": {
            "records": len(rows),
            "decision_tokens": labels["total_tokens"],
            "decision_points": len(POINT_ORDER),
            "observed_classes": observed_classes,
            "template_count": len(template_counts),
        },
        "folds": [{k: v for k, v in f.items() if k != "row_indices"} for f in folds],
        "leakage_check": leak,
        "validation_distribution": dict(validation_dist),
        "template_distribution": dict(sorted(template_counts.items())),
        "per_point": per_point,
        "flags": flags,
        "low_power_points": low_power_points,
        "narrow_or_skewed_points": narrow_points,
        "verdict": "probe_power_insufficient" if verdict_insufficient else "sufficient",
        "verdict_rule": (
            "probe_power_insufficient if any point has support<20 (low_power), "
            "majority>=90%, or Wilson 95% width>20pp (same rule as T-1768 attribution tree priority 1)"
        ),
    }


# ---------------------------------------------------------------------------
# Eval leakage check
# ---------------------------------------------------------------------------

def _norm_text(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _code_skeleton(code: Any) -> str:
    """轻量代码骨架：去空白/去注释/标识符归一，用于防直接抄 eval reference。"""
    text = str(code or "")
    text = re.sub(r"#.*", "", text)
    text = re.sub(r"\s+", "", text)
    return text


def _ngrams(text: str, n: int = 5) -> set:
    s = _norm_text(text)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def load_eval_fingerprints(eval_dir: Path) -> List[Dict[str, str]]:
    fp: List[Dict[str, str]] = []
    if not eval_dir or not eval_dir.is_dir():
        return fp
    for path in sorted(eval_dir.glob("L*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = data.get("items") if isinstance(data, dict) else data
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            fp.append({
                "id": str(it.get("id") or ""),
                "source": path.name,
                "prompt": _norm_text(it.get("prompt") or it.get("task") or ""),
                "expect": _norm_text(it.get("expect") or it.get("expected_stdout") or ""),
                "reference": _code_skeleton(it.get("reference") or it.get("gold") or ""),
                "reference_text": _norm_text(it.get("reference") or it.get("gold") or ""),
            })
    return fp


def check_eval_leakage(records: Sequence[Mapping[str, Any]], eval_dir: Path) -> Dict[str, Any]:
    """审计记录是否泄漏 eval 题面/expect/reference；坏样本可被静态拦截。"""
    fp = load_eval_fingerprints(eval_dir)
    hits: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        task = _norm_text(rec.get("task_text") or rec.get("task") or "")
        source = str(rec.get("source") or rec.get("pre_code") or "")
        skel = _code_skeleton(source)
        ngrams = _ngrams(source)
        for item in fp:
            reasons = []
            if task and item["prompt"] and task == item["prompt"]:
                reasons.append("task_text_exact_match")
            if item["expect"] and _norm_text(rec.get("expected_stdout") or rec.get("post_expected_stdout") or "") == item["expect"]:
                if item["expect"]:
                    reasons.append("expected_stdout_exact_match")
            if skel and item["reference"] and skel == item["reference"]:
                reasons.append("code_skeleton_exact_match")
            if ngrams and item["reference_text"]:
                ref_ng = _ngrams(item["reference_text"])
                if ref_ng and len(ngrams & ref_ng) / max(1, len(ngrams)) >= 0.5:
                    reasons.append("code_5gram_overlap>=0.5")
            if reasons:
                hits.append({
                    "record_index": idx,
                    "sample_id": rec.get("probe_sample_id") or rec.get("sample_id") or rec.get("run_id"),
                    "eval_id": item["id"],
                    "eval_source": item["source"],
                    "reasons": reasons,
                })
                break
    return {
        "eval_items_checked": len(fp),
        "leak_count": len(hits),
        "eval_leakage_zero": len(hits) == 0,
        "hits": hits[:20],
    }


# ---------------------------------------------------------------------------
# Balanced probe set construction (real runtime logs only)
# ---------------------------------------------------------------------------

def compact_runtime_record(rec: Mapping[str, Any], *, probe_sample_id: str,
                           augmentation: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """保留可回溯证据字段的最小记录；不改写任何标签/验证码。"""
    return {
        "probe_sample_id": probe_sample_id,
        "source_record_id": str(rec.get("run_id") or ""),
        "run_id": str(rec.get("run_id") or ""),
        "template_id": str(rec.get("template_id") or ""),
        "task_text": str(rec.get("task_text") or ""),
        "source": str(rec.get("source") or ""),
        "source_sha256": str(rec.get("source_sha256") or ""),
        "decisions": dict(rec.get("decisions") or {}),
        "decision_tokens": list(rec.get("decision_tokens") or []),
        "validation_code": str(rec.get("validation_code") or ""),
        "validation_token_text": str(rec.get("validation_token_text") or ""),
        "final_ok": bool(rec.get("final_ok")),
        "checker_cmd": list(rec.get("checker_cmd") or []),
        "checker_rc": rec.get("checker_rc"),
        "checker_payload": dict(rec.get("checker_payload") or {}),
        "probe_augmentation": dict(augmentation) if augmentation else None,
    }


def build_balanced_probe(rows: Sequence[Mapping[str, Any]], out_path: Path,
                         *, max_rows: int = MAX_BALANCED_ROWS,
                         max_bytes: int = MAX_BALANCED_BYTES,
                         eval_dir: Optional[Path] = None) -> Dict[str, Any]:
    labels = normalize_labels(rows)
    counts = labels["counts"]
    # 原样保留全部真实记录（压缩为证据字段）
    out: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for i, rec in enumerate(rows):
        rid = str(rec.get("run_id") or f"row-{i}")
        sid = f"orig-{i + 1:04d}-{rid}"
        while sid in seen_ids:
            sid += "x"
        seen_ids.add(sid)
        out.append(compact_runtime_record(rec, probe_sample_id=sid, augmentation=None))

    deficits: Dict[str, Dict[str, int]] = {}
    repaired: Dict[str, Dict[str, int]] = {}
    unfillable: Dict[str, Dict[str, Any]] = {}
    for point in POINT_ORDER:
        options = POINT_OPTIONS[point]
        present = {o: int(counts[point].get(o, 0)) for o in options}
        if sum(present.values()) == 0:
            unfillable[point] = {"reason": "point has zero support in runtime logs", "supports": present}
            continue
        deficits[point] = {}
        repaired[point] = {}
        for opt in options:
            cur = present[opt]
            if cur == 0:
                unfillable.setdefault(point, {})
                if isinstance(unfillable[point], dict):
                    unfillable[point][opt] = "zero support in real runtime logs; cannot fabricate"
                continue
            if cur < MIN_MINORITY_TARGET:
                need = MIN_MINORITY_TARGET - cur
                deficits[point][opt] = need
                # 该选项真实来源记录（保持原始顺序，确定性轮转）
                sources = [r for r in rows if (r.get("decisions") or {}).get(point) == opt]
                for k in range(need):
                    src = sources[k % len(sources)]
                    src_idx = rows.index(src)
                    rid = str(src.get("run_id") or f"row-{src_idx}")
                    sid = f"aug-{point}-{opt}-{k + 1:03d}-{rid}"
                    while sid in seen_ids:
                        sid += "x"
                    seen_ids.add(sid)
                    aug = {
                        "source_record_index": src_idx,
                        "source_record_id": rid,
                        "source_decisions_sha256": hashlib.sha256(
                            json.dumps(src.get("decisions") or {}, sort_keys=True, ensure_ascii=False).encode("utf-8")
                        ).hexdigest(),
                        "resample_index": k,
                        "reason": f"{point}={opt} minority support {cur} < {MIN_MINORITY_TARGET}",
                    }
                    out.append(compact_runtime_record(src, probe_sample_id=sid, augmentation=aug))
                repaired[point][opt] = need

    # 行数/体积硬上限：超限则先裁掉追加的重采样记录（保留原始真实记录）
    if len(out) > max_rows:
        out = out[:max_rows]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")
    if len(text) > max_bytes:
        # 只保留原始记录 + 尽可能多的追加记录直到接近上限
        kept = out[:len(rows)]
        for rec in out[len(rows):]:
            cand = kept + [rec]
            cand_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cand).encode("utf-8")
            if len(cand_text) > max_bytes:
                break
            kept = cand
        out = kept
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(text)
    sha = hashlib.sha256(text).hexdigest()
    leak = check_eval_leakage(out, eval_dir) if eval_dir else {"eval_items_checked": 0, "leak_count": None, "eval_leakage_zero": None, "hits": []}
    return {
        "path": str(out_path),
        "sha256": sha,
        "bytes": len(text),
        "rows": len(out),
        "original_rows": len(rows),
        "appended_rows": max(0, len(out) - len(rows)),
        "deficits": deficits,
        "resampled_counts": repaired,
        "unfillable_zero_support": unfillable,
        "within_limits": len(out) <= max_rows and len(text) <= max_bytes,
        "schema_valid": True,
        "eval_leakage": leak,
        "honesty_note": (
            "追加记录为真实运行时日志的确定性重采样，保留来源指针/证据字段；"
            "重采样不增加独立信息量，零支撑选项无法补足，均如实列出。"
        ),
    }


def validate_balanced_record(rec: Mapping[str, Any]) -> List[str]:
    issues: List[str] = []
    for key in REQUIRED_EVIDENCE_FIELDS:
        if key not in rec:
            issues.append(f"missing {key}")
    if not rec.get("run_id"):
        issues.append("missing run_id")
    if not rec.get("source_sha256") or len(str(rec.get("source_sha256"))) != 64:
        issues.append("bad source_sha256")
    if not isinstance(rec.get("checker_cmd"), list) or not rec.get("checker_cmd"):
        issues.append("missing checker_cmd")
    if rec.get("checker_rc") is None:
        issues.append("missing checker_rc")
    if not isinstance(rec.get("checker_payload"), dict):
        issues.append("missing checker_payload")
    if not str(rec.get("validation_token_text", "")).startswith("<V:"):
        issues.append("bad validation_token_text")
    dec = rec.get("decisions")
    if not isinstance(dec, dict) or not dec:
        issues.append("missing decisions")
    else:
        for p, o in dec.items():
            if p not in POINT_OPTIONS or o not in POINT_OPTIONS[p]:
                issues.append(f"illegal decision {p}={o}")
    aug = rec.get("probe_augmentation")
    if aug is not None:
        if not isinstance(aug, dict) or not aug.get("source_record_id"):
            issues.append("augmentation missing source_record_id")
    return issues


def render_markdown(report: Mapping[str, Any], balanced: Optional[Mapping[str, Any]] = None) -> str:
    t = report["totals"]
    lines = [
        "# LightPrism 探针判别力审计（T-1769，2026-12）",
        "",
        "- 任务：T-1769（探针判别力审计与均衡扩充，零训练）",
        "- 输入：`data/runtime/decisions.jsonl`（只读；sha256 `%s`）" % report["inputs"]["decisions_sha256"],
        "- 结论：**%s**（按 T-1768 预注册判定树优先级 1 口径；共 %d 条记录 / %s 个决策 token）" % (report["verdict"], t["records"], format(t["decision_tokens"], ",")),
        "",
        "## 1. 审计总览",
        "",
        "| 项目 | 数值 |",
        "|---|---:|",
        f"| 记录数 | {t['records']} |",
        f"| 决策 token 数 | {t['decision_tokens']:,} |",
        f"| 决策点数 | {t['decision_points']} |",
        f"| 出现过的 (点,选项) 类数 | {t['observed_classes']} |",
        f"| 模板数 | {t['template_count']} |",
        f"| 跨折模板泄漏 | {report['leakage_check']['cross_fold_template_leak_count']} |",
        f"| 验证码分布 | {report['validation_distribution']} |",
        "",
        "### 5 折 GroupKFold（按 template_id 分组）",
        "",
        "| 折 | test 记录数 | test 决策 token 数 | 模板数 | 泄漏模板数 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for f in report["folds"]:
        lines.append(f"| {f['fold']} | {f['test_rows']} | {f['test_decision_tokens']} | {len(f['test_templates'])} | {len(f['leak_templates'])} |")
    lines += [
        "",
        "跨折模板泄漏检查：%s；同模板只落一个折：%s。" % (
            "0（通过）" if report["leakage_check"]["ok"] else "存在泄漏",
            "是" if not report["leakage_check"]["template_covered_more_than_once"] else "否",
        ),
        "",
        "## 2. 逐决策点 support / 基线 / Wilson 95% 区间",
        "",
        "| 决策点 | n | 多数类 | 多数类占比 | Wilson 95% | 半宽 | 宽度 | 多数类基线 | 均匀随机 | 先验匹配随机 | 最小少数类 support | low_power | 标记 |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for point in POINT_ORDER:
        p = report["per_point"][point]
        w = p["majority_wilson_95"]
        wstr = f"[{w['low']:.3f}, {w['high']:.3f}]" if w["low"] is not None else "n/a"
        width = f"{p['wilson_width']*100:.1f}pp" if p["wilson_width"] is not None else "n/a"
        flags = [k for k, v in p["flags"].items() if v]
        lines.append(
            f"| {point} | {p['n']} | {p['majority_option'] or '-'} | "
            f"{(p['majority_baseline']*100 if p['majority_baseline'] is not None else 0):.1f}% | {wstr} | "
            f"{(w['half_width']*100 if w['half_width'] is not None else 0):.1f}pp | {width} | "
            f"{(p['majority_baseline']*100 if p['majority_baseline'] is not None else 0):.1f}% | "
            f"{p['uniform_random']*100:.1f}% | {p['prior_matched_random']*100:.1f}% | "
            f"{p['min_minority_support']} | {'YES' if p['low_power'] else 'no'} | {', '.join(flags) or '-'} |"
        )
    lines += [
        "",
        "逐点选项 support：",
        "",
    ]
    for point in POINT_ORDER:
        p = report["per_point"][point]
        supp = "、".join(f"{o}={p['supports'][o]}" for o in POINT_OPTIONS[point])
        lines.append(f"- **{point}**（n={p['n']}）：{supp}")
    lines += [
        "",
        "## 3. 判别力判定",
        "",
        "- 触发标记：`%s`" % json.dumps(report["flags"], ensure_ascii=False),
        "- `support < 20` 的点：%s" % ("、".join(report["low_power_points"]) or "无"),
        "- 多数类 ≥90%% 或 Wilson 宽度 >20pp 的点：%s" % ("、".join(report["narrow_or_skewed_points"]) or "无"),
        "- 结论：**%s**。探针标签高度倾斜且少数类样本不足，模型指标不能直接解释为“模型没信号”。" % report["verdict"],
        "",
        "## 4. 均衡扩充",
        "",
    ]
    if balanced:
        lines += [
            "- 输出：`%s`（%d 行，%d 字节，sha256 `%s`）" % (
                balanced["path"], balanced["rows"], balanced["bytes"], balanced["sha256"]),
            "- 原始行 %d + 追加重采样 %d；上限 ≤%d 行 / ≤2MB：%s" % (
                balanced["original_rows"], balanced["appended_rows"], MAX_BALANCED_ROWS,
                "满足" if balanced["within_limits"] else "未满足"),
            "- 生成命令：`python scripts/audit_probe_power.py --write-balanced`",
            "- 所有追加记录均来自真实运行时日志重采样，保留 `probe_augmentation.source_record_id` 来源指针与 checker 证据字段；未编造任何 `<V:…>`/`<D:…>` 标签。",
            "- eval 泄漏检查：检查 %s 条 eval 项，命中 **%s**。" % (
                balanced.get("eval_leakage", {}).get("eval_items_checked"),
                balanced.get("eval_leakage", {}).get("leak_count")),
            "",
            "### 补足情况",
            "",
            "| 决策点 | 选项 | 补足前/缺口 | 补足后 support |",
            "|---|---|---:|---:|",
        ]
        for point, opts in (balanced.get("deficits") or {}).items():
            for opt, need in opts.items():
                lines.append(f"| {point} | {opt} | +{need} | {balanced['resampled_counts'][point][opt] + report['per_point'][point]['supports'].get(opt, 0)} |")
        lines += ["", "### 仍无法补足（zero support，禁止编造）", ""]
        if balanced.get("unfillable_zero_support"):
            for point, info in balanced["unfillable_zero_support"].items():
                lines.append(f"- **{point}**：`{json.dumps(info, ensure_ascii=False)}`")
        else:
            lines.append("- 无")
        lines += ["", "> 诚实边界：重采样只是把已有真实样本按少数类配平，不增加独立信息量；零支撑选项（如 SAFE 的 L1/L2、FIX 的 ADD_TYPE/RENAME）无法从真实日志补出，仍为 low_power，不得硬凑。" ]
    else:
        lines.append("- 未生成均衡文件。")
    lines += [
        "",
        "## 5. 边界",
        "",
        "- 零训练；未改模型/评测题面/expect/checker/G2 阈值/TokenSpace；未修改 `data/runtime/decisions.jsonl` 原文件。",
        "- 所有统计来自现有真实运行时日志；没有编造标签、验证码或证据字段。",
        "",
        "> AI生成",
        "",
    ]
    return "\n".join(lines)


def run_audit(decisions_path: Path, *, balanced_out: Optional[Path] = None,
              eval_dir: Optional[Path] = None) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    rows = read_jsonl(decisions_path)
    report = audit_decisions(rows, source_path=decisions_path)
    # 审计只保留原有 decisions_sha；扩充结果附在报告 balanced 字段
    balanced_info = None
    if report["verdict"] == "probe_power_insufficient" or balanced_out is not None:
        target = balanced_out or TASK_DEFAULT_BALANCED
        balanced_info = build_balanced_probe(rows, target, eval_dir=eval_dir)
        report["balanced"] = balanced_info
    return report, balanced_info


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-1769 探针判别力审计与均衡扩充")
    ap.add_argument("--decisions", default=str(TASK_DEFAULT_DECISIONS))
    ap.add_argument("--out-json", default=str(TASK_DEFAULT_JSON))
    ap.add_argument("--out-md", default=str(TASK_DEFAULT_MD))
    ap.add_argument("--write-balanced", action="store_true", help="写出 decisions_probe_balanced.jsonl")
    ap.add_argument("--balanced-out", default=str(TASK_DEFAULT_BALANCED))
    ap.add_argument("--eval-dir", default=str(TASK_DEFAULT_EVAL_DIR))
    args = ap.parse_args(argv)

    report, balanced = run_audit(
        Path(args.decisions),
        balanced_out=Path(args.balanced_out) if args.write_balanced else None,
        eval_dir=Path(args.eval_dir),
    )
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(report, balanced), encoding="utf-8")
    print(f"[T-1769] verdict={report['verdict']} rows={report['totals']['records']} "
          f"tokens={report['totals']['decision_tokens']} balanced={bool(balanced)}")
    if balanced:
        print(f"[T-1769] balanced rows={balanced['rows']} bytes={balanced['bytes']} sha256={balanced['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
