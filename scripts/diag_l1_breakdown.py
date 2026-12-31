#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1768 LightPrism 三面板诊断协议脚本（零训练、纯标准库、不依赖 GPU）。

三面板（定义与口径见 ``reports/DIAG协议_2026-12.md``）：

* **面板 1a 决策 token 准确率（teacher-forced）**：逐个 ``<D:POINT=OPTION>`` 位置
  报逐决策点 top-1 准确率、宏平均/微平均、少数类召回、逐点多数类基线、全局多数类、
  按点均匀随机与 Wilson 95%；``support < 20`` 的点标 ``low_power``，绝不写成 pass。
* **面板 1b 自由生成**：冻结 30 题探针生成序列里的 ``<D:…>`` 数量 / 总 token
  （决策密度，**子词 token 口径**，由评测输出自带的 ``tokens`` 字段给出）、
  合法决策率与精确匹配率。
* **面板 2 验证 token 校准度**：对 ``<V:PASS / ERR=RUNTIME / ERR=CHECKER_FAIL>``
  位置的真实标签与预测概率，算 10 等频分箱 ECE、多类 Brier、失败召回、盲 PASS 率、
  PASS precision/recall；ERR 合计 < 50 时标注“仅方向参考”。
* **面板 3 修复样本 edit-level F1**：输入配对 pre/post JSONL（``pre_code``、
  ``gold_post_code``、``generated_post_code`` 或预测代码别名），空白归一后切 token
  做 insert/delete/replace，``pred=diff(pre,generated)``、``gold=diff(pre,gold)``，
  按「操作类型+内容」精确匹配算 micro/macro P/R/F1 与 normalized exact-match，逐族输出。

本脚本只读输入文件，不修改 ``data/eval/ladder/*`` 与 ``data/runtime/decisions.jsonl``。
不训练、不联网；没有概率字段的日志只出标签分布/盲 PASS，不伪造校准数字。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, OrderedDict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from lightprism.tokens import DEFAULT_DECISION_POINTS, ParseError, TokenSpace  # noqa: E402

__all__ = [
    "SCHEMA_VERSION",
    "LOW_POWER_SUPPORT",
    "ERR_RELIABILITY_MIN",
    "ECE_BINS",
    "OBSERVABLE_VALIDATION_CODES",
    "PROBE_IDS",
    "wilson_interval",
    "compute_panel1a",
    "compute_panel1b",
    "compute_panel2",
    "compute_panel3",
    "build_contrast",
    "freeze_probe",
    "render_markdown",
    "run_diagnostics",
    "main",
]

SCHEMA_VERSION = 1
LOW_POWER_SUPPORT = 20          # support < 20 的点标 low_power，不得写 pass
ERR_RELIABILITY_MIN = 50        # ERR 合计 < 50 只作方向参考
ECE_BINS = 10                   # 10 等频分箱 ECE
WILSON_Z = 1.96

#: 面板 2 的 3 个可观测验证类（与 runtime/decisions.py 一致）
OBSERVABLE_VALIDATION_CODES: Tuple[str, ...] = ("PASS", "ERR=RUNTIME", "ERR=CHECKER_FAIL")

#: 冻结 30 题探针：取 ``data/eval/ladder/L1.json`` 前 30 题（与 T-0580/T-1358 同口径）。
PROBE_N = 30
PROBE_DECODE = OrderedDict([
    ("max_new_tokens", 480),
    ("decoding", "greedy"),
    ("temperature", 0.0),
    ("top_k", 0),
    ("constrain_structure", True),
    ("max_same_token_run", 0),
    ("stop_after_validation", True),
])
PROBE_PROMPT_TEMPLATE = "<TASK>{prompt}</TASK>"
PROBE_SOURCE = "data/eval/ladder/L1.json#items[0:30]"
PROBE_IDS: Tuple[str, ...] = tuple(f"L1-{i:02d}-{j:02d}" for i in range(1, 7) for j in range(1, 6))
#: 冻结时（2026-12-31）算出的 sha256；``freeze_probe()`` 可原样复算。
PROBE_SOURCE_SHA256 = "512b529abb678101c1d677aa66ea5494861df402351219c34632024637d6a9ca"
PROBE_SET_SHA256 = "fa6315a51e56eed873a7c6fc91e1828a02f1d375606a4dd9c13247b320ce431c"
PROBE_CONFIG_SHA256 = "e4cc03b1925e714f00aac540700b1a36f103c53fe4e48aef04fdfd33df8f00fa"
_PROBE_CANON_FIELDS = ("id", "level", "category", "family", "prompt", "expect", "reference")

_TOKEN_SPACE = TokenSpace()
_OPTIONS_BY_POINT: Dict[str, Tuple[str, ...]] = {
    p.name: tuple(p.options) for p in DEFAULT_DECISION_POINTS
}
_OPTION_ORDER = {name: {opt: i for i, opt in enumerate(opts)}
                 for name, opts in _OPTIONS_BY_POINT.items()}

_D_RE = re.compile(r"<D:([A-Z_]+)=([A-Z0-9_]+)>")
_V_RE = re.compile(r"<V:([A-Z]+(?:=[A-Z_]+)?)>")


def freeze_probe(tasks_dir: str | Path | None = None) -> Dict[str, Any]:
    """复算冻结 30 题探针的逐题/整集/源文件/解码配置 sha256。

    逐题 sha256 = sha256(canonical_json({id, level, category, family, prompt,
    expect, reference})，``ensure_ascii=False, sort_keys=True, separators=(',', ':')``)；
    整集 sha256 = sha256(逐题 canonical_json 行按题集顺序以 ``\\n`` 连接 + 末尾 ``\\n``)；
    源文件 sha256 = ``L1.json`` 字节按 CRLF→LF 归一化后的 sha256（跨平台检出稳定）。
    """
    root = Path(tasks_dir) if tasks_dir else REPO / "data" / "eval" / "ladder"
    l1 = root / "L1.json"
    raw = l1.read_bytes().replace(b"\r\n", b"\n")
    items = json.loads(raw.decode("utf-8"))[:PROBE_N]
    canon_lines: List[str] = []
    per_q: List[Dict[str, str]] = []
    for t in items:
        canon = json.dumps({k: t.get(k, "") for k in _PROBE_CANON_FIELDS},
                           ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        canon_lines.append(canon)
        per_q.append({"id": str(t.get("id", "")),
                      "sha256": hashlib.sha256(canon.encode("utf-8")).hexdigest()})
    cfg = dict(PROBE_DECODE)
    cfg["prompt_template"] = PROBE_PROMPT_TEMPLATE
    return {
        "source": str(l1),
        "source_file_sha256": hashlib.sha256(raw).hexdigest(),
        "n": len(items),
        "ids": [q["id"] for q in per_q],
        "per_question_sha256": per_q,
        "set_sha256": hashlib.sha256(("\n".join(canon_lines) + "\n").encode("utf-8")).hexdigest(),
        "decode_config": cfg,
        "decode_config_sha256": hashlib.sha256(json.dumps(
            cfg, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }


# ===========================================================================
# 通用小工具
# ===========================================================================
def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> Dict[str, Any]:
    """Wilson 95% 区间（与 demo/eval_ladder.py 同式）；n=0 返回全 0 不抛异常。"""
    k = int(k)
    n = int(n)
    if n <= 0:
        return {"k": k, "n": 0, "rate": 0.0, "low": 0.0, "high": 0.0}
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {
        "k": k, "n": n, "rate": p,
        "low": max(0.0, center - half),
        "high": min(1.0, center + half),
    }


def _json_safe(x: Any) -> Any:
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def _read_json_or_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """读 JSON（list / dict）或 JSONL / CSV，统一返回记录列表。

    JSON dict 若含 ``per_decision`` / ``decisions`` / ``records`` / ``rows`` /
    ``items`` 则取该列表；否则当作单条记录。CSV 会把形似 JSON 的单元解析回对象。
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到输入文件: {p}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        out: List[Dict[str, Any]] = []
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                rec: Dict[str, Any] = {}
                for k, v in row.items():
                    if k is None:
                        continue
                    v = "" if v is None else str(v).strip()
                    if v[:1] in "[{":
                        try:
                            rec[k] = json.loads(v)
                            continue
                        except json.JSONDecodeError:
                            pass
                    rec[k] = v
                out.append(rec)
        return out
    text = p.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    # JSONL：每行一个完整对象（dict 跨行时退回落 JSON 整体解析）
    if suffix == ".jsonl":
        out = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{lineno} 不是合法 JSON: {exc}") from None
            if not isinstance(obj, dict):
                raise ValueError(f"{p}:{lineno} 不是 JSON 对象")
            out.append(obj)
        return out
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        # 后缀不是 .jsonl 但内容是逐行 JSON
        out = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{lineno} 不是合法 JSON: {exc}") from None
            if isinstance(rec, dict):
                out.append(rec)
        if out:
            return out
        raise
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    if isinstance(obj, dict):
        for key in ("per_decision", "records", "rows", "items", "data"):
            val = obj.get(key)
            if isinstance(val, list) and all(isinstance(r, dict) for r in val):
                return val
        return [obj]
    raise ValueError(f"{p}: 顶层不是对象或数组")


def _eval_rows(payload: Mapping[str, Any], level: str = "", limit: int = 0) -> List[Dict[str, Any]]:
    """从评测 JSON 里抽出逐题行（``L1_rows`` / ``L3_rows`` …），可按层与前 N 条截取。"""
    rows: List[Dict[str, Any]] = []
    for key, val in payload.items():
        if key.endswith("_rows") and isinstance(val, list):
            lv = key[:-5].upper()
            if level and lv != level.upper():
                continue
            for r in val:
                if isinstance(r, dict):
                    row = dict(r)
                    row.setdefault("level", lv)
                    rows.append(row)
    if level and not rows:
        # 也兼容没有 *_rows 包装、直接是列表的情况
        for key in ("per_decision", "records", "rows", "items"):
            val = payload.get(key)
            if isinstance(val, list) and all(isinstance(r, dict) for r in val):
                for r in val:
                    if str(r.get("level", "")).upper() == level.upper():
                        rows.append(dict(r))
    if limit and limit > 0:
        rows = rows[:limit]
    return rows


def _load_payload(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return obj if isinstance(obj, dict) else {}


# ===========================================================================
# 面板 1a：决策 token 准确率（teacher-forced 预测表）
# ===========================================================================
_SCORE_KEYS = ("scores", "logits", "probs", "probabilities", "option_scores")


def _option_from_pred(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    m = _D_RE.fullmatch(s)
    if m:
        return f"{m.group(1)}={m.group(2)}"
    return s


def normalize_decision_record(rec: Mapping[str, Any], idx: int = 0) -> Dict[str, Any]:
    """把一条预测记录归一为 ``{point, gold, pred, scores, source_index}``。

    必填：``point``（``decision_point`` / ``decision`` 别名）与 ``gold``
    （``label`` / ``gold_option`` / ``target`` / ``gold_token`` 别名）。
    预测：``pred``（``prediction`` / ``pred_option`` / ``pred_token`` 别名），
    或 ``scores``/``logits``/``probs``/``probabilities`` 字典（键为选项名或
    ``<D:P=O>`` 全 token）。缺预测记 ``pred=None``（按答错计，并单独计数）。
    """
    point = rec.get("point", rec.get("decision_point", rec.get("decision")))
    if point is None and isinstance(rec.get("gold_token"), str):
        m = _D_RE.fullmatch(str(rec.get("gold_token")).strip())
        point = m.group(1) if m else None
    if point is None and isinstance(rec.get("pred_token"), str):
        m = _D_RE.fullmatch(str(rec.get("pred_token")).strip())
        point = m.group(1) if m else None
    if point is None or str(point) not in _OPTIONS_BY_POINT:
        raise ValueError(f"第 {idx + 1} 条决策预测缺少合法 point: {point!r}")
    point = str(point)
    options = _OPTIONS_BY_POINT[point]

    gold_raw = rec.get("gold", rec.get("label", rec.get("gold_option",
               rec.get("target", rec.get("gold_token")))))
    if gold_raw is None:
        raise ValueError(f"第 {idx + 1} 条决策预测缺少 gold：{rec!r}")
    gold = _option_from_pred(gold_raw)
    if gold is not None and gold.startswith(point + "="):
        gold = gold.split("=", 1)[1]
    if gold not in options:
        raise ValueError(f"第 {idx + 1} 条决策预测 gold={gold_raw!r} 不在 {point} 合法选项 {list(options)}")

    pred = _option_from_pred(rec.get("pred", rec.get("prediction",
                                 rec.get("pred_option", rec.get("pred_token")))))
    if pred is not None and pred.startswith(point + "="):
        pred = pred.split("=", 1)[1]
    # 同样接受 <D:P=O> 形式（上面 _option_from_pred 已转成 P=O）

    scores: Optional[Dict[str, float]] = None
    for key in _SCORE_KEYS:
        raw = rec.get(key)
        if isinstance(raw, Mapping):
            parsed: Dict[str, float] = {}
            for k, v in raw.items():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isnan(fv):
                    continue
                ks = _option_from_pred(k) or ""
                if ks.startswith(point + "="):
                    ks = ks.split("=", 1)[1]
                if ks in options:
                    parsed[ks] = fv
            if parsed:
                scores = parsed
                break
        elif isinstance(raw, (list, tuple)) and len(raw) == len(options):
            try:
                parsed = {opt: float(v) for opt, v in zip(options, raw)}
            except (TypeError, ValueError):
                parsed = {}
            if parsed:
                scores = parsed
                break
    if pred is None and scores is not None:
        # 合法选项集合内 argmax；并列按 TokenSpace 选项顺序取第一个（顺序即优先级）
        pred = max(options, key=lambda o: (scores.get(o, float("-inf")), -_OPTION_ORDER[point][o]))
    return {
        "point": point, "gold": gold, "pred": pred, "scores": scores,
        "source_index": idx,
    }


def _verdict_accuracy(acc: float, baseline: float, wilson: Mapping[str, Any], n: int) -> str:
    if n < LOW_POWER_SUPPORT:
        return "low_power"
    if acc <= baseline:
        return "fail_zero_signal"
    if float(wilson.get("low", 0.0)) > baseline:
        return "pass"
    return "unknown"


def compute_panel1a(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """面板 1a：teacher-forced 决策预测表 → 逐点/总体指标。"""
    norm: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        norm.append(normalize_decision_record(rec, i))

    by_point: Dict[str, List[Dict[str, Any]]] = OrderedDict()
    for point in _OPTIONS_BY_POINT:  # 固定顺序；只输出有样本的点
        sel = [r for r in norm if r["point"] == point]
        if sel:
            by_point[point] = sel

    per_point: Dict[str, Any] = {}
    total_n = total_correct = 0
    total_majority_hit = 0
    minority_hits_total = minority_support_total = 0
    macro_acc: List[float] = []
    macro_majority: List[float] = []
    macro_uniform: List[float] = []
    uniform_micro_num = 0.0
    global_counts: Counter = Counter()
    low_power_points: List[str] = []
    minority_recalls_all: List[float] = []

    for point, sel in by_point.items():
        options = _OPTIONS_BY_POINT[point]
        n = len(sel)
        correct = sum(1 for r in sel if r["pred"] == r["gold"])
        acc = correct / n if n else 0.0
        wilson = wilson_interval(correct, n)
        gold_counts = Counter(r["gold"] for r in sel)
        pred_counts = Counter(r["pred"] for r in sel if r["pred"] is not None)
        for r in sel:
            global_counts[(point, r["gold"])] += 1
        # 多数类选项：出现最多的 gold；并列按 TokenSpace 选项顺序取第一个
        majority_option = max(options, key=lambda o: (gold_counts.get(o, 0), -_OPTION_ORDER[point][o]))
        majority_hit = gold_counts.get(majority_option, 0)
        majority_baseline = majority_hit / n if n else 0.0
        # 少数类：除多数类之外的合法选项
        minority_options = [o for o in options if o != majority_option]
        per_option: Dict[str, Any] = {}
        minority_hits = minority_support = 0
        recalls: List[float] = []
        for o in options:
            sup = gold_counts.get(o, 0)
            hit = sum(1 for r in sel if r["gold"] == o and r["pred"] == o)
            rec = (hit / sup) if sup else None
            per_option[o] = {
                "support": sup, "correct": hit, "recall": rec,
                "is_majority_option": o == majority_option,
            }
            if o in minority_options and sup > 0:
                recalls.append(hit / sup)
                minority_hits += hit
                minority_support += sup
        minority_recall_macro = (sum(recalls) / len(recalls)) if recalls else None
        minority_recall_micro = (minority_hits / minority_support) if minority_support else None
        uniform_random = 1.0 / len(options)
        verdict = _verdict_accuracy(acc, majority_baseline, wilson, n)
        if verdict == "low_power":
            low_power_points.append(point)
            # 低样本点不得以任何形式写成 pass：原样保留 low_power
        per_point[point] = {
            "n": n, "correct": correct, "accuracy": acc,
            "wilson95": wilson,
            "macro_accuracy_contribution": acc,
            "majority_option": f"<D:{point}={majority_option}>",
            "majority_class_baseline": majority_baseline,
            "majority_class_hit": majority_hit,
            "uniform_random_by_point": uniform_random,
            "minority_options": minority_options,
            "minority_class_recall_macro": minority_recall_macro,
            "minority_class_recall_micro": minority_recall_micro,
            "minority_support": minority_support,
            "per_option": per_option,
            "gold_counts": dict(gold_counts),
            "pred_counts": dict(pred_counts),
            "low_power": n < LOW_POWER_SUPPORT,
            "verdict": verdict,
        }
        total_n += n
        total_correct += correct
        total_majority_hit += majority_hit
        minority_hits_total += minority_hits
        minority_support_total += minority_support
        macro_acc.append(acc)
        macro_majority.append(majority_baseline)
        macro_uniform.append(uniform_random)
        uniform_micro_num += n * uniform_random
        if minority_recall_macro is not None:
            minority_recalls_all.append(minority_recall_macro)

    n_points = len(per_point)
    micro_acc = (total_correct / total_n) if total_n else 0.0
    macro_acc_v = (sum(macro_acc) / n_points) if n_points else 0.0
    macro_majority_v = (sum(macro_majority) / n_points) if n_points else 0.0
    macro_uniform_v = (sum(macro_uniform) / n_points) if n_points else 0.0
    micro_uniform_v = (uniform_micro_num / total_n) if total_n else 0.0
    if global_counts:
        (gm_point, gm_opt), gm_hit = global_counts.most_common(1)[0]
        global_majority = {
            "option": f"<D:{gm_point}={gm_opt}>",
            "count": gm_hit,
            "baseline": (gm_hit / total_n) if total_n else 0.0,
        }
    else:
        global_majority = {"option": None, "count": 0, "baseline": 0.0}

    micro_wilson = wilson_interval(total_correct, total_n)
    minority_recall_macro_all = (
        sum(minority_recalls_all) / len(minority_recalls_all)) if minority_recalls_all else None
    minority_recall_micro_all = (
        minority_hits_total / minority_support_total) if minority_support_total else None
    if low_power_points:
        overall_verdict = "low_power"
    else:
        overall_verdict = _verdict_accuracy(micro_acc, macro_majority_v, micro_wilson, total_n)

    missing_pred = sum(1 for r in norm if r["pred"] is None)
    return {
        "panel": "1a_decision_teacher_forced",
        "schema_version": SCHEMA_VERSION,
        "n": total_n,
        "n_points": n_points,
        "correct": total_correct,
        "accuracy_micro": micro_acc,
        "accuracy_macro": macro_acc_v,
        "wilson95_micro": micro_wilson,
        "majority_class_baseline_macro": macro_majority_v,
        "majority_class_baseline_micro": (total_majority_hit / total_n) if total_n else 0.0,
        "global_majority_class": global_majority,
        "uniform_random_by_point_macro": macro_uniform_v,
        "uniform_random_by_point_micro": micro_uniform_v,
        "minority_class_recall_macro": minority_recall_macro_all,
        "minority_class_recall_micro": minority_recall_micro_all,
        "low_power_support_threshold": LOW_POWER_SUPPORT,
        "low_power_points": low_power_points,
        "low_power": bool(low_power_points) or total_n < LOW_POWER_SUPPORT,
        "missing_prediction_count": missing_pred,
        "verdict": overall_verdict,
        "per_point": per_point,
        "notes": [
            "teacher-forced：每个 <D:POINT=OPTION> 位置给定预测/打分，按合法选项集合取 top-1；"
            "并列按 TokenSpace 选项顺序取第一个。",
            f"support < {LOW_POWER_SUPPORT} 的决策点标 low_power，不作为 pass 依据。",
            "few-shot/多类）：minority = 该点 gold 中除多数类外的合法选项；macro 为各少数类 "
            "recall 的均值，micro 为少数类合计命中/合计 support。",
        ],
    }


# ===========================================================================
# 面板 1b：自由生成
# ===========================================================================
def normalize_generation_record(rec: Mapping[str, Any], idx: int = 0) -> Dict[str, Any]:
    """归一一条自由生成记录。

    文本：``generated_text`` / ``text`` / ``generated`` / ``raw_text``。
    总 token（子词口径）：``total_tokens`` / ``generated_tokens`` / ``tokens`` / ``n_tokens``。
    合法决策精确匹配的真值：``gold_decisions`` / ``expected_decisions`` /
    ``gold_tokens``（字符串列表或 ``<D:…>`` 文本）；也可给 ``decisions`` 字典
    （按 TokenSpace 默认选项顺序渲染成 token 列表）。
    """
    text = rec.get("generated_text", rec.get("text", rec.get("generated", rec.get("raw_text", ""))))
    text = "" if text is None else str(text)
    total_tokens = None
    for key in ("total_tokens", "generated_tokens", "tokens", "n_tokens"):
        raw = rec.get(key)
        if isinstance(raw, bool):
            continue
        if isinstance(raw, (int, float)) and raw >= 0:
            total_tokens = int(raw)
            break
        if isinstance(raw, str) and raw.strip().isdigit():
            total_tokens = int(raw.strip())
            break
    gold_raw = rec.get("gold_decisions", rec.get("expected_decisions", rec.get("gold_tokens")))
    gold_tokens: Optional[List[str]] = None
    if isinstance(gold_raw, Mapping):
        gold_tokens = []
        for point in _OPTIONS_BY_POINT:
            if point in gold_raw:
                gold_tokens.append(f"<D:{point}={gold_raw[point]}>")
    elif isinstance(gold_raw, (list, tuple)):
        gold_tokens = [str(x).strip() for x in gold_raw if str(x).strip()]
    elif isinstance(gold_raw, str):
        gold_tokens = _D_RE.findall(gold_raw)
        gold_tokens = [f"<D:{p}={o}>" for p, o in gold_tokens]
    return {
        "text": text, "total_tokens": total_tokens, "gold_tokens": gold_tokens,
        "source_index": idx, "id": rec.get("id", rec.get("task_id")),
    }


def compute_panel1b(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """面板 1b：自由生成序列的决策密度、合法率与精确匹配率。"""
    norm = [normalize_generation_record(r, i) for i, r in enumerate(records)]
    n = len(norm)
    total_tokens = 0
    tasks_with_tokens = 0
    decision_count = 0
    legal_count = 0
    illegal_examples: List[str] = []
    per_task_density: List[float] = []
    exact_match_n = exact_match_hit = 0
    per_task: List[Dict[str, Any]] = []

    for r in norm:
        found = _D_RE.findall(r["text"])
        found_tokens = [f"<D:{p}={o}>" for p, o in found]
        legal = []
        for tok, (p, o) in zip(found_tokens, found):
            try:
                _TOKEN_SPACE.decision(p, o)
                legal.append(tok)
            except ParseError:
                if len(illegal_examples) < 10:
                    illegal_examples.append(tok)
        cnt = len(found_tokens)
        decision_count += cnt
        legal_count += len(legal)
        if r["total_tokens"] is not None:
            total_tokens += r["total_tokens"]
            tasks_with_tokens += 1
            if r["total_tokens"] > 0:
                per_task_density.append(cnt / r["total_tokens"])
        exact = None
        if r["gold_tokens"] is not None:
            exact_match_n += 1
            exact = (legal == r["gold_tokens"])
            if exact:
                exact_match_hit += 1
        per_task.append({
            "id": r["id"],
            "decision_tokens": cnt,
            "legal_decision_tokens": len(legal),
            "total_tokens": r["total_tokens"],
            "density": (cnt / r["total_tokens"]) if (r["total_tokens"] or 0) > 0 else None,
            "exact_match": exact,
        })

    density_pooled = (decision_count / total_tokens) if total_tokens else None
    density_mean = (sum(per_task_density) / len(per_task_density)) if per_task_density else None
    return {
        "panel": "1b_decision_free_generation",
        "schema_version": SCHEMA_VERSION,
        "n": n,
        "tasks_with_total_tokens": tasks_with_tokens,
        "total_tokens": total_tokens,
        "decision_token_count": decision_count,
        "legal_decision_token_count": legal_count,
        "tasks_with_decision_tokens": sum(1 for r in norm if _D_RE.search(r["text"])),
        "decision_density_pooled": density_pooled,
        "decision_density_mean_per_task": density_mean,
        "decision_density_policy": (
            "subword-token 口径：<D:…> 出现次数 / 模型生成的子词总 token 数"
            "（total_tokens 取评测输出自带的 tokens/generated_tokens 字段，"
            "不是序列规范里按段计数的 decision_density）"
        ),
        "legal_decision_rate": (legal_count / decision_count) if decision_count else None,
        "illegal_decision_examples": illegal_examples,
        "exact_match_n": exact_match_n,
        "exact_match_hit": exact_match_hit,
        "legal_decision_exact_match_rate": (exact_match_hit / exact_match_n) if exact_match_n else None,
        "per_task": per_task,
    }


def build_contrast(panel1a: Optional[Mapping[str, Any]],
                   panel1b: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """区分「teacher-forced 会、自由生成不吐」。"""
    if not panel1a or not panel1b:
        return None
    tf_acc = float(panel1a.get("accuracy_micro") or 0.0)
    tf_base = float(panel1a.get("majority_class_baseline_macro") or 0.0)
    tf_above = tf_acc > tf_base
    free_tokens = int(panel1b.get("decision_token_count") or 0)
    free_density = panel1b.get("decision_density_pooled")
    free_emits = free_tokens > 0
    if tf_above and not free_emits:
        label = "teacher_forced_knows_free_generation_silent"
        statement = (
            "teacher-forced 决策准确率高于多数类基线，但冻结探针自由生成未吐出任何 <D:…> token："
            "“会读不会吐”，优先查课程切换时机/生成曝光，而非表征完全缺失。")
    elif tf_above and free_emits:
        label = "both_signal"
        statement = "teacher-forced 与自由生成均有决策信号；需看 1b 精确匹配率是否达用。"
    elif not tf_above and not free_emits:
        label = "both_weak"
        statement = "teacher-forced 未超多数类基线且自由生成不吐决策 token：先查探针判别力与表征。"
    else:
        label = "free_emits_without_teacher_forced"
        statement = "自由生成吐了决策 token 但 teacher-forced 未超基线：检查预测表/对齐口径。"
    return {
        "label": label,
        "teacher_forced_accuracy_micro": tf_acc,
        "teacher_forced_majority_baseline_macro": tf_base,
        "teacher_forced_above_baseline": tf_above,
        "free_generation_decision_tokens": free_tokens,
        "free_generation_density_pooled": free_density,
        "free_generation_emits": free_emits,
        "statement": statement,
    }


# ===========================================================================
# 面板 2：验证 token 校准度
# ===========================================================================
def _normalize_vcode(value: Any, *, strict: bool = True) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    m = _V_RE.fullmatch(s)
    if m:
        s = m.group(1)
    elif s.startswith("<V:") and s.endswith(">"):
        s = s[3:-1]
    if s in OBSERVABLE_VALIDATION_CODES:
        return s
    if strict:
        raise ValueError(f"不在 3 个可观测验证类中的标签/预测: {value!r}")
    return "ERR=CHECKER_FAIL"


def _extract_probs(rec: Mapping[str, Any]) -> Optional[Dict[str, float]]:
    raw = None
    for key in ("validation_probs", "probs", "probabilities", "scores", "probs_dict"):
        if isinstance(rec.get(key), Mapping):
            raw = rec[key]
            break
    if raw is not None:
        vals: Dict[str, float] = {}
        for k, v in raw.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isnan(fv) or math.isinf(fv) or fv < 0:
                raise ValueError(f"概率非法: {k}={v!r}")
            try:
                ck = _normalize_vcode(k, strict=True)
            except ValueError:
                continue
            if ck is not None:
                vals[ck] = fv
        if vals:
            total = sum(vals.values())
            if total <= 0:
                raise ValueError(f"概率和为 0: {dict(raw)!r}")
            return {c: vals.get(c, 0.0) / total for c in OBSERVABLE_VALIDATION_CODES}
    # 铺平字段：p_pass / p_runtime / p_checker_fail
    flat = {
        "PASS": rec.get("p_pass", rec.get("prob_pass")),
        "ERR=RUNTIME": rec.get("p_runtime", rec.get("p_err_runtime")),
        "ERR=CHECKER_FAIL": rec.get("p_checker_fail", rec.get("p_err_checker_fail")),
    }
    if any(v is not None for v in flat.values()):
        vals = {}
        for c, v in flat.items():
            if v is None:
                vals[c] = 0.0
            else:
                fv = float(v)
                if math.isnan(fv) or math.isinf(fv) or fv < 0:
                    raise ValueError(f"概率非法: {c}={v!r}")
                vals[c] = fv
        total = sum(vals.values())
        if total <= 0:
            raise ValueError("概率和为 0")
        return {c: vals[c] / total for c in OBSERVABLE_VALIDATION_CODES}
    return None


def normalize_validation_record(rec: Mapping[str, Any], idx: int = 0) -> Dict[str, Any]:
    """归一一条验证校准记录。

    - 真实标签 ``gold``：显式 ``gold``/``label``/``true_label``/``gold_label``；
      否则由 ``semantic_ok``（真值 PASS）推导（False 时：``check_pass is False`` →
      ``ERR=RUNTIME``，否则 ``ERR=CHECKER_FAIL``）；否则用 ``validation_code``
      （decisions.jsonl 的真实观测码）；否则由 ``final_ok`` 推导。
    - 概率：``probs``/``probabilities``/``scores``/``validation_probs`` 或
      ``p_pass``/``p_runtime``/``p_checker_fail``（归一化到和为 1）。
    - 预测 token：``pred``/``prediction``/``pred_validation``/``pred_token``，
      或生成文本里最后一个 ``<V:…>``；``validation_token_text`` 与
      ``validation_code`` **不**当作模型预测（decisions.jsonl 里它们是真实观测）。
    """
    gold_raw = rec.get("gold", rec.get("label", rec.get("true_label", rec.get("gold_label"))))
    if gold_raw is not None:
        gold = _normalize_vcode(gold_raw)
    elif "semantic_ok" in rec and rec.get("semantic_ok") is not None:
        if bool(rec.get("semantic_ok")):
            gold = "PASS"
        elif rec.get("check_pass") is False:
            gold = "ERR=RUNTIME"
        else:
            gold = "ERR=CHECKER_FAIL"
    elif rec.get("validation_code") is not None:
        gold = _normalize_vcode(rec.get("validation_code"))
    elif rec.get("final_ok") is not None:
        gold = "PASS" if bool(rec.get("final_ok")) else "ERR=CHECKER_FAIL"
    else:
        gold = None
    if gold is None:
        raise ValueError(f"第 {idx + 1} 条验证校准记录缺少真值标签")

    probs = _extract_probs(rec)
    pred_token_raw = None
    for key in ("pred", "prediction", "pred_validation", "pred_token"):
        if rec.get(key) is not None:
            pred_token_raw = rec.get(key)
            break
    if pred_token_raw is None:
        text = rec.get("text", rec.get("generated_text", rec.get("generated")))
        if isinstance(text, str) and text:
            hits = _V_RE.findall(text)
            if hits:
                pred_token_raw = hits[-1]
    pred_token = _normalize_vcode(pred_token_raw, strict=False) if pred_token_raw is not None else None
    pred_from_probs = None
    if probs is not None:
        pred_from_probs = max(OBSERVABLE_VALIDATION_CODES,
                              key=lambda c: (probs[c], -OBSERVABLE_VALIDATION_CODES.index(c)))
    return {
        "gold": gold, "probs": probs,
        "pred_token": pred_token, "pred_from_probs": pred_from_probs,
        "source_index": idx,
    }


def _equal_freq_bins(items: Sequence[Tuple[float, int]], n_bins: int = ECE_BINS) -> List[List[Tuple[float, int]]]:
    """按 confidence 升序做等频分箱（numpy.array_split 口径：前 rem 个箱多 1 条）。"""
    ordered = sorted(enumerate(items), key=lambda kv: (kv[1][0], kv[0]))
    ordered_items = [it for _, it in ordered]
    n = len(ordered_items)
    if n == 0:
        return []
    base, rem = divmod(n, n_bins)
    bins: List[List[Tuple[float, int]]] = []
    idx = 0
    for b in range(n_bins):
        size = base + (1 if b < rem else 0)
        if size <= 0:
            continue
        bins.append(ordered_items[idx:idx + size])
        idx += size
    return bins


def compute_panel2(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """面板 2：验证 token 校准度（10 等频 ECE / Brier / 失败召回 / 盲 PASS / PASS P/R）。"""
    norm = [normalize_validation_record(r, i) for i, r in enumerate(records)]
    n = len(norm)
    gold_counts = Counter(r["gold"] for r in norm)

    with_probs = [r for r in norm if r["probs"] is not None]
    n_probs = len(with_probs)
    ece = brier = brier_pass = None
    bins_out: List[Dict[str, Any]] = []
    if n_probs:
        conf_items: List[Tuple[float, int]] = []
        brier_sum = 0.0
        brier_pass_sum = 0.0
        for r in with_probs:
            p = r["probs"]
            pred = r["pred_from_probs"]
            conf = max(p.values())
            correct = 1 if pred == r["gold"] else 0
            conf_items.append((conf, correct))
            brier_sum += sum((p[c] - (1.0 if r["gold"] == c else 0.0)) ** 2
                             for c in OBSERVABLE_VALIDATION_CODES)
            brier_pass_sum += (p["PASS"] - (1.0 if r["gold"] == "PASS" else 0.0)) ** 2
        ece_sum = 0.0
        for bi, bucket in enumerate(_equal_freq_bins(conf_items, ECE_BINS)):
            cnt = len(bucket)
            conf_mean = sum(c for c, _ in bucket) / cnt
            acc = sum(a for _, a in bucket) / cnt
            gap = abs(acc - conf_mean)
            ece_sum += (cnt / n_probs) * gap
            bins_out.append({
                "bin": bi, "count": cnt,
                "confidence_mean": conf_mean, "accuracy": acc, "gap": gap,
                "range_low": min(c for c, _ in bucket),
                "range_high": max(c for c, _ in bucket),
            })
        ece = ece_sum
        brier = brier_sum / n_probs
        brier_pass = brier_pass_sum / n_probs

    # 预测标签：有概率时用概率 argmax（校准口径），否则用显式/文本预测 token
    preds: List[Tuple[str, str]] = []
    for r in norm:
        pred = r["pred_from_probs"] if r["probs"] is not None else r["pred_token"]
        if pred is not None:
            preds.append((r["gold"], pred))
    n_pred = len(preds)

    def _ratio(num: int, den: int) -> Optional[float]:
        return (num / den) if den > 0 else None

    fail_total = sum(1 for g, _ in preds if g != "PASS")
    fail_hit = sum(1 for g, p in preds if g != "PASS" and p != "PASS")
    blind = sum(1 for g, p in preds if g != "PASS" and p == "PASS")
    pass_total = sum(1 for g, _ in preds if g == "PASS")
    pass_pred = sum(1 for _, p in preds if p == "PASS")
    pass_tp = sum(1 for g, p in preds if g == "PASS" and p == "PASS")

    err_total = int(gold_counts.get("ERR=RUNTIME", 0) + gold_counts.get("ERR=CHECKER_FAIL", 0))
    reliability = "仅方向参考" if err_total < ERR_RELIABILITY_MIN else "ok"
    return {
        "panel": "2_validation_calibration",
        "schema_version": SCHEMA_VERSION,
        "n": n,
        "n_with_probs": n_probs,
        "n_without_probs": n - n_probs,
        "n_with_prediction": n_pred,
        "label_counts": {c: int(gold_counts.get(c, 0)) for c in OBSERVABLE_VALIDATION_CODES},
        "prediction_counts": dict(Counter(p for _, p in preds)),
        "ece": ece,
        "ece_bins": ECE_BINS,
        "ece_binning": "equal-frequency by top-1 confidence (ascending; first rem bins +1)",
        "brier_multiclass": brier,
        "brier_pass_binary": brier_pass,
        "failure_recall": _ratio(fail_hit, fail_total),
        "failure_total": fail_total,
        "failure_predicted_as_failure": fail_hit,
        "blind_pass_count": blind,
        "blind_pass_rate_over_failures": _ratio(blind, fail_total),
        "blind_pass_rate_overall": _ratio(blind, n_pred),
        "pass_precision": _ratio(pass_tp, pass_pred),
        "pass_recall": _ratio(pass_tp, pass_total),
        "pass_true_positive": pass_tp,
        "pass_gold_total": pass_total,
        "pass_pred_total": pass_pred,
        "err_total": err_total,
        "err_reliability_min": ERR_RELIABILITY_MIN,
        "err_reliability": reliability,
        "bins": bins_out,
        "notes": [
            "校准指标只在带预测概率的样本上算；没有概率的日志只出标签分布与可用的预测/盲 PASS。",
            "盲 PASS = 真实非 PASS 但预测/生成 PASS；分母同时给真实失败数与全部有预测样本数。",
            "决策日志里的 validation_code/validation_token_text 是真实观测标签，不当模型预测。",
            f"ERR 合计 {err_total} < {ERR_RELIABILITY_MIN} 时标注“仅方向参考”。"
            if err_total < ERR_RELIABILITY_MIN else
            f"ERR 合计 {err_total} ≥ {ERR_RELIABILITY_MIN}，校准数字可作正式参考。",
        ],
    }


# ===========================================================================
# 面板 3：修复样本 edit-level F1
# ===========================================================================
_WS_RE = re.compile(r"[ \t]+")


def normalize_code_whitespace(code: Any) -> str:
    """空白归一：CRLF/CR→LF；行内空格/tab 折叠为单空格；每行 strip；去首尾空行。"""
    s = "" if code is None else str(code)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS_RE.sub(" ", ln).strip() for ln in s.split("\n")]
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def tokenize_code(code: Any) -> List[str]:
    """空白归一后按空白切 token（非空白串为一个 token）。"""
    norm = normalize_code_whitespace(code)
    return norm.split() if norm else []


def extract_edit_ops(pre_code: Any, post_code: Any) -> List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]:
    """token 级 edit 操作：``(op_type, pre_tokens, post_tokens)`` 的有序列表。"""
    a = tokenize_code(pre_code)
    b = tokenize_code(post_code)
    ops: List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag == "delete":
            ops.append(("delete", tuple(a[i1:i2]), ()))
        elif tag == "insert":
            ops.append(("insert", (), tuple(b[j1:j2])))
        elif tag == "replace":
            ops.append(("replace", tuple(a[i1:i2]), tuple(b[j1:j2])))
    return ops


def _prf(matched: int, n_pred: int, n_gold: int) -> Tuple[float, float, float]:
    """P/R/F1；pred 与 gold 都为空视为完全正确(1,1,1)，任一侧为空另一侧非空记 0。"""
    if n_pred == 0 and n_gold == 0:
        return 1.0, 1.0, 1.0
    if n_pred == 0 or n_gold == 0:
        return 0.0, 0.0, 0.0
    p = matched / n_pred
    r = matched / n_gold
    f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f


def _matched_ops(pred_ops: Sequence[Tuple[str, Tuple[str, ...], Tuple[str, ...]]],
                 gold_ops: Sequence[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]) -> int:
    return sum((Counter(pred_ops) & Counter(gold_ops)).values())


def _normalize_pair_record(rec: Mapping[str, Any], idx: int) -> Dict[str, Any]:
    pre = rec.get("pre_code")
    gold = rec.get("gold_post_code", rec.get("gold_code"))
    gen = rec.get("generated_post_code", rec.get("pred_code",
                 rec.get("generated_code", rec.get("prediction"))))
    if pre is None or gold is None:
        raise ValueError(f"第 {idx + 1} 条配对样本缺少 pre_code 或 gold_post_code")
    if gen is None:
        raise ValueError(f"第 {idx + 1} 条配对样本缺少 generated_post_code（或其别名）")
    return {
        "pre_code": str(pre), "gold_post_code": str(gold),
        "generated_post_code": str(gen),
        "family": str(rec.get("family") or rec.get("template_family") or "unfiled"),
        "sample_id": rec.get("sample_id", rec.get("id")),
    }


def _aggregate_edit_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if not n:
        return {
            "n": 0, "micro_precision": None, "micro_recall": None, "micro_f1": None,
            "macro_precision": None, "macro_recall": None, "macro_f1": None,
            "normalized_exact_match_n": 0, "normalized_exact_match_hit": 0,
            "normalized_exact_match_rate": None,
            "pred_ops_total": 0, "gold_ops_total": 0, "matched_ops_total": 0,
        }
    matched_total = sum(r["matched_ops"] for r in rows)
    pred_total = sum(r["pred_ops_count"] for r in rows)
    gold_total = sum(r["gold_ops_count"] for r in rows)
    mp, mr, mf = _prf(matched_total, pred_total, gold_total)
    macro_p = sum(r["precision"] for r in rows) / n
    macro_r = sum(r["recall"] for r in rows) / n
    macro_f = sum(r["f1"] for r in rows) / n
    ex_hit = sum(1 for r in rows if r["normalized_exact_match"])
    return {
        "n": n,
        "micro_precision": mp, "micro_recall": mr, "micro_f1": mf,
        "macro_precision": macro_p, "macro_recall": macro_r, "macro_f1": macro_f,
        "normalized_exact_match_n": n,
        "normalized_exact_match_hit": ex_hit,
        "normalized_exact_match_rate": ex_hit / n,
        "pred_ops_total": pred_total, "gold_ops_total": gold_total,
        "matched_ops_total": matched_total,
    }


def compute_panel3(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """面板 3：配对修复样本的 edit-level micro/macro P/R/F1 与逐族汇总。"""
    norm = [_normalize_pair_record(r, i) for i, r in enumerate(records)]
    rows: List[Dict[str, Any]] = []
    for i, r in enumerate(norm):
        pred_ops = extract_edit_ops(r["pre_code"], r["generated_post_code"])
        gold_ops = extract_edit_ops(r["pre_code"], r["gold_post_code"])
        matched = _matched_ops(pred_ops, gold_ops)
        p, rec_v, f = _prf(matched, len(pred_ops), len(gold_ops))
        exact = (normalize_code_whitespace(r["generated_post_code"])
                 == normalize_code_whitespace(r["gold_post_code"]))
        rows.append({
            "sample_id": r["sample_id"], "family": r["family"],
            "source_index": i,
            "pred_ops_count": len(pred_ops), "gold_ops_count": len(gold_ops),
            "matched_ops": matched, "precision": p, "recall": rec_v, "f1": f,
            "normalized_exact_match": exact,
        })
    families: Dict[str, Any] = OrderedDict()
    for fam in sorted({r["family"] for r in rows}):
        families[fam] = _aggregate_edit_stats([r for r in rows if r["family"] == fam])
    out = {
        "panel": "3_repair_edit_f1",
        "schema_version": SCHEMA_VERSION,
        "normalization": (
            "CRLF/CR→LF；行内连续空格/tab→单空格；每行 strip；去首尾空行；"
            "切 token=空白分割的连续非空白串；opcodes=SequenceMatcher(autojunk=False)"
        ),
        "op_types": ["insert", "delete", "replace"],
        "op_match_rule": "按 (op_type, pre_token_span, post_token_span) 做多重集合精确匹配",
        "empty_policy": "pred 与 gold 操作都为空记 P=R=F1=1；仅一侧为空记 0",
        "per_sample": rows,
        "by_family": families,
    }
    out.update(_aggregate_edit_stats(rows))
    return out


# ===========================================================================
# Markdown 摘要
# ===========================================================================
def _fmt_pct(x: Any) -> str:
    if x is None:
        return "—"
    try:
        return f"{float(x) * 100:.2f}%"
    except (TypeError, ValueError):
        return str(x)


def render_markdown(result: Mapping[str, Any]) -> str:
    panels = result.get("panels") or {}
    lines: List[str] = []
    lines.append("# LightPrism 三面板诊断摘要（自动生成）")
    lines.append("")
    lines.append(f"- 任务：{result.get('task', 'T-1768')}；schema_version={result.get('schema_version')}")
    lines.append("- 口径与预注册判定树见 `reports/DIAG协议_2026-12.md`。")
    lines.append("")

    p1a = panels.get("1a_decision_teacher_forced")
    if p1a:
        lines.append("## 面板 1a 决策 token 准确率（teacher-forced）")
        lines.append("")
        lines.append(f"- n={p1a['n']}，正确={p1a['correct']}，微平均={_fmt_pct(p1a['accuracy_micro'])}，"
                     f"宏平均={_fmt_pct(p1a['accuracy_macro'])}，Wilson95=[{_fmt_pct(p1a['wilson95_micro']['low'])}, "
                     f"{_fmt_pct(p1a['wilson95_micro']['high'])}]")
        lines.append(f"- 逐点多数类基线（宏）={_fmt_pct(p1a['majority_class_baseline_macro'])}，"
                     f"全局多数类={p1a['global_majority_class']['option']} ({_fmt_pct(p1a['global_majority_class']['baseline'])})，"
                     f"按点均匀随机（宏）={_fmt_pct(p1a['uniform_random_by_point_macro'])}")
        lines.append(f"- 总判定：`{p1a['verdict']}`；low_power 点={p1a['low_power_points'] or '无'}")
        lines.append("")
        lines.append("| 决策点 | n | 正确 | 准确率 | Wilson95 | 多数类基线 | 少数类召回(macro) | 判定 |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---|")
        for point, s in p1a["per_point"].items():
            lines.append(
                f"| {point} | {s['n']} | {s['correct']} | {_fmt_pct(s['accuracy'])} | "
                f"[{_fmt_pct(s['wilson95']['low'])}, {_fmt_pct(s['wilson95']['high'])}] | "
                f"{_fmt_pct(s['majority_class_baseline'])} | "
                f"{_fmt_pct(s['minority_class_recall_macro'])} | `{s['verdict']}` |")
        lines.append("")

    p1b = panels.get("1b_decision_free_generation")
    if p1b:
        lines.append("## 面板 1b 自由生成")
        lines.append("")
        lines.append(f"- n={p1b['n']}，决策 token 总数={p1b['decision_token_count']}，"
                     f"总 token（子词口径）={p1b['total_tokens']}，"
                     f"决策密度 pooled={_fmt_pct(p1b['decision_density_pooled'])}，"
                     f"逐题均值={_fmt_pct(p1b['decision_density_mean_per_task'])}")
        lines.append(f"- 合法决策率={_fmt_pct(p1b['legal_decision_rate'])}，"
                     f"合法决策精确匹配率={_fmt_pct(p1b['legal_decision_exact_match_rate'])}"
                     f"（{p1b['exact_match_hit']}/{p1b['exact_match_n']}）")
        lines.append("")

    p2 = panels.get("2_validation_calibration")
    if p2:
        lines.append("## 面板 2 验证 token 校准度")
        lines.append("")
        lines.append(f"- n={p2['n']}，带概率={p2['n_with_probs']}，带预测={p2['n_with_prediction']}；"
                     f"标签分布={p2['label_counts']}；ERR 合计={p2['err_total']}（{p2['err_reliability']}）")
        lines.append(f"- ECE(10 等频)={p2['ece']}，多类 Brier={p2['brier_multiclass']}，"
                     f"失败召回={_fmt_pct(p2['failure_recall'])}，盲 PASS 率(失败分母)={_fmt_pct(p2['blind_pass_rate_over_failures'])}，"
                     f"PASS precision={_fmt_pct(p2['pass_precision'])}，PASS recall={_fmt_pct(p2['pass_recall'])}")
        lines.append("")

    p3 = panels.get("3_repair_edit_f1")
    if p3:
        lines.append("## 面板 3 修复样本 edit-level F1")
        lines.append("")
        lines.append(f"- n={p3.get('n', 0)}，micro F1={p3.get('micro_f1')}，macro F1={p3.get('macro_f1')}，"
                     f"normalized exact-match={_fmt_pct(p3.get('normalized_exact_match_rate'))}")
        if p3.get("by_family"):
            lines.append("")
            lines.append("| 族 | n | micro P | micro R | micro F1 | macro F1 | exact-match |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for fam, s in p3["by_family"].items():
                lines.append(
                    f"| {fam} | {s['n']} | {_fmt_pct(s['micro_precision'])} | {_fmt_pct(s['micro_recall'])} | "
                    f"{_fmt_pct(s['micro_f1'])} | {_fmt_pct(s['macro_f1'])} | "
                    f"{_fmt_pct(s['normalized_exact_match_rate'])} |")
        lines.append("")

    contrast = result.get("contrast")
    if contrast:
        lines.append("## teacher-forced vs 自由生成对照")
        lines.append("")
        lines.append(f"- `{contrast['label']}`：{contrast['statement']}")
        lines.append("")
    return "\n".join(lines) + "\n"


# ===========================================================================
# 运行入口
# ===========================================================================
def _records_for_1a(path: Optional[str], eval_json: Optional[str]) -> List[Dict[str, Any]]:
    if path:
        recs = _read_json_or_jsonl(path)
        # eval JSON 的 per_decision 嵌套
        return recs
    if eval_json:
        payload = _load_payload(eval_json)
        for key in ("per_decision", "decisions"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
        probe = payload.get("probe")
        if isinstance(probe, dict) and isinstance(probe.get("per_decision"), list):
            return [r for r in probe["per_decision"] if isinstance(r, dict)]
        # 没有任何 per_decision 的评测 JSON：面板 1a 空输入（不伪造预测）
        return []
    return []


def _records_for_eval_rows(path: Optional[str], eval_json: Optional[str],
                           level: str, limit: int) -> List[Dict[str, Any]]:
    target = eval_json or path
    if not target:
        return []
    payload = _load_payload(target)
    if payload:
        rows = _eval_rows(payload, level=level, limit=limit)
        if rows:
            return rows
    recs = _read_json_or_jsonl(target)
    if level:
        recs = [r for r in recs if str(r.get("level", "")).upper() == level.upper()]
    if limit and limit > 0:
        recs = recs[:limit]
    return recs


def run_diagnostics(*, panels: str = "all",
                    decisions: Optional[str] = None,
                    generations: Optional[str] = None,
                    validation: Optional[str] = None,
                    pairs: Optional[str] = None,
                    eval_json: Optional[str] = None,
                    level: str = "", limit: int = 0) -> Dict[str, Any]:
    """按 ``panels`` 选择运行 1a/1b/2/3 或 all，返回机器可读 dict。"""
    want = {"1a", "1b", "2", "3"} if panels == "all" else {panels}
    out: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": "T-1768",
        "panel": panels,
        "inputs": {
            "decisions": decisions, "generations": generations,
            "validation": validation, "pairs": pairs,
            "eval_json": eval_json, "level": level or None, "limit": limit or None,
        },
        "panels": OrderedDict(),
        "contrast": None,
    }
    if "1a" in want:
        recs = _records_for_1a(decisions, eval_json)
        out["panels"]["1a_decision_teacher_forced"] = compute_panel1a(recs)
    if "1b" in want:
        if generations:
            recs = _records_for_eval_rows(generations, None, level, limit)
        else:
            recs = _records_for_eval_rows(None, eval_json, level, limit)
        out["panels"]["1b_decision_free_generation"] = compute_panel1b(recs)
    if "2" in want:
        if validation:
            payload = _load_payload(validation)
            if payload and any(k.endswith("_rows") for k in payload):
                recs = _eval_rows(payload, level=level, limit=limit)
            else:
                recs = _read_json_or_jsonl(validation)
                if level:
                    recs = [r for r in recs if str(r.get("level", "")).upper() == level.upper()]
                if limit:
                    recs = recs[:limit]
        else:
            recs = _records_for_eval_rows(None, eval_json, level, limit)
        out["panels"]["2_validation_calibration"] = compute_panel2(recs)
    if "3" in want:
        recs = _read_json_or_jsonl(pairs) if pairs else []
        out["panels"]["3_repair_edit_f1"] = compute_panel3(recs)
    out["contrast"] = build_contrast(
        out["panels"].get("1a_decision_teacher_forced"),
        out["panels"].get("1b_decision_free_generation"),
    )
    return _json_safe(out)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="T-1768 LightPrism 三面板诊断协议（零训练）")
    p.add_argument("--panel", choices=["1a", "1b", "2", "3", "all"], default="all")
    p.add_argument("--decisions", default="", help="面板 1a 预测表（JSON/JSONL/CSV，或含 per_decision 的评测 JSON）")
    p.add_argument("--generations", default="", help="面板 1b 自由生成记录（JSONL 或带 *_rows 的评测 JSON）")
    p.add_argument("--validation", default="", help="面板 2 验证校准记录（decisions.jsonl / 配对评测 JSONL）")
    p.add_argument("--pairs", default="", help="面板 3 配对 pre/post JSONL")
    p.add_argument("--eval-json", default="", help="评测 JSON（含 per_decision 或 *_rows；供 1a/1b/2 复用）")
    p.add_argument("--level", default="", help="读评测 JSON 时只取某层，如 L1")
    p.add_argument("--limit", type=int, default=0, help="读评测 JSON 行时只取前 N 条")
    p.add_argument("--out-json", default="", help="机器可读结果写到该路径（- 表示 stdout）")
    p.add_argument("--out-md", default="", help="Markdown 摘要写到该路径")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_diagnostics(
        panels=args.panel, decisions=args.decisions or None,
        generations=args.generations or None, validation=args.validation or None,
        pairs=args.pairs or None, eval_json=args.eval_json or None,
        level=args.level, limit=args.limit,
    )
    text = json.dumps(result, ensure_ascii=False, indent=1, sort_keys=False)
    if args.out_json == "-":
        print(text)
    elif args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_markdown(result), encoding="utf-8")
    if not args.out_json and not args.out_md:
        print(render_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
