#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1884：验证校准 ECE 诊断与温度缩放探测（MIX2 slim / 30 条 L1 验证探针）。

* C500 测量：复用 `run_diag_c500.run_probe_eval`（MIX2 slim，max_new_tokens=480/greedy/
  constrain_structure=True），取 30 条 L1 探针的验证 token 概率（3 类 softmax）；
* 计算 ECE（10 等频分箱）/多类 Brier/二分 Brier/reliability bins/盲 PASS/失败召回，
  与既有 MIX2 ECE 0.600 对照（不一致则给出差异说明）；
* 固定划分：按 id 排序后偶数索引为 dev、奇数索引为 cal（互斥、不看 cal 标签拟合）；
  仅在 dev 标签上拟合单一温度 T>0（最小化 NLL），在 cal 复算 ECE/Brier/NLL、确认
  argmax 不变；报告收益与是否值得列为下一单变量候选（不写 pass/go，不改任何阈值/题面/checker）；
* C500 不可用时写 blocked 报告，绝不切 V100。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(REPO / "src"), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TASK_ID = "T-1884"
EXPECTED_SLIM_SHA256 = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
EXPECTED_L1_SHA256 = "512b529abb678101c1d677aa66ea5494861df402351219c34632024637d6a9ca"
EXPECTED_ECE_MIX2 = 0.600
ECE_TOLERANCE = 1e-3
CODES = ("PASS", "ERR=RUNTIME", "ERR=CHECKER_FAIL")
PROBE_N = 30
PROTOCOL = {
    "probe_source": "data/eval/ladder/L1.json 前 30 题（与 T-1804/2027-01 面板 2 同口径）",
    "checkpoint_kind": "MIX2_best_slim weights-only fp16",
    "max_new_tokens": 480,
    "decoding": "greedy",
    "constrain_structure": True,
    "force_structure": True,
    "max_blank_tokens": 2,
    "max_same_token_run": 0,
    "validation_classes": list(CODES),
    "split_rule": "按 probe id 排序：偶数索引(0,2,..)=dev，奇数索引(1,3,..)=cal；两侧 id 不相交且固定",
    "temperature_fit": "仅在 dev 上最小化 3 类 NLL 的单一标量 T>0（log 网格 + 三分搜索）；cal 不参与拟合",
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def softmax_logits(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    ex = [math.exp(float(v) - m) for v in logits]
    s = sum(ex)
    return [e / s for e in ex]


def softmax_with_temp(probs: Mapping[str, float], temperature: float) -> Dict[str, float]:
    if not (temperature > 0):
        raise ValueError("temperature must be >0")
    logs = [math.log(max(float(probs.get(c, 0.0)), 1e-12)) / float(temperature) for c in CODES]
    q = softmax_logits(logs)
    return {c: q[i] for i, c in enumerate(CODES)}


def argmax_code(probs: Mapping[str, float]) -> str:
    return max(CODES, key=lambda c: (float(probs.get(c, 0.0)), -CODES.index(c)))


def _equal_freq_bins(items: Sequence[Tuple[float, int]], n_bins: int = 10) -> List[List[Tuple[float, int]]]:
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


def compute_calibration_metrics(rows: Sequence[Mapping[str, Any]], *, n_bins: int = 10) -> Dict[str, Any]:
    """rows: id, gold, probs(3 codes normalized), optional temperature."""
    if not rows:
        return {"n": 0, "ece": None, "brier_multiclass": None, "brier_pass_binary": None,
                "bins": [], "blind_pass_count": 0, "failure_recall": None}
    n = len(rows)
    conf_items: List[Tuple[float, int]] = []
    brier_sum = 0.0
    brier_pass_sum = 0.0
    nll_sum = 0.0
    preds: List[Tuple[str, str]] = []
    for r in rows:
        probs = r["probs"]
        gold = str(r["gold"])
        pred = argmax_code(probs)
        conf = max(float(probs[c]) for c in CODES)
        correct = 1 if pred == gold else 0
        conf_items.append((conf, correct))
        brier_sum += sum((float(probs[c]) - (1.0 if gold == c else 0.0)) ** 2 for c in CODES)
        brier_pass_sum += (float(probs["PASS"]) - (1.0 if gold == "PASS" else 0.0)) ** 2
        nll_sum += -math.log(max(float(probs.get(gold, 0.0)), 1e-12))
        preds.append((gold, pred))
    bins = []
    ece = 0.0
    for bi, bucket in enumerate(_equal_freq_bins(conf_items, n_bins)):
        cnt = len(bucket)
        conf_mean = sum(c for c, _ in bucket) / cnt
        acc = sum(a for _, a in bucket) / cnt
        gap = abs(acc - conf_mean)
        ece += (cnt / n) * gap
        bins.append({
            "bin": bi, "count": cnt, "confidence_mean": conf_mean, "accuracy": acc,
            "gap": gap, "range_low": min(c for c, _ in bucket),
            "range_high": max(c for c, _ in bucket),
        })
    pred_counts = {c: sum(1 for _, p in preds if p == c) for c in CODES}
    gold_counts = {c: sum(1 for g, _ in preds if g == c) for c in CODES}
    fail_total = sum(1 for g, _ in preds if g != "PASS")
    fail_hit = sum(1 for g, p in preds if g != "PASS" and p != "PASS")
    blind = sum(1 for g, p in preds if g != "PASS" and p == "PASS")
    pass_total = sum(1 for g, _ in preds if g == "PASS")
    pass_pred = sum(1 for _, p in preds if p == "PASS")
    pass_tp = sum(1 for g, p in preds if g == "PASS" and p == "PASS")
    return {
        "n": n,
        "gold_counts": gold_counts,
        "prediction_counts": pred_counts,
        "ece": ece,
        "ece_bins": n_bins,
        "ece_binning": "equal-frequency by top-1 confidence (ascending; first rem bins +1)",
        "brier_multiclass": brier_sum / n,
        "brier_pass_binary": brier_pass_sum / n,
        "nll": nll_sum / n,
        "failure_total": fail_total,
        "failure_predicted_as_failure": fail_hit,
        "failure_recall": (fail_hit / fail_total) if fail_total else None,
        "blind_pass_count": blind,
        "blind_pass_rate_over_failures": (blind / fail_total) if fail_total else None,
        "blind_pass_rate_overall": blind / n,
        "pass_true_positive": pass_tp,
        "pass_gold_total": pass_total,
        "pass_pred_total": pass_pred,
        "pass_precision": (pass_tp / pass_pred) if pass_pred else None,
        "pass_recall": (pass_tp / pass_total) if pass_total else None,
        "bins": bins,
    }


def split_dev_cal(rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """固定按 id 排序 + 偶数 dev / 奇数 cal；不得用 cal 标签拟合。"""
    ordered = sorted(rows, key=lambda r: str(r.get("id")))
    dev, cal = [], []
    for i, r in enumerate(ordered):
        rr = dict(r)
        rr["split"] = "dev" if i % 2 == 0 else "cal"
        (dev if i % 2 == 0 else cal).append(rr)
    ids_dev = {str(r["id"]) for r in dev}
    ids_cal = {str(r["id"]) for r in cal}
    assert not (ids_dev & ids_cal), "dev/cal split leakage"
    return dev, cal


def _nll_for_temp(rows: Sequence[Mapping[str, Any]], t: float) -> float:
    total = 0.0
    for r in rows:
        q = softmax_with_temp(r["probs"], t)
        total += -math.log(max(float(q.get(str(r["gold"]), 0.0)), 1e-12))
    return total / max(1, len(rows))


def fit_temperature(dev_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """只在 dev 上拟合单一 T>0，最小化 NLL（log 空间三分搜索，稳健且不依赖 scipy）。"""
    if not dev_rows:
        raise ValueError("no dev rows")
    lo, hi = math.log(0.05), math.log(20.0)
    for _ in range(120):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if _nll_for_temp(dev_rows, math.exp(m1)) <= _nll_for_temp(dev_rows, math.exp(m2)):
            hi = m2
        else:
            lo = m1
    t_opt = math.exp((lo + hi) / 2.0)
    # 与 T=1 边界比较，确保返回不劣于 T=1（仅 dev NLL）
    if _nll_for_temp(dev_rows, t_opt) > _nll_for_temp(dev_rows, 1.0):
        t_opt = 1.0
    return {
        "temperature": t_opt,
        "dev_nll_before": _nll_for_temp(dev_rows, 1.0),
        "dev_nll_after": _nll_for_temp(dev_rows, t_opt),
        "fit_split": "dev_only",
        "n_dev": len(dev_rows),
        "objective": "3-class NLL over validation codes",
    }


def apply_temperature(rows: Sequence[Mapping[str, Any]], temperature: float) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        p1 = {c: float(r["probs"][c]) for c in CODES}
        p2 = softmax_with_temp(p1, temperature)
        out.append({
            "id": r.get("id"), "split": r.get("split"), "gold": r.get("gold"),
            "probs_original": p1, "probs_scaled": p2,
            "pred_original": argmax_code(p1), "pred_scaled": argmax_code(p2),
            "argmax_unchanged": argmax_code(p1) == argmax_code(p2),
        })
    return out


def probe_rows_from_run_probe_eval(raw_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """把 run_probe_eval 的行归一成 id/gold/probs（与 diag_l1_breakdown 面板 2 同口径）。"""
    import diag_l1_breakdown as dg

    out = []
    for i, rec in enumerate(raw_rows):
        norm = dg.normalize_validation_record(rec, i)
        if norm.get("probs") is None:
            continue
        p = {c: float(norm["probs"][c]) for c in CODES}
        total = sum(p.values())
        p = {c: p[c] / total for c in CODES}
        out.append({
            "id": str(rec.get("id", f"probe-{i}")),
            "gold": str(norm["gold"]),
            "probs": p,
            "check_pass": bool(rec.get("check_pass")),
            "semantic_ok": bool(rec.get("semantic_ok")),
            "source_index": i,
        })
    return out


def analyze_calibration(raw_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = probe_rows_from_run_probe_eval(raw_rows)
    if len(rows) < 2:
        raise ValueError(f"need >=2 probe rows with probs, got {len(rows)}")
    original_all = compute_calibration_metrics(rows)
    dev, cal = split_dev_cal(rows)
    fit = fit_temperature(dev)
    t_opt = float(fit["temperature"])
    dev_scaled = apply_temperature(dev, t_opt)
    cal_scaled = apply_temperature(cal, t_opt)
    dev_orig_metrics = compute_calibration_metrics(
        [{**r, "probs": {c: float(r["probs"][c]) for c in CODES}} for r in dev])
    cal_orig_metrics = compute_calibration_metrics(
        [{**r, "probs": {c: float(r["probs"][c]) for c in CODES}} for r in cal])
    cal_scaled_rows = [{**r, "probs": r["probs_scaled"]} for r in cal_scaled]
    cal_scaled_metrics = compute_calibration_metrics(cal_scaled_rows)
    dev_scaled_rows = [{**r, "probs": r["probs_scaled"]} for r in dev_scaled]
    dev_scaled_metrics = compute_calibration_metrics(dev_scaled_rows)
    argmax_unchanged = all(r["argmax_unchanged"] for r in dev_scaled + cal_scaled)
    ece_gain_cal = (cal_orig_metrics["ece"] - cal_scaled_metrics["ece"]
                    if cal_orig_metrics["ece"] is not None and cal_scaled_metrics["ece"] is not None else None)
    brier_gain_cal = (cal_orig_metrics["brier_multiclass"] - cal_scaled_metrics["brier_multiclass"]
                      if cal_orig_metrics["brier_multiclass"] is not None else None)
    nll_gain_cal = (cal_orig_metrics["nll"] - cal_scaled_metrics["nll"])
    ece_matches = (original_all["ece"] is not None
                   and abs(float(original_all["ece"]) - EXPECTED_ECE_MIX2) <= ECE_TOLERANCE)
    worth = bool(
        argmax_unchanged
        and ece_gain_cal is not None and ece_gain_cal > 0.05
        and brier_gain_cal is not None and brier_gain_cal > 0.0
        and nll_gain_cal > 0.0
    )
    return {
        "schema_version": 1,
        "task": TASK_ID,
        "status": "measured",
        "protocol": dict(PROTOCOL),
        "n_probe_rows": len(rows),
        "split_counts": {"dev": len(dev), "cal": len(cal)},
        "split_ids": {"dev": [r["id"] for r in dev], "cal": [r["id"] for r in cal]},
        "original_all": original_all,
        "existing_mix2_ece_check": {
            "expected_ece": EXPECTED_ECE_MIX2,
            "measured_ece": original_all["ece"],
            "abs_diff": (abs(float(original_all["ece"]) - EXPECTED_ECE_MIX2)
                         if original_all["ece"] is not None else None),
            "tolerance": ECE_TOLERANCE,
            "matches_existing": ece_matches,
            "note": ("与既有 MIX2 ECE 0.600 在容差内一致" if ece_matches
                     else "与既有 0.600 不一致：原样报告差异，需核对探针/protocol，不篡改数字"),
        },
        "dev": {
            "n": len(dev),
            "original": dev_orig_metrics,
            "scaled": dev_scaled_metrics,
            "temperature_fit": fit,
        },
        "cal": {
            "n": len(cal),
            "original": cal_orig_metrics,
            "scaled": cal_scaled_metrics,
            "ece_gain": ece_gain_cal,
            "brier_multiclass_gain": brier_gain_cal,
            "nll_gain": nll_gain_cal,
            "argmax_unchanged": argmax_unchanged,
        },
        "temperature": t_opt,
        "argmax_unchanged": argmax_unchanged,
        "worth_next_univariate": worth,
        "recommendation": (
            "值得列为下一单变量候选（仅证据；需先走预注册与用户确认，不自动生效，不构成 pass/go）"
            if worth else
            "暂不值得列为下一单变量（cal 收益未达预设阈值或 argmax 变化；仅证据，不构成 pass/go）"
        ),
        "rows": rows,
        "cal_rows": cal_scaled,
        "dev_rows": dev_scaled,
    }


def collect_c500(ckpt: Path, *, l1_path: Path, light_root: str, probe_n: int = PROBE_N,
                 max_new_tokens: int = 480, device: str = "cuda",
                 measurement_out: Path) -> Dict[str, Any]:
    import run_diag_c500 as dc

    if sha256_file(ckpt) != EXPECTED_SLIM_SHA256:
        raise SystemExit("MIX2 slim sha256 mismatch; refuse to measure")
    if l1_path.is_file() and sha256_file(l1_path) != EXPECTED_L1_SHA256:
        raise SystemExit("L1.json sha256 mismatch; refuse to measure")
    tasks = _load_json(l1_path)
    gen = dc._load_generator(str(ckpt), max_new_tokens=max_new_tokens, device=device)
    checker = dc._load_light_checker(light_root)
    t0 = time.time()
    raw = dc.run_probe_eval(gen, tasks, checker=checker, max_new_tokens=max_new_tokens,
                            probe_n=probe_n)
    doc = analyze_calibration(raw)
    doc["checkpoint"] = {"path": str(ckpt), "file_sha256": sha256_file(ckpt)}
    doc["l1_source"] = {"path": str(l1_path), "sha256": sha256_file(l1_path)}
    doc["probe_n"] = probe_n
    doc["elapsed_s"] = round(time.time() - t0, 1)
    # 不把完整生成文本放进 summary；只留 id/gold/probs 与校准指标
    measurement_out.parent.mkdir(parents=True, exist_ok=True)
    measurement_out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n",
                               encoding="utf-8")
    return doc


def static_doc() -> Dict[str, Any]:
    diag_path = REPO / "reports" / "diag_l1_breakdown_2027-01.json"
    existing = None
    if diag_path.is_file():
        d = _load_json(diag_path)
        p2 = (d.get("panels") or {}).get("2_validation_calibration") or {}
        existing = {
            "source": "reports/diag_l1_breakdown_2027-01.json",
            "source_sha256": sha256_file(diag_path),
            "n": p2.get("n"), "n_with_probs": p2.get("n_with_probs"),
            "ece": p2.get("ece"), "brier_multiclass": p2.get("brier_multiclass"),
            "brier_pass_binary": p2.get("brier_pass_binary"),
            "label_counts": p2.get("label_counts"),
            "prediction_counts": p2.get("prediction_counts"),
            "failure_recall": p2.get("failure_recall"),
            "failure_total": p2.get("failure_total"),
            "failure_predicted_as_failure": p2.get("failure_predicted_as_failure"),
            "blind_pass_count": p2.get("blind_pass_count"),
            "blind_pass_rate_over_failures": p2.get("blind_pass_rate_over_failures"),
            "blind_pass_rate_overall": p2.get("blind_pass_rate_overall"),
            "pass_precision": p2.get("pass_precision"),
            "pass_recall": p2.get("pass_recall"),
            "err_total": p2.get("err_total"),
            "err_reliability": p2.get("err_reliability"),
            "bins": p2.get("bins"),
        }
    return {
        "schema_version": 1,
        "task": TASK_ID,
        "status": "blocked",
        "blocked_reason": "C500 spec333 不可用/尚未采集 MIX2 slim 30 条验证探针 softmax；不伪造概率数字，不切 V100。",
        "protocol": dict(PROTOCOL),
        "expected_slim_sha256": EXPECTED_SLIM_SHA256,
        "expected_l1_sha256": EXPECTED_L1_SHA256,
        "expected_ece_mix2": EXPECTED_ECE_MIX2,
        "existing_mix2_panel2": existing,
        "measurement_status": "blocked",
        "measurement": None,
        "invariants": {
            "no_g2_threshold_or_prompt_checker_modified": True,
            "temperature_fit_uses_dev_labels_only": True,
            "split_fixed_and_disjoint": True,
            "no_training": True,
            "no_v100_or_high_cost_fallback": True,
            "no_pass_or_go_verdict": True,
        },
    }


def render_markdown(doc: Mapping[str, Any]) -> str:
    lines = [
        "# 验证校准 ECE 诊断与温度缩放探测（2027-01d / T-1884）",
        "",
        "## 结论",
        "",
    ]
    if doc.get("status") == "measured":
        oa = doc["original_all"]
        cal = doc["cal"]
        fit = doc["dev"]["temperature_fit"]
        lines += [
            f"- 30 条 L1 验证探针（MIX2 slim）：原始 ECE={oa['ece']:.6f}（既有 0.600 对照："
            f"matches_existing={doc['existing_mix2_ece_check']['matches_existing']}，"
            f"abs_diff={doc['existing_mix2_ece_check']['abs_diff']}），"
            f"Brier(multi)={oa['brier_multiclass']:.6f}，Brier(PASS binary)={oa['brier_pass_binary']:.6f}，"
            f"盲 PASS={oa['blind_pass_count']}/{oa['n']}，失败召回={oa['failure_recall']}。",
            f"- 固定划分：dev n={doc['split_counts']['dev']} / cal n={doc['split_counts']['cal']}（按 id 排序偶/奇）。"
            f"仅在 dev 拟合单一温度 T={fit['temperature']:.6f}（dev NLL {fit['dev_nll_before']:.6f} → {fit['dev_nll_after']:.6f}）。",
            f"- cal 独立评估：ECE {cal['original']['ece']:.6f} → {cal['scaled']['ece']:.6f}"
            f"（gain={cal['ece_gain']:.6f}）；Brier {cal['original']['brier_multiclass']:.6f} → "
            f"{cal['scaled']['brier_multiclass']:.6f}；NLL {cal['original']['nll']:.6f} → "
            f"{cal['scaled']['nll']:.6f}；argmax 不变={doc['argmax_unchanged']}。",
            f"- 是否值得进入下一单变量：`worth_next_univariate={doc['worth_next_univariate']}`；{doc['recommendation']}。",
            "",
        ]
    else:
        ex = doc.get("existing_mix2_panel2") or {}
        lines += [
            "- 状态：**blocked**，尚未取得 C500 spec333 + MIX2 slim 的 30 条验证探针 softmax/标签；"
            "不伪造数字、不切 V100/高价卡。",
            f"- 既有 MIX2 面板 2 参考（仅引用，不是新测）：n={ex.get('n')}，"
            f"ECE={ex.get('ece')}，Brier={ex.get('brier_multiclass')}，盲 PASS={ex.get('blind_pass_count')}，"
            f"失败召回={ex.get('failure_recall')}，标签分布={ex.get('label_counts')}。",
            f"- 复现命令（C500 spec333 容器内）：`python scripts/audit_validation_calibration.py --run-c500 "
            "--checkpoint /workspace/work/MIX2_best.pt --l1 data/eval/ladder/L1.json "
            "--light-root /workspace/light_root --measurement-out /workspace/work/validation_calibration_measurement.json`。",
            "",
        ]
    lines += [
        "## 协议与 provenance",
        "",
        f"- 协议：`{json.dumps(doc['protocol'], ensure_ascii=False)}`",
        f"- MIX2 slim sha256：`{doc.get('expected_slim_sha256')}`；L1 sha256：`{doc.get('expected_l1_sha256')}`；"
        f"既有 MIX2 ECE 目标：`{doc.get('expected_ece_mix2')}`（容差 {ECE_TOLERANCE}）。",
        "",
    ]
    if doc.get("status") == "measured":
        lines += [
            "## ECE 与 Brier",
            "",
            "| 集合 | 阶段 | n | ECE | Brier(multi) | Brier(PASS) | NLL | 盲 PASS | 失败召回 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for split in ("original_all", "dev", "cal"):
            if split == "original_all":
                m = doc["original_all"]
                lines.append(
                    f"| all | original | {m['n']} | {m['ece']:.6f} | {m['brier_multiclass']:.6f} | "
                    f"{m['brier_pass_binary']:.6f} | {m['nll']:.6f} | {m['blind_pass_count']} | {m['failure_recall']} |"
                )
            else:
                for stage, key in (("original", "original"), ("scaled", "scaled")):
                    m = doc[split][key]
                    lines.append(
                        f"| {split} | {stage} | {m['n']} | {m['ece']:.6f} | {m['brier_multiclass']:.6f} | "
                        f"{m['brier_pass_binary']:.6f} | {m['nll']:.6f} | {m['blind_pass_count']} | {m['failure_recall']} |"
                    )
        lines += ["", "## reliability bins（原始 30 条）", "",
                  "| bin | count | conf_mean | accuracy | gap | range |", "| ---: | ---: | ---: | ---: | ---: | --- |"]
        for b in doc["original_all"]["bins"]:
            lines.append(f"| {b['bin']} | {b['count']} | {b['confidence_mean']:.4f} | "
                         f"{b['accuracy']:.4f} | {b['gap']:.4f} | [{b['range_low']:.4f}, {b['range_high']:.4f}] |")
        lines += ["", "## 温度缩放", "",
                  f"- 拟合：`{json.dumps(doc['dev']['temperature_fit'], ensure_ascii=False)}`",
                  f"- cal：`{json.dumps({k: doc['cal'][k] for k in ('ece_gain','brier_multiclass_gain','nll_gain','argmax_unchanged')}, ensure_ascii=False)}`",
                  f"- 划分 id：dev={len(doc['split_ids']['dev'])} 条，cal={len(doc['split_ids']['cal'])} 条，互斥且固定。"]
    lines += [
        "",
        "## 不变量与边界",
        "",
        f"- `{json.dumps(doc.get('invariants', {}), ensure_ascii=False)}`",
        "- 本报告不写 pass/go 结论；温度缩放结果只是校准诊断证据，不是正式最终结果，不自动成为训练变量。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-1884 validation calibration")
    ap.add_argument("--out-json", default=str(REPO / "reports" / "validation_calibration_2027-01d.json"))
    ap.add_argument("--out-md", default=str(REPO / "reports" / "validation_calibration_2027-01d.md"))
    ap.add_argument("--measurement", default="")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--run-c500", action="store_true")
    ap.add_argument("--checkpoint", default=str(REPO / "MIX2_best.pt"))
    ap.add_argument("--l1", default=str(REPO / "data" / "eval" / "ladder" / "L1.json"))
    ap.add_argument("--light-root", default="")
    ap.add_argument("--probe-n", type=int, default=PROBE_N)
    ap.add_argument("--max-new-tokens", type=int, default=480)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--measurement-out", default="")
    args = ap.parse_args(argv)

    if args.run_c500:
        mo = Path(args.measurement_out or (REPO / "validation_calibration_measurement_2027-01d.json"))
        doc = collect_c500(Path(args.checkpoint), l1_path=Path(args.l1),
                           light_root=args.light_root, probe_n=args.probe_n,
                           max_new_tokens=args.max_new_tokens, device=args.device,
                           measurement_out=mo)
        print(json.dumps({"status": doc["status"], "ece": doc["original_all"]["ece"],
                          "temperature": doc["temperature"],
                          "ece_gain_cal": doc["cal"]["ece_gain"]}, ensure_ascii=False), flush=True)
        return 0
    doc = static_doc()
    if args.measurement:
        m = _load_json(Path(args.measurement))
        doc["status"] = "measured"
        doc["measurement_status"] = "measured"
        doc["measurement"] = m
        for k in ("original_all", "existing_mix2_ece_check", "dev", "cal", "temperature",
                  "argmax_unchanged", "worth_next_univariate", "recommendation", "split_counts",
                  "split_ids", "rows", "cal_rows", "dev_rows", "checkpoint", "l1_source"):
            if k in m:
                doc[k] = m[k]
        doc["measurement_source"] = {"path": args.measurement,
                                     "sha256": sha256_file(Path(args.measurement))}
    if args.write:
        pj, pm = Path(args.out_json), Path(args.out_md)
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        pm.write_text(render_markdown(doc), encoding="utf-8")
    print(json.dumps({"out_json": args.out_json, "status": doc["status"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
