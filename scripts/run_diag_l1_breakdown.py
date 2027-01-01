#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1770: LightPrism MIX2 best 三面板诊断与归因判定。

优先加载 ``/home/lightprism/exp_work/out/MIX2/best.pt`` 并校验 sha256；
若当前环境没有该 checkpoint（例如本机/C500 路径不可达），则**不伪造推理**：
复用仓库内已归档的 MIX2 全量评测 JSON（``reports/t1358_mix2_g2_eval_2026-12.json``，
其中 ``model.sha256`` 必须等于预期 checkpoint sha）的 L1 前 30 题行，给出
面板 1b（自由生成）与面板 2（验证校准，无概率则 ECE/Brier=null），
面板 1a（teacher-forced）与面板 3（修复 edit-F1）在缺 checkpoint/缺配对生成
结果时明确记为 unavailable（``unknown``/``low_power``，绝不写成 pass）。

按 T-1768 预注册判定树给出 ``attribution`` 结论。

用法::

    python scripts/run_diag_l1_breakdown.py
    python scripts/run_diag_l1_breakdown.py --checkpoint /path/MIX2/best.pt \
        --eval-json reports/t1358_mix2_g2_eval_2026-12.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

TASK_ID = "T-1770"
SCHEMA_VERSION = 1
EXPECTED_CKPT_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
DEFAULT_CKPT = Path("/home/lightprism/exp_work/out/MIX2/best.pt")
DEFAULT_EVAL_JSON = REPO / "reports" / "t1358_mix2_g2_eval_2026-12.json"
DEFAULT_PROBE_AUDIT = REPO / "reports" / "probe_power_audit_2026-12.json"
DEFAULT_OUT_JSON = REPO / "reports" / "diag_l1_breakdown_2026-12.json"
DEFAULT_OUT_MD = REPO / "reports" / "diag_l1_breakdown_2026-12.md"
DEFAULT_PREDS = REPO / "reports" / "mix2_decision_preds_2026-12.jsonl"
DEFAULT_REPAIR_PREDS = REPO / "reports" / "mix2_repair_smoke_preds_2026-12.jsonl"
DEFAULT_SMOKE_PAIRS = REPO / "data" / "eval" / "repair_pairs_smoke.jsonl"
OPTIONAL_CONTRASTS = {
    "MIX3FIX": "19fb6a35",
    "COPYFT": "86b4ce3f",
}


def _load_diag():
    path = SCRIPTS / "diag_l1_breakdown.py"
    spec = importlib.util.spec_from_file_location("diag_l1_breakdown", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_probe_metadata(diag) -> Dict[str, Any]:
    try:
        fr = diag.freeze_probe()
        return {
            "set_sha256": fr.get("set_sha256"),
            "source_file_sha256": fr.get("source_file_sha256"),
            "decode_config_sha256": fr.get("decode_config_sha256"),
            "n": fr.get("n"),
            "ids": fr.get("ids"),
        }
    except Exception as exc:  # pragma: no cover - fallback
        l1 = REPO / "data" / "eval" / "ladder" / "L1.json"
        data = json.loads(l1.read_text(encoding="utf-8"))
        items = data.get("items") if isinstance(data, dict) else data
        ids = [it["id"] for it in items[:30]]
        return {
            "set_sha256": None, "source_file_sha256": sha256_file(l1),
            "decode_config_sha256": None, "n": len(ids), "ids": ids,
            "error": str(exc),
        }


def determine_attribution(*, probe_low_power: bool, p1a: Mapping[str, Any],
                          p1b: Mapping[str, Any], p2: Mapping[str, Any],
                          p3: Mapping[str, Any], probe_support_lt_20: bool,
                          probe_majority_ge_90: bool, probe_width_gt_20pp: bool) -> Dict[str, Any]:
    """严格按 T-1768 预注册判定树；unknown/low_power 不写成 pass。"""
    triggered: List[str] = []
    reasons: Dict[str, List[str]] = {}
    probe_flag = (probe_low_power or probe_support_lt_20 or probe_majority_ge_90
                  or probe_width_gt_20pp or bool(p1a.get("low_power_points")))
    if probe_flag:
        triggered.append("probe_power_insufficient")
        r = []
        if probe_low_power:
            r.append("T-1769 审计判定 probe_power_insufficient")
        if probe_support_lt_20:
            r.append("存在 support<20 的 low_power 决策点")
        if probe_majority_ge_90:
            r.append("存在多数类占比 >=90% 的决策点")
        if probe_width_gt_20pp:
            r.append("存在 Wilson 95% 区间宽 >20pp 的决策点")
        if p1a.get("low_power_points"):
            r.append("面板 1a low_power_points=" + ",".join(map(str, p1a.get("low_power_points"))[:5]))
        reasons["probe_power_insufficient"] = r
    acc_micro = p1a.get("accuracy_micro")
    base_macro = p1a.get("majority_class_baseline_macro")
    density = p1b.get("decision_density_pooled")
    em = p1b.get("legal_decision_exact_match_rate")
    if (not triggered) and acc_micro is not None and base_macro is not None \
            and acc_micro > base_macro and (density == 0 or (em is not None and em <= 0.05)):
        triggered.append("curriculum_switch_timing")
        reasons["curriculum_switch_timing"] = [
            f"1a micro {acc_micro:.4f} > baseline_macro {base_macro:.4f}",
            f"1b density={density} exact_match_rate={em}",
        ]
    if p2.get("n_with_probs", 0) > 0:
        ece = p2.get("ece")
        brier = p2.get("brier_multiclass")
        blind = p2.get("blind_pass_rate_over_failures")
        recall = p2.get("failure_recall")
        if ((ece is not None and ece >= 0.10) or (brier is not None and brier >= 0.30)
                or (blind is not None and blind >= 0.20)
                or (recall is not None and recall <= 0.50)):
            triggered.append("validation_signal_problem")
            reasons["validation_signal_problem"] = [
                f"ECE={ece} Brier={brier} blind_pass={blind} failure_recall={recall}",
                f"err_total={p2.get('err_total')} ({p2.get('err_reliability')})",
            ]
    if p3.get("n", 0) >= 60 and ((p3.get("micro_f1") is not None and p3.get("micro_f1") <= 0.30)
                                 or (p3.get("normalized_exact_match_rate") is not None
                                     and p3.get("normalized_exact_match_rate") <= 0.20)):
        triggered.append("missing_edit_supervision")
        reasons["missing_edit_supervision"] = [
            f"panel3 n={p3.get('n')} micro_f1={p3.get('micro_f1')} "
            f"normalized_exact_match_rate={p3.get('normalized_exact_match_rate')}",
        ]
    if ((not probe_low_power) and acc_micro is not None and base_macro is not None
            and acc_micro <= base_macro and "validation_signal_problem" not in triggered):
        triggered.append("capacity_300m_insufficient")
        reasons["capacity_300m_insufficient"] = [
            f"1a micro {acc_micro:.4f} <= baseline_macro {base_macro:.4f}",
        ]
    return {
        "priority_order": [
            "probe_power_insufficient", "curriculum_switch_timing",
            "validation_signal_problem", "missing_edit_supervision",
            "capacity_300m_insufficient",
        ],
        "triggered": triggered,
        "attribution": triggered or ["unexplained"],
        "reasons": reasons,
        "rule": "T-1768 §2 预注册判定树（先定后跑；unknown/low_power 不写成 pass）",
    }


SLIM_EXPECTED_STEP = 4900
SLIM_FILE_SHA_REFERENCE = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"


def _read_slim_provenance(path: Path) -> Optional[Dict[str, Any]]:
    """读取 weights-only slim checkpoint 的 provenance 元数据（顶层或 ``meta``）。

    仅在文件 sha 不等于 full sha 时调用；torch 不可用或不是 dict 时返回 None。
    """
    try:
        import torch  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(blob, Mapping):
        return None
    out: Dict[str, Any] = {}
    for src in (blob, blob.get("meta") if isinstance(blob.get("meta"), Mapping) else {}):
        if not isinstance(src, Mapping):
            continue
        for key in ("source_sha256", "step", "best_val", "slim"):
            if src.get(key) is not None and out.get(key) is None:
                out[key] = src.get(key)
    return out


def verify_slim_provenance(actual_file_sha: str, meta: Optional[Mapping[str, Any]]) -> bool:
    """slim provenance 规则：非 full 文件 sha 时，必须 source_sha256=f0ac… 且 step=4900。"""
    if not meta:
        return False
    if meta.get("source_sha256") != EXPECTED_CKPT_SHA:
        return False
    try:
        if int(meta.get("step")) != SLIM_EXPECTED_STEP:
            return False
    except (TypeError, ValueError):
        return False
    if meta.get("slim") is not None and not bool(meta.get("slim")):
        return False
    return True


def run(*, checkpoint: Path, eval_json: Path, probe_audit: Path,
        preds_path: Path, repair_preds_path: Path, smoke_pairs: Path,
        task_id: str = TASK_ID, title: Optional[str] = None,
        real_run: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    diag = _load_diag()
    probe = load_probe_metadata(diag)

    ckpt_info: Dict[str, Any] = {
        "path": str(checkpoint),
        "expected_sha256": EXPECTED_CKPT_SHA,
        "exists": checkpoint.is_file(),
        "actual_sha256": None,
        "verified": False,
        "loaded": False,
        "provenance": None,
        "slim": None,
        "source_sha256": None,
        "step": None,
    }
    if checkpoint.is_file():
        actual = sha256_file(checkpoint)
        ckpt_info["actual_sha256"] = actual
        ckpt_info["loaded"] = False  # 本脚本不重新训练/不加载权重推理；由外部预测表提供
        if actual == EXPECTED_CKPT_SHA:
            ckpt_info["verified"] = True
            ckpt_info["provenance"] = "full_sha_match"
            ckpt_info["slim"] = False
            ckpt_info["source_sha256"] = actual
            ckpt_info["step"] = SLIM_EXPECTED_STEP
        else:
            slim_meta = _read_slim_provenance(checkpoint)
            if verify_slim_provenance(actual, slim_meta):
                ckpt_info["verified"] = True
                ckpt_info["provenance"] = "slim_source_sha_match"
                ckpt_info["slim"] = True
                ckpt_info["source_sha256"] = slim_meta.get("source_sha256")
                ckpt_info["step"] = int(slim_meta.get("step"))
                ckpt_info["best_val"] = slim_meta.get("best_val")
                ckpt_info["slim_file_sha_reference"] = SLIM_FILE_SHA_REFERENCE
            else:
                raise RuntimeError(
                    f"checkpoint sha256 不匹配: {actual} != {EXPECTED_CKPT_SHA}，"
                    f"且 slim provenance 校验失败: {slim_meta}")
    if real_run and ckpt_info.get("verified"):
        # T-1804：调用方（run_diag_c500.py）已真实加载该 checkpoint 在 C500 上推理
        ckpt_info["loaded"] = True

    eval_payload: Dict[str, Any] = {}
    eval_meta: Dict[str, Any] = {"path": str(eval_json), "exists": eval_json.is_file()}
    if eval_json.is_file():
        eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
        model = eval_payload.get("model") or {}
        eval_meta.update({
            "name": eval_payload.get("name"),
            "task": eval_payload.get("task"),
            "model_sha256": model.get("sha256"),
            "model_sha_matches": model.get("sha256") == EXPECTED_CKPT_SHA,
            "eval_config": eval_payload.get("eval_config"),
            "summary": eval_payload.get("summary"),
        })

    rows = (eval_payload.get("L1_rows") or [])[:30]
    unavailable: List[str] = []

    # 面板 1b：贪心生成序列上的自由生成决策 token
    gen_rows = []
    for r in rows:
        gen_rows.append({
            "id": r.get("id"),
            "generated_text": r.get("text", ""),
            "total_tokens": r.get("tokens"),
            "level": "L1",
            "_source": "t1358_mix2_g2_eval_2026-12.json#L1_rows[:30]",
        })
    p1b = diag.compute_panel1b(gen_rows) if gen_rows else diag.compute_panel1b([])
    if real_run:
        p1b["source"] = "C500 真机 30 题贪心生成（T-1804，run_diag_c500.py）"
        p1b["warm_start_note"] = "真实加载 weights-only slim MIX2_best.pt 在 C500 上重新推理生成（非归档复用）。"
    else:
        p1b["source"] = "MIX2 已有全量评测 JSON 的 L1 前 30 题（与 T-1768 冻结探针同 id/顺序）"
        p1b["warm_start_note"] = "复用已归档 MIX2 评测的生成文本（同 checkpoint sha）；未在本机重新推理。"

    # 面板 2：验证 token 校准（无概率字段时 ECE/Brier 保持 null）
    val_rows = []
    for r in rows:
        vrow = {
            "id": r.get("id"),
            "text": r.get("text", ""),
            "semantic_ok": r.get("semantic_ok"),
            "check_pass": r.get("check_pass"),
            "gold_label": r.get("gold_label"),
            "_source": "t1358_mix2_g2_eval_2026-12.json#L1_rows[:30]",
        }
        # 2027-01 真机生成：透传 <V:…> 概率分布（无概率时保持 None，ECE/Brier=null）
        for pkey in ("probs", "validation_probs", "probabilities"):
            if isinstance(r.get(pkey), Mapping):
                vrow[pkey] = dict(r[pkey])
                break
        val_rows.append(vrow)
    p2 = diag.compute_panel2(val_rows) if val_rows else diag.compute_panel2([])
    if real_run:
        p2["source"] = "C500 真机 30 题贪心生成；概率为 <V:…> 位置 logits 在可观测验证码上的 softmax"
    else:
        p2["source"] = "MIX2 已有全量评测 JSON 的 L1 前 30 题；无概率字段，ECE/Brier 不编造"
    p2["label_derivation_note"] = "semantic_ok=true→PASS；false 且 check_pass=false→ERR=RUNTIME，否则 ERR=CHECKER_FAIL"

    # 面板 1a：teacher-forced 逐决策点预测；没有真实预测表时不得伪造
    p1a_records: List[Dict[str, Any]] = []
    p1a_source = ""
    if preds_path.is_file():
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p1a_records.append(json.loads(line))
        p1a_source = str(preds_path)
        p1a = diag.compute_panel1a(p1a_records)
        p1a["status"] = "measured"
    else:
        p1a = diag.compute_panel1a([])
        p1a["status"] = "unavailable"
        p1a["available"] = False
        p1a["unavailable_reason"] = (
            "本环境无 MIX2 best.pt 且无逐决策点 teacher-forced 预测表；"
            "未用运行时观测标签冒充模型预测，1a 记为 unavailable/unknown"
        )
        unavailable.append("1a_decision_teacher_forced")
    p1a["source"] = p1a_source or "unavailable"

    # 面板 3：配对修复 edit-level F1；需模型生成的 generated_post_code
    p3_records: List[Dict[str, Any]] = []
    if repair_preds_path.is_file():
        for line in repair_preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p3_records.append(json.loads(line))
        p3 = diag.compute_panel3(p3_records)
        p3["status"] = "measured"
    else:
        p3 = diag.compute_panel3([])
        p3["status"] = "unavailable"
        p3["available"] = False
        p3["unavailable_reason"] = (
            "缺少 MIX2 对 data/eval/repair_pairs_smoke.jsonl 的 generated_post_code 生成结果"
            "（需加载 checkpoint 推理；本环境无该 checkpoint），3 记为 unavailable/unknown"
        )
        unavailable.append("3_repair_edit_f1")
    p3["smoke_pairs_path"] = str(smoke_pairs)
    p3["smoke_pairs_rows"] = (len(smoke_pairs.read_text(encoding="utf-8").splitlines())
                              if smoke_pairs.is_file() else 0)
    p3["source"] = str(repair_preds_path) if repair_preds_path.is_file() else "unavailable"

    # T-1769 审计结论（存在则读取；不存在时按 1a unavailable 保守处理）
    probe_audit_data: Dict[str, Any] = {}
    if probe_audit.is_file():
        probe_audit_data = json.loads(probe_audit.read_text(encoding="utf-8"))
    probe_low_power = (probe_audit_data.get("verdict") == "probe_power_insufficient")
    flags = probe_audit_data.get("flags") or {}
    probe_support_lt_20 = bool(flags.get("any_support_lt_20"))
    probe_majority_ge_90 = bool(flags.get("any_majority_ge_90pct"))
    probe_width_gt_20pp = bool(flags.get("any_wilson_width_gt_20pp"))
    if not probe_audit_data:
        unavailable.append("t1769_probe_audit")

    attribution = determine_attribution(
        probe_low_power=probe_low_power, p1a=p1a, p1b=p1b, p2=p2, p3=p3,
        probe_support_lt_20=probe_support_lt_20,
        probe_majority_ge_90=probe_majority_ge_90,
        probe_width_gt_20pp=probe_width_gt_20pp,
    )
    if unavailable:
        attribution["unavailable_panels"] = unavailable
        attribution["unavailable_note"] = (
            "未测面板不参与 pass 判定、不以 unknown 冒充通过；归因优先级 1 由 T-1769 探针审计独立触发。"
        )

    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": task_id,
        "title": title or "LightPrism MIX2 best 三面板诊断与归因判定（T-1770，2026-12）",
        "checkpoint": ckpt_info,
        "probe": probe,
        "eval": eval_meta,
        "platform": f"{platform.system()} {platform.release()} {platform.machine()} CPU",
        "command": "python scripts/run_diag_l1_breakdown.py",
        "elapsed_s": round(time.time() - t0, 3),
        "mode": "existing_mix2_eval_artifacts_only" if not ckpt_info["loaded"] else "full",
        "panels": {
            "1a_decision_teacher_forced": p1a,
            "1b_decision_free_generation": p1b,
            "2_validation_calibration": p2,
            "3_repair_edit_f1": p3,
        },
        "attribution": attribution,
        "contrast": {
            "MIX3FIX": {"measured": False, "note": "未测：本环境无 MIX3FIX best.pt 及对应生成结果"},
            "COPYFT": {"measured": False, "note": "未测：本环境无 COPYFT checkpoint 及对应生成结果"},
        },
        "t1769_audit": {
            "path": str(probe_audit),
            "present": bool(probe_audit_data),
            "verdict": probe_audit_data.get("verdict"),
            "flags": flags,
        },
        "unavailable_panels": unavailable,
        "honesty_notes": [
            ("checkpoint 文件存在且 sha/provenance 校验通过；本报告在 C500 上真实加载 weights-only slim 权重推理（1a teacher-forced、1b/2 贪心生成与概率、3 续写生成），未测项如实 unavailable。"
             if real_run else
             "checkpoint sha 与实际文件：若文件不存在则未加载模型；本报告只复用仓库内已归档的 MIX2 评测行（model.sha256 已核对）。"),
            "check_pass 不等于语义通过；语义判定用 semantic_ok。",
            "unknown/low_power 不得写成 pass；面板 1a/3 未测即 unavailable。",
        ],
    }
    return result


def render_markdown(res: Mapping[str, Any]) -> str:
    p1a = res["panels"]["1a_decision_teacher_forced"]
    p1b = res["panels"]["1b_decision_free_generation"]
    p2 = res["panels"]["2_validation_calibration"]
    p3 = res["panels"]["3_repair_edit_f1"]
    ck = res["checkpoint"]
    prov = ""
    if ck.get("provenance") == "slim_source_sha_match":
        prov = (f"；provenance：weights-only slim（文件 sha `{ck.get('actual_sha256')}`，"
                f"source_sha256 `{ck.get('source_sha256')}`，step {ck.get('step')}，slim=True）")
    lines = [
        f"# {res.get('title') or 'LightPrism MIX2 best 三面板诊断与归因判定（T-1770，2026-12）'}",
        "",
        f"- 任务：{res['task']}（{'MIX2 best 三面板诊断与归因判定，短 GPU / 不训练' if res['task'] == 'T-1770' else 'MIX2 best(slim) 三面板真机诊断（C500 真实加载权重推理 / 不训练）'}）",
        f"- 平台：{res['platform']}；命令：`{res['command']}`；耗时：{res['elapsed_s']}s",
        f"- checkpoint：`{ck['path']}`；期望 sha256 `{ck['expected_sha256']}`；"
        f"文件存在：{ck['exists']}；实测 sha：{ck['actual_sha256'] or '未读取'}；校验：{ck['verified']}{prov}",
        f"- 探针：30 题（L1 前 30）；set sha `{res['probe'].get('set_sha256')}`；"
        f"source sha `{res['probe'].get('source_file_sha256')}`；decode config sha `{res['probe'].get('decode_config_sha256')}`",
        f"- 复用评测：`{res['eval'].get('path')}`（MIX2 归档全量 G2，model sha `{res['eval'].get('model_sha256')}`，匹配：{res['eval'].get('model_sha_matches')}）",
        "",
        ("> 环境说明：本机/C500 未挂载 `/home/lightprism/exp_work/out/MIX2/best.pt`，未重新加载权重推理；"
         "面板 1b/2 复用归档的 MIX2 评测行（同 checkpoint sha、冻结探针前 30 题），面板 1a/3 如实记为 unavailable，绝不伪造数字。"
         if res["task"] == "T-1770" else
         "> 环境说明：本报告在 C500 上真实加载 weights-only slim `MIX2_best.pt` 重新推理；"
         "面板 1a 来自 teacher-forced 决策预测表，面板 1b/2 来自 30 题真实贪心生成与 `<V:…>` 位置概率，"
         "面板 3 来自 60 条 smoke 配对真实续写生成的 `generated_post_code`；未测项如实 unavailable。"),
        "",
        "## 三面板主表",
        "",
        "| 面板 | 指标 | 数值 | 说明 |",
        "|---|---|---:|---|",
        f"| 1a teacher-forced | n / micro acc / verdict | {p1a.get('n')} / {p1a.get('accuracy_micro')} / {p1a.get('verdict')} | {p1a.get('status')}；{p1a.get('unavailable_reason') or '实测'} |",
        f"| 1b 自由生成 | 决策 token 数 / 总 token | {p1b.get('decision_token_count')} / {p1b.get('total_tokens')} | 子词 token 口径 |",
        f"| 1b 自由生成 | 决策密度 pooled / per-task | {p1b.get('decision_density_pooled')} / {p1b.get('decision_density_mean_per_task')} | 与 T-1768 同口径 |",
        f"| 1b 自由生成 | 合法决策率 / 精确匹配率 | {p1b.get('legal_decision_rate')} / {p1b.get('legal_decision_exact_match_rate')} | 无真值决策序列时 null，不编造 |",
        f"| 1a↔1b 对照 | contrast | `{p1b.get('contrast_label') or (res.get('contrast') or {}).get('label', 'n/a')}` | {'1a 已实测，1b 为贪心生成统计' if p1a.get('status') == 'measured' else '1a 未测，不做“会读不会吐”强判'} |",
        f"| 2 验证校准 | n / n_with_probs | {p2.get('n')} / {p2.get('n_with_probs')} | {'概率来自 <V:…> logits softmax' if p2.get('n_with_probs') else '无概率字段'} |",
        f"| 2 验证校准 | 标签分布 | `{json.dumps(p2.get('label_counts'), ensure_ascii=False)}` | 语义/检查结果推导 |",
        f"| 2 验证校准 | 预测分布 | `{json.dumps(p2.get('prediction_counts'), ensure_ascii=False)}` | 生成文本最后一个 `<V:…>` |",
        f"| 2 验证校准 | ECE / Brier(multi) / Brier(PASS) | {p2.get('ece')} / {p2.get('brier_multiclass')} / {p2.get('brier_pass_binary')} | 无概率→null，不伪造 |",
        f"| 2 验证校准 | 盲 PASS 率(失败分母) / 失败召回 | {p2.get('blind_pass_rate_over_failures')} / {p2.get('failure_recall')} | 盲 PASS {p2.get('blind_pass_count')}/{p2.get('failure_total')} |",
        f"| 2 验证校准 | PASS precision / recall | {p2.get('pass_precision')} / {p2.get('pass_recall')} | TP {p2.get('pass_true_positive')} / pred {p2.get('pass_pred_total')} / gold {p2.get('pass_gold_total')} |",
        f"| 2 验证校准 | err_total / err_reliability | {p2.get('err_total')} / {p2.get('err_reliability')} | ERR<50 仅方向参考 |",
        f"| 3 修复 edit-F1 | n / micro_f1 / macro_f1 | {p3.get('n')} / {p3.get('micro_f1')} / {p3.get('macro_f1')} | {p3.get('status')}；smoke 配对 {p3.get('smoke_pairs_rows')} 条 |",
        "",
        "## 面板 1a 逐点明细（T-1769 探针审计 + 1a 当前状态）",
        "",
        f"- 1a 状态：**{p1a.get('status')}**；低样本点：{p1a.get('low_power_points')}；"
        f"原因：{p1a.get('unavailable_reason') or '无'}",
        "",
        "T-1769 审计（`reports/probe_power_audit_2026-12.json`）结论：**%s**；flags=`%s`。" % (
            res["t1769_audit"].get("verdict"), json.dumps(res["t1769_audit"].get("flags"), ensure_ascii=False)),
        "",
        "## 预注册归因判定（T-1768 §2 判定树）",
        "",
        "- 触发项（按优先级）：**%s**" % json.dumps(res["attribution"]["triggered"], ensure_ascii=False),
        "- 结论枚举：**%s**" % json.dumps(res["attribution"]["attribution"], ensure_ascii=False),
    ]
    for item, reasons in (res["attribution"].get("reasons") or {}).items():
        lines.append(f"  - `{item}`：{'; '.join(reasons)}")
    lines += [
        "",
        "### 各结论引用数字与区间",
        "",
        f"- `probe_power_insufficient`（优先级 1）：由 T-1769 审计独立触发——241 条/1,456 个决策 token/7 点/15 类；"
        f"FIX n=10 low_power（<20）；SAFE 多数类 100%、EDIT 95.9%、PLAN 92.5%、CTX 91.3%、RETRY 90.9% 均 ≥90%；"
        f"FIX Wilson 95% 宽度 27.8pp >20pp。",
        f"- 面板 2 方向性观察（ERR={p2.get('err_total')}，{'仅方向参考' if p2.get('err_total', 0) < 50 else '可作正式参考'}）："
        f"n_with_probs={p2.get('n_with_probs')}；盲 PASS {p2.get('blind_pass_count')}/{p2.get('failure_total')}="
        f"{p2.get('blind_pass_rate_over_failures')}；PASS precision {p2.get('pass_precision')}；"
        f"ECE={p2.get('ece')}，Brier={p2.get('brier_multiclass')}。",
        (f"- 面板 3：n={p3.get('n')}（未测，缺 generated_post_code），不参与 missing_edit_supervision 判定。"
         if p3.get("status") != "measured" else
         f"- 面板 3：n={p3.get('n')}，micro_f1={p3.get('micro_f1')}，macro_f1={p3.get('macro_f1')}，"
         f"normalized_exact_match_rate={p3.get('normalized_exact_match_rate')}。"),
        (f"- 面板 1a：{p1a.get('status')}，不以 unknown 写成 pass，也不据此判 capacity_300m_insufficient。"
         if p1a.get("status") != "measured" else
         f"- 面板 1a：measured，n={p1a.get('n')}，micro_acc={p1a.get('accuracy_micro')}，"
         f"majority_baseline_macro={p1a.get('majority_class_baseline_macro')}，verdict={p1a.get('verdict')}，"
         f"low_power_points={p1a.get('low_power_points')}。"),
        "",
        ("### 下一步（单变量）" if res["task"] == "T-1770" else "### 下一步（按预注册）"),
        "",
        ("- 按优先级 1：先按 T-1769 均衡扩充探针集（少数类补到 ≥30 条/点，零支撑项如实保留 low_power）并重算 1a；不改模型、不训练。"
         if res["task"] == "T-1770" else
         "- 本卡只做真机诊断（不训练、不改题面/checker/TokenSpace）；后续按 `lightprism-c500` 预注册卡执行。"),
        ("- T-1769 已生成 `data/runtime/decisions_probe_balanced.jsonl`（402 行，sha 见审计 JSON）；后续在可用 C500 环境加载 MIX2 best.pt 产 1a 预测表与 3 的 generated_post_code 后再复测。"
         if res["task"] == "T-1770" else
         "- 面板 1a 使用 `data/runtime/decisions_probe_balanced.jsonl`（402 行，T-1769 均衡扩充探针）；面板 2 概率来自 `<V:…>` 位置 logits 在 3 个可观测验证码上的 softmax。"),
        "",
        "## 未测/对照与诚实边界",
        "",
        f"- 未测面板：{res['unavailable_panels']}",
        "- 对照模型：MIX3FIX / COPYFT 未测（本环境无 checkpoint，不编造对照数字）。",
        "- checkpoint 文件存在时脚本强制校验 sha256=`%s`；本报告 %s 加载权重推理。" % (EXPECTED_CKPT_SHA, "未" if not ck["loaded"] else "已"),
        "- 不训练、不改模型权重/评测题面/expect/checker/G2 阈值；不把 `check_pass` 当语义通过；不把 unknown/low_power 写成 pass。",
        "",
        "> AI生成",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-1770 MIX2 三面板诊断")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    ap.add_argument("--eval-json", default=str(DEFAULT_EVAL_JSON))
    ap.add_argument("--probe-audit", default=str(DEFAULT_PROBE_AUDIT))
    ap.add_argument("--preds", "--preds-path", dest="preds", default=str(DEFAULT_PREDS))
    ap.add_argument("--repair-preds", "--repair-preds-path", dest="repair_preds",
                    default=str(DEFAULT_REPAIR_PREDS))
    ap.add_argument("--smoke-pairs", default=str(DEFAULT_SMOKE_PAIRS))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    args = ap.parse_args(argv)
    res = run(checkpoint=Path(args.checkpoint), eval_json=Path(args.eval_json),
              probe_audit=Path(args.probe_audit), preds_path=Path(args.preds),
              repair_preds_path=Path(args.repair_preds), smoke_pairs=Path(args.smoke_pairs))
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(res), encoding="utf-8")
    print(f"[T-1770] attribution={res['attribution']['attribution']} "
          f"unavailable={res['unavailable_panels']} panels='1b:{res['panels']['1b_decision_free_generation']['decision_token_count']} tokens'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
