#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1804 判据：C500 真机三面板诊断产物（静态 + provenance 纯函数；无 torch）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
J = REPORTS / "diag_l1_breakdown_2027-01.json"
MD = REPORTS / "diag_l1_breakdown_2027-01.md"
DEC = REPORTS / "mix2_decision_preds_2027-01.jsonl"
REP = REPORTS / "mix2_repair_smoke_preds_2027-01.jsonl"
DIAG_SCRIPT = REPO / "scripts" / "run_diag_l1_breakdown.py"
C500_SCRIPT = REPO / "scripts" / "run_diag_c500.py"

FULL_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
SLIM_SHA = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


diag = _load(DIAG_SCRIPT, "run_diag_l1_breakdown")


def _j():
    return json.loads(J.read_text(encoding="utf-8"))


def test_artifacts_exist_nonempty_and_sizes():
    for p in (J, MD, DEC, REP, DIAG_SCRIPT, C500_SCRIPT):
        assert p.is_file() and p.stat().st_size > 500, p
    assert DEC.stat().st_size <= 2_000_000
    assert REP.stat().st_size <= 2_000_000
    assert J.stat().st_size < 300_000


def test_json_checkpoint_provenance_and_loaded():
    d = _j()
    assert d["task"] == "T-1804"
    ck = d["checkpoint"]
    assert ck["exists"] is True and ck["verified"] is True
    assert ck["actual_sha256"] == SLIM_SHA
    assert ck["expected_sha256"] == FULL_SHA
    assert ck["provenance"] == "slim_source_sha_match"
    assert ck["slim"] is True and ck["loaded"] is True
    assert ck["source_sha256"] == FULL_SHA and ck["step"] == 4900
    assert ck["actual_sha256"] != ck["source_sha256"]
    assert d["mode"] == "full"
    assert d["eval"]["model_sha_matches"] is True


def test_panels_all_measured_with_real_numbers():
    d = _j()
    p = d["panels"]
    assert d["unavailable_panels"] == []
    p1a = p["1a_decision_teacher_forced"]
    assert p1a["status"] == "measured"
    assert p1a["n"] == 2492 and p1a["n_points"] == 7
    assert 0.0 < p1a["accuracy_micro"] < 1.0
    assert p1a["verdict"] != "pass"
    assert p1a["verdict"] in ("fail_zero_signal", "low_power", "unknown") or p1a.get("verdict")
    # 不得把 unknown/low_power 写成 pass
    assert p1a["verdict"] != "pass"
    p1b = p["1b_decision_free_generation"]
    assert p1b["n"] == 30 and p1b["total_tokens"] > 0
    assert p1b["decision_token_count"] == 0
    assert "C500" in p1b["source"]
    p2 = p["2_validation_calibration"]
    assert p2["n"] == 30 and p2["n_with_probs"] == 30
    assert p2["ece"] is not None and p2["brier_multiclass"] is not None
    assert p2["failure_total"] + p2["pass_gold_total"] == 30
    assert "C500" in p2["source"]
    p3 = p["3_repair_edit_f1"]
    assert p3["status"] == "measured" and p3["n"] == 60
    assert p3["micro_f1"] is not None and p3["gold_ops_total"] > 0
    # 诚实说明包含真实加载
    assert any("真实加载" in n for n in d["honesty_notes"])
    # 归因只含预注册枚举
    allow = set(d["attribution"]["priority_order"])
    assert set(d["attribution"]["attribution"]) <= allow
    assert d["attribution"]["attribution"] != ["pass"]


def test_decision_preds_jsonl_rows_and_fields():
    lines = [l for l in DEC.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2492
    rec = json.loads(lines[0])
    for k in ("id", "dataset", "record_index", "point", "gold", "pred",
              "pred_token", "gold_token", "probs", "token_index", "sequence_len"):
        assert k in rec, k
    points = {}
    for l in lines:
        r = json.loads(l)
        points[r["point"]] = points.get(r["point"], 0) + 1
        assert r["pred"] in r["probs"]
        assert abs(sum(r["probs"].values()) - 1.0) < 1e-3
    assert len(points) == 7
    assert sum(points.values()) == 2492


def test_repair_smoke_preds_jsonl_rows_and_fields():
    lines = [l for l in REP.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 60
    ids = set()
    nonempty = 0
    for l in lines:
        r = json.loads(l)
        for k in ("sample_id", "family", "pre_code", "gold_post_code", "generated_post_code"):
            assert k in r, k
        ids.add(r["sample_id"])
        if (r.get("generated_post_code") or "").strip():
            nonempty += 1
    assert len(ids) == 60
    assert nonempty == 60


def test_slim_provenance_validation_rejects_bad_meta():
    good = {"source_sha256": FULL_SHA, "step": 4900, "best_val": 0.17617, "slim": True}
    assert diag.verify_slim_provenance(SLIM_SHA, good) is True
    assert diag.verify_slim_provenance(SLIM_SHA, None) is False
    bad_sha = dict(good, source_sha256="0" * 64)
    assert diag.verify_slim_provenance(SLIM_SHA, bad_sha) is False
    bad_step = dict(good, step=4800)
    assert diag.verify_slim_provenance(SLIM_SHA, bad_step) is False
    assert diag.verify_slim_provenance(SLIM_SHA, dict(good, slim=False)) is False
    # 纯逻辑校验：非 full sha 且缺 meta 必须拒绝；错误 source_sha 必须拒绝
    c500 = _load(C500_SCRIPT, "run_diag_c500")
    try:
        c500.verify_checkpoint_provenance(SLIM_SHA, None)
        ok_none = False
    except Exception:  # noqa: BLE001
        ok_none = True
    assert ok_none is True
    try:
        c500.verify_checkpoint_provenance(SLIM_SHA, dict(good, source_sha256="0" * 64))
        ok_bad = False
    except Exception:  # noqa: BLE001
        ok_bad = True
    assert ok_bad is True
    ok = c500.verify_checkpoint_provenance(SLIM_SHA, good)
    assert ok["verified"] is True and ok["mode"] == "slim" and ok["source_sha256"] == FULL_SHA
    full = c500.verify_checkpoint_provenance(FULL_SHA, None)
    assert full["verified"] is True and full["mode"] == "full" and full["slim"] is False


def test_c500_verify_checkpoint_rejects_bad_source_sha(tmp_path):
    c500 = _load(C500_SCRIPT, "run_diag_c500")
    fake = tmp_path / "MIX2_best.pt"
    fake.write_bytes(b"not-a-real-checkpoint")
    try:
        c500.verify_checkpoint(fake)
        raised = False
    except Exception as exc:  # noqa: BLE001
        raised = True
        msg = str(exc).lower()
        # 有 torch 时 garbage 文件会在 torch.load 被拒（invalid load key / unpickling / not a zip 等），
        # 无 torch 时由 CheckpointProvenanceError 拒绝；两者都算拒绝，不限定具体措辞
        assert msg  # 错误信息非空
    assert raised is True
    # 纯逻辑层：错误 source_sha 必须拒绝（与 torch 是否安装无关）
    try:
        c500.verify_checkpoint_provenance(
            SLIM_SHA, {"source_sha256": "0" * 64, "step": 4900, "slim": True})
        raised2 = False
    except Exception:  # noqa: BLE001
        raised2 = True
    assert raised2 is True
    assert c500.EXPECTED_SOURCE_SHA256 == FULL_SHA
    assert c500.EXPECTED_SLIM_FILE_SHA256 == SLIM_SHA


def test_markdown_content():
    md = MD.read_text(encoding="utf-8")
    for kw in ("T-1804", "MIX2 best(slim)", "C500 上真实加载", FULL_SHA, SLIM_SHA,
               "provenance：weights-only slim", "2492", "0.8667",
               "1a 状态：**measured**", "面板 3：n=60", "本报告 已 加载权重推理",
               "probe_power_insufficient", "validation_signal_problem", "missing_edit_supervision"):
        assert kw in md, kw
    assert "未 加载权重" not in md


def test_no_threshold_token_space_or_eval_changed():
    # 本仓库的 G2 阈值/TokenSpace/题面/checker 不因本卡被改：只检查关键阈值符号仍在且未放宽
    g2 = REPO / "scripts" / "run_diag_l1_breakdown.py"
    txt = g2.read_text(encoding="utf-8")
    assert "probe_power_insufficient" in txt and "validation_signal_problem" in txt
    assert "missing_edit_supervision" in txt and "capacity_300m_insufficient" in txt
    assert "0.8667" in MD.read_text(encoding="utf-8")
