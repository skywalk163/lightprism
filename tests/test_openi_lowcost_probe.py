#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1803 判据：OpenI 1 积分档探测记录与成本基准（只读、纯静态 + 纯函数）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "probe_openi_lowcost.py"
JSON_PATH = REPO / "reports" / "openi_lowcost_probe_2027-01.json"
MD_PATH = REPO / "reports" / "OpenI低成本档探测_2027-01.md"


def _load_mod():
    spec = importlib.util.spec_from_file_location("probe_openi_lowcost", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


mod = _load_mod()


def _data():
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


def test_script_importable_and_report_files_exist():
    assert callable(mod.build_report)
    assert JSON_PATH.is_file() and JSON_PATH.stat().st_size > 2000
    assert MD_PATH.is_file() and MD_PATH.stat().st_size > 1500


def test_specs_table_covers_five_candidates():
    d = _data()
    rows = {int(r["spec_id"]): r for r in d["specs_candidates"]}
    assert set(rows) >= {269, 229, 266, 333, 328}
    exp = {
        269: ("DCU", "Z100L", 1, 32, 1.0, True),
        229: ("GCU", "ENFLAME-T20", 1, 32, 1.0, True),
        266: ("ILUVATAR-GPGPU", "BI-V100", 1, 32, 1.0, False),
        333: ("METAX-GPGPU", "C500", 1, 64, 2.0, True),
        328: ("NPU", "ASCEND910", 1, 32, 2.0, False),
    }
    for sid, (src, card, cards, vram, price, ext) in exp.items():
        r = rows[sid]
        assert r["compute_source"] == src
        assert r["acc_card_type"] == card
        assert r["cards"] == cards
        assert r["accelerator_memory_gib"] == vram
        assert float(r["unit_price_points_per_hour"]) == price
        assert bool(r["external_image_supported"]) is ext
        assert r["note"]


def test_recorded_events_are_failures_not_success():
    d = _data()
    events = d["observed_events"]
    z = [e for e in events if e["acc_card_type"] == "Z100L"]
    assert len(z) == 2
    for e in z:
        assert e["started"] is False
        assert e["start_time"] is None
        assert e["end_time"] is None
        assert "ErrImagePull" in e["failure_event"]
        assert "unauthorized" in e["failure_event"]
        assert float(e["cost_points"]) == 0.0
        assert "No deduction" in e["cost_status"]
        assert e["cleaned_up"] is True
    c500 = [e for e in events if e.get("task_id") == 986259]
    assert len(c500) == 1
    assert c500[0]["phase"] == "CENTER_PENDING"
    assert c500[0]["started"] is False
    assert "FailedScheduling" in c500[0]["failure_event"]
    assert c500[0]["wait_s_before_stop"] == 40
    assert d["observed_lowcost_failure_count"] == 2
    assert d["external_image_probe"]["attempted"] is False
    assert d["external_image_probe"]["success"] is False


def test_history_table_real_waits_and_failures():
    d = _data()
    hist = {int(h["task_id"]): h for h in d["history_startup"]}
    assert set(hist) >= {985566, 982396, 983030, 982373, 962140, 960608, 960525, 960508}
    assert hist[985566]["wait_s"] == 4941
    assert hist[982396]["wait_s"] == 21
    assert hist[982396]["formatted_duration"] == "57:45:19"
    assert hist[982396]["started"] is True
    assert hist[983030]["phase"] == "SUBMIT_FAILED"
    assert hist[983030]["outcome"] == "submit_failed"
    assert hist[982373]["started"] is False and hist[982373]["outcome"] == "never_started"
    assert hist[962140]["wait_s"] == 3330
    for tid in (960608, 960525, 960508):
        assert hist[tid]["started"] is False
        assert hist[tid]["wait_s"] is None


def test_cost_formula_and_breakeven():
    assert abs(mod.points_per_experiment(2, 8.63) - 1.4671) < 1e-3
    assert abs(mod.points_per_experiment(1, 25.0) - 2.125) < 1e-3
    assert abs(mod.lowcost_breakeven_s_per_step(1.4671, 1.0) - 17.26) < 0.01
    d = _data()
    cm = d["cost_model"]
    assert "单价 × (306 × 实测 s/step / 3600)" in cm["formula"]
    assert cm["steps"] == 306
    assert cm["c500_anchor"]["points_per_306_steps"] == 1.4671
    assert abs(cm["c500_anchor"]["points_per_306_steps"] - 1.47) < 0.01
    assert cm["lowcost_breakeven"]["max_s_per_step_to_beat_c500"] == 17.26
    assert "32GB" in cm["vram_note"] and "950M" in cm["vram_note"]


def test_go_no_go_explicit_and_no_false_success():
    d = _data()
    g = d["go_no_go"]
    assert g["decision"] == "no-go"
    assert g["low_cost_tier_as_regular_training_channel"] is False
    assert g["c500_remains_primary"] is True
    assert "ErrImagePull" in g["reason"] or "unauthorized" in g["reason"]
    assert "17.26" in g["reason"] or "17.3" in g["reason"]
    assert g["upgrade_condition"]
    md = MD_PATH.read_text(encoding="utf-8")
    for kw in ("no-go", "spec 269", "spec 333", "ErrImagePull", "1.47", "17.26", "32GB", "950M", "No deduction"):
        assert kw in md, kw
    # 未启动事件不得写成成功
    for e in d["observed_events"]:
        if not e["started"]:
            assert e.get("outcome") not in ("success", "started", "pass")
