#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1840 判据：950M 门禁复核 2027-01c 与 lightprism-pairfix 小结（与真实产物一致）。"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "reports"
GATE = R / "950M门槛复核_2027-01c.md"
SUMMARY = R / "lightprism-pairfix小结_2027-01c.md"
PC = R / "paircausal_maskdec_summary_2027-01c.json"
G2 = R / "t1358_paircausal_maskdec_g2_eval_2027-01c.json"


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_artifacts_exist_small_and_no_secrets():
    for p in (GATE, SUMMARY):
        assert p.is_file() and 2000 < p.stat().st_size < 100_000, p
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"sk-[A-Za-z0-9]{20,}", text)
        assert "BEGIN PRIVATE KEY" not in text
    for p in (PC, G2, R / "paircausal_summary_2027-01b.json", R / "paircausal_summary_2027-01.json"):
        assert p.is_file() and p.stat().st_size < 2_000_000, p


def test_five_gates_and_no_950m_launch():
    s = _j(PC)
    t = GATE.read_text(encoding="utf-8")
    for kw in ("门禁 1", "门禁 2", "门禁 3", "门禁 4", "门禁 5",
               "Owner 签字：____________________ 日期：__________",
               "本卡只做复核与文档，未启动 950M", "不启动 950M",
               "五项全过且 owner 签字后才能另开卡"):
        assert kw in t, kw
    assert "Owner 签字：AI" not in t and "代签：" not in t
    expected12 = "**通过" if s["verdict"] in ("pass", "partial") else "**未通过"
    for n in ("门禁 1", "门禁 2"):
        line = [ln for ln in t.splitlines() if ln.startswith(f"| {n} |")]
        assert line and expected12 in line[0], (n, expected12)
    assert "| 门禁 3 | 三项插件均有明确 go/no-go、默认关闭与回退条件 | **通过**" in t
    assert "| 门禁 4 | 950M 资源评估：参数校验 + 单步耗时/显存基准（或外推并写清方法/误差）+ 建议步数/token/数据配方/评测/回滚 | **条件通过（外推，未实测 950M）**" in t
    assert "| 门禁 5 | owner 签字栏 | **待签（留空）**" in t
    assert "950M 升级门禁 **未全部通过**" in t


def test_gate12_consistent_with_t1839_real_artifact():
    s = _j(PC)
    g = _j(G2)
    t = GATE.read_text(encoding="utf-8")
    assert s["task"] == "T-1839" and s["name"] == "PAIRCAUSAL_MASKDEC"
    assert s["verdict"] in ("pass", "partial", "fail")
    assert s["steps_completed"] == 306 and s["training_executed"] is True
    assert s["preregistration"]["maskdec"]["expected_ok"] is True
    assert s["preregistration"]["maskdec"]["actual_runtime"]["masked_total"] == 27000
    assert g["model"]["sha256"] == s["checkpoint"]["best_sha256"]
    for kw in (s["checkpoint"]["best_sha256"], f"{s['g2']['L0_counts_toward']}/60",
               f"{s['g2']['L1_semantic_ok']}/60", f"{s['g2']['L1_check_pass']}/60",
               f"verdict={s['verdict']}", "T-1837", "T-1838", "27,000", "PAIRCAUSAL_MASKDEC"):
        assert kw in t, kw
    assert f"{s['panels']['1a']['accuracy_micro']:.4f}" in t
    assert f"{s['panels']['2']['ece']:.4f}" in t
    assert f"{s['panels']['3']['micro_f1']:.4f}" in t
    assert f"{s['paired_eval']['paircausal_edit_f1_micro']:.4f}" in t
    assert f"{s['paired_eval']['edit_f1_micro_delta_pp']:+.2f}pp" in t
    if s["verdict"] == "fail":
        assert "回滚 MIX2" in t
    assert "PAIRCAUSAL 判定 pass" not in t and "verdict=pass" not in t


def test_gate3_plugins_default_closed():
    t = GATE.read_text(encoding="utf-8")
    prism = _j(R / "prism_block_selection_bench_2027-01.json")
    enl = _j(R / "enlighten_lowrank_sparse_2027-01.json")
    hdq = _j(R / "hdqatt_probe_2027-01.json")
    assert prism["readiness"] == "no-go"
    assert enl["decision"] == "no-go"
    assert hdq["decision"] == "go"
    by = {r["plan"]: r for r in hdq["scan_results"]}
    assert by["token_rows_int8_blocks_int8"]["decision"] == "go"
    assert by["token_rows_int8_blocks_fp16"]["decision"] == "no-go"
    assert by["token_rows_int4_blocks_int4"]["decision"] == "no-go"
    assert prism["quality_eval"]["plugin_default_enabled"] is False
    assert hdq["control_tokens"]["count"] == 28
    for kw in ("PRISM", "ENLighten", "HDQAtt", "no-go", "probe-only", "默认关闭",
               "回退条件", "49.99%", "token_rows_int8_blocks_int8", "ECE"):
        assert kw in t, kw


def test_gate4_gate5_params_and_redlines():
    t = GATE.read_text(encoding="utf-8")
    cfg = _j(REPO / "configs" / "1b.json")
    assert cfg["dim"] == 1536 and cfg["n_layers"] == 30 and cfg["n_heads"] == 12 and cfg["vocab_size"] == 65536
    for kw in ("950,111,232", "849,447,936", "29.0s/step", "2.46h", "≥40GB",
               "8.63s/step", "未实测 950M", "外推", "Owner 签字", "待签"):
        assert kw in t, kw
    for lv in ("L0", "L1"):
        d = _j(REPO / "data" / "eval" / "ladder" / f"{lv}.json")
        items = d["items"] if isinstance(d, dict) else d
        assert len(items) == 60
    old = _j(R / "paircausal_summary_2027-01b.json")
    assert old["task"] == "T-1819" and old["verdict"] == "fail"
    assert (R / "950M门槛复核_2027-01b.md").is_file()


def test_series_summary_consistent_with_all_artifacts():
    s = SUMMARY.read_text(encoding="utf-8")
    p = _j(PC)
    for card in ("T-1837", "T-1838", "T-1839", "T-1840"):
        assert card in s, card
    tid = str(p["platform"]["task_id"])
    for kw in ("reproduced" if False else "PAIRCAUSAL_MASKDEC", "27,000", f"verdict={p['verdict']}",
               p["checkpoint"]["best_sha256"], "986" if False else tid, "stop", "delete",
               "950M 仍未解锁", "不自动加第二变量", "默认关闭", "未实测"):
        assert kw in s, kw
    assert p["unlock_950m"] is False
    if p["verdict"] == "fail":
        assert p["rollback"] == "rollback_mix2_best" and "回滚 MIX2" in s
    assert "950M 已解锁" not in s and "950M 已启动" not in s
