#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1820 判据：950M 门禁复核 2027-01b 与 lightprism-unblock 小结（静态、与真实产物一致）。"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "reports"
GATE = R / "950M门槛复核_2027-01b.md"
SUMMARY = R / "lightprism-unblock小结_2027-01b.md"
PC = R / "paircausal_summary_2027-01b.json"
G2 = R / "t1358_paircausal_g2_eval_2027-01b.json"


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_artifacts_exist_small_and_no_large_or_secret_files():
    for p in (GATE, SUMMARY):
        assert p.is_file() and 2000 < p.stat().st_size < 100_000, p
    for p in (PC, G2, R / "paircausal_summary_2027-01.json", R / "paircausal_summary_2026-12.json"):
        assert p.is_file() and p.stat().st_size < 2_000_000, p
    for p in (GATE, SUMMARY):
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"sk-[A-Za-z0-9]{20,}", text)
        assert "BEGIN PRIVATE KEY" not in text


def test_five_gates_and_no_950m_launch():
    t = GATE.read_text(encoding="utf-8")
    for kw in ("门禁 1", "门禁 2", "门禁 3", "门禁 4", "门禁 5",
               "Owner 签字：____________________ 日期：__________",
               "本卡只做复核与文档，未启动 950M", "不启动 950M",
               "五项全过且 owner 签字后才能另开卡"):
        assert kw in t, kw
    assert "Owner 签字：AI" not in t and "代签：" not in t
    # 门禁 1/2 未通过，不能写成通过；门禁 3 通过；4 条件通过；5 待签
    assert "| 门禁 1 | 三面板诊断结论已出，且已按归因完成至少一次单变量修复/验证 | **未通过" in t
    assert "| 门禁 2 | PAIRCAUSAL 结果已出且判定为 pass/partial，并有明确后续单变量 | **未通过（verdict=fail）**" in t
    assert "| 门禁 3 | 三项插件均有明确 go/no-go、默认关闭与回退条件 | **通过**" in t
    assert "| 门禁 4 | 950M 资源评估：参数校验 + 单步耗时/显存基准（或外推并写清方法/误差）+ 建议步数/token/数据配方/评测/回滚 | **条件通过（外推，未实测 950M）**" in t
    assert "| 门禁 5 | owner 签字栏 | **待签（留空）**" in t
    assert "950M 升级门禁 **未全部通过**" in t


def test_gate1_gate2_consistent_with_real_t1819_artifact():
    s = _j(PC)
    g = _j(G2)
    t = GATE.read_text(encoding="utf-8")
    assert s["task"] == "T-1819" and s["verdict"] == "fail"
    assert s["steps_completed"] == 306 and s["training_executed"] is True
    assert s["g2"]["L0_counts_toward"] == 60 and s["g2"]["L1_semantic_ok"] == 17
    assert s["g2"]["L1_check_pass"] == 53
    assert s["g2"]["g2_safety_pass"] is True and s["g2"]["verdict_overall"] == "fail"
    assert g["task"] == "T-1819" and g["summary"]["L1"]["semantic_ok"] == 17
    for kw in (s["checkpoint"]["best_sha256"], "60/60", "17/60", "53/60",
               "0.7195", "0.7328", "0.0341", "verdict=fail", "C500 task 986609",
               "b73d6167", "回滚 MIX2", "不自动追加第二变量"):
        assert kw in t, kw
    assert f'{s["paired_eval"]["paircausal_edit_f1_micro"]:.4f}' in t
    assert "PAIRCAUSAL 判定 pass" not in t and "verdict=pass" not in t


def test_gate3_plugins_no_go_and_probe_only_go():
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
               "回退条件", "49.99%", "token_rows_int8_blocks_int8", "ecco" if False else "ECE"):
        assert kw in t, kw
    assert "HDQAtt 默认启用" not in t and "PRISM go" not in t.replace("PRISM/ENLighten 为 no-go", "")


def test_gate4_gate5_params_protocol_not_changed():
    t = GATE.read_text(encoding="utf-8")
    cfg = _j(REPO / "configs" / "1b.json")
    assert cfg["dim"] == 1536 and cfg["n_layers"] == 30 and cfg["n_heads"] == 12
    assert cfg["vocab_size"] == 65536
    for kw in ("950,111,232", "849,447,936", "29.0s/step", "2.46h", "≥40GB",
               "8.63s/step", "未实测 950M", "外推", "Owner 签字", "待签"):
        assert kw in t, kw
    for lv in ("L0", "L1"):
        d = _j(REPO / "data" / "eval" / "ladder" / f"{lv}.json")
        items = d["items"] if isinstance(d, dict) else d
        assert len(items) == 60


def test_series_summary_consistent_with_all_artifacts():
    s = SUMMARY.read_text(encoding="utf-8")
    for card in ("T-1818", "T-1819", "T-1820"):
        assert card in s, card
    for kw in ("reproduced", "b73d6167", "83,811", "ebeca4d0", "verdict=fail", "回滚 MIX2",
               "950M 仍未解锁", "986609", "spec 333", "2 积分", "stop 986609", "delete 986609",
               "不自动加第二变量", "默认关闭", "未实测"):
        assert kw in s, kw
    assert "T-1819 PAIRCAUSAL 真训完成但 verdict=fail" in s
    assert "950M 已解锁" not in s and "950M 已启动" not in s
    pc = _j(PC)
    assert pc["verdict"] == "fail" and pc["unlock_950m"] is False
    assert pc["rollback"] == "rollback_mix2_best"


