#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1600: L1 prompt -> expect determinism audit (zero-training, CPU only).

Reads the committed STEPS612 G2 eval JSON (same L1 prompts/expects as
T-1542/T-1544) and the T-1488 compositional short-solutions summary, and
writes a deterministic audit of all 12 L1 groups / 60 tasks:

* which L1 tasks can be uniquely derived from their prompt alone;
* which prompts omit operands or require unstated outputs / literal labels;
* how the T-1488 training families align to the fully specified L1 groups.

This script performs no training, does not change any prompt/expect/checker/
guard/G2 threshold, and never copies L1 prompts/expects into training data.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_JSON = ROOT / "reports" / "t1358_steps612_g2_eval_2026-12.json"
SUMMARY_JSON = ROOT / "reports" / "compositional_short_solutions_summary_2026-12.json"
OUT_JSON = ROOT / "reports" / "t1358_l1_spec_audit_2026-12.json"

# Primary, mutually-exclusive classification per L1 group.  Every group has 5
# tasks with the same prompt template (only operands vary), so auditing at
# group granularity covers all 60 tasks; the script also records task_ids.
GROUPS = OrderedDict([
    ("L1-01", {
        "spec_status": "fully_specified",
        "reasons": [
            "prompt 给出列表 [6,15,24,3,17] 与三项输出（总和、最大值、总和减最大值），输出语义与顺序明确",
            "expect 65/24/41 与 prompt 可唯一推导结果一致",
        ],
    }),
    ("L1-02", {
        "spec_status": "missing_operand",
        "reasons": [
            "prompt 仅说“三行数据分别求和”，未给出三行具体数字，无法推出 19/21/24/64",
        ],
    }),
    ("L1-03", {
        "spec_status": "underspecified_output_or_label",
        "reasons": [
            "prompt 未要求输出“总和×2=42”",
            "prompt 未指定结束字面量“结束”；训练族固定用“还剩/完成”，与 L1 期望“剩余/结束”不一致",
        ],
    }),
    ("L1-04", {
        "spec_status": "underspecified_output_or_label",
        "reasons": [
            "prompt 要求最大值与首次下标并统计大于最大值减 1 的个数，但 expect 第 4 行 30 是“最大值+下标”，题面未要求输出该项",
        ],
    }),
    ("L1-05", {
        "spec_status": "fully_specified",
        "reasons": [
            "prompt 给出评级阈值（90/60）、标签（优秀/及格/不及格）、三个分数 30/10/0 及输出及格人数",
            "expect 不及格/不及格/不及格/0 可由题面唯一推出（范围判断/输出每项评级属常规语义）",
        ],
    }),
    ("L1-06", {
        "spec_status": "missing_operand",
        "reasons": [
            "prompt 未给出两个等长列表的具体元素，无法推出 36/72/27/2/137/18769",
            "prompt 也未要求输出平方(甲[0])/平方(乙[0]) 即 16/81 两行",
        ],
    }),
    ("L1-07", {
        "spec_status": "underspecified_output_or_label",
        "reasons": [
            "prompt 说最后输出 3 项（整串、加倍后的串、再接一次的串），reference/expect 末尾实际输出 4 项：再接一次的串连续重复 2 次",
            "因此 expect 有 10 行，仅按 prompt 可推导为 9 行",
        ],
    }),
    ("L1-08", {
        "spec_status": "underspecified_output_or_label",
        "reasons": [
            "prompt 未指定比较词“后大”（训练族固定输出“前者大/后者大”），expect 使用“后大”",
            "prompt 未给出“其他几个数”的具体值，expect 额外两次调用 168/336 不可从题面推出",
        ],
    }),
    ("L1-09", {
        "spec_status": "fully_specified",
        "reasons": [
            "prompt 给出列表 [9,38,9,31,16] 与输出顺序：倒序逐行→总和→每项加总和逐行→首元素",
            "expect 16/31/9/38/9/103/112/141/112/134/119/9 与题面可唯一推导结果一致",
        ],
    }),
    ("L1-10", {
        "spec_status": "fully_specified",
        "reasons": [
            "prompt 给出范围 1..13、校验等式“和=次数乘次数加次数”、最后输出两倍值",
            "expect 91/13/0/182/26 可由题面唯一推出（两倍值指总和与次数的两倍）",
        ],
    }),
    ("L1-11", {
        "spec_status": "underspecified_output_or_label",
        "reasons": [
            "prompt 说求最小值与最大值并输出它们的差与乘积；expect 还额外输出 min=7、max=53 本身（4 行）",
        ],
    }),
    ("L1-12", {
        "spec_status": "missing_operand",
        "reasons": [
            "prompt 未给出姓名表与年龄表的具体内容，expect 姓名（清单/索引/归档）与年龄（42/32/23）无来源",
            "prompt 只要求姓名、年龄两倍与年龄合计，expect 还额外输出 97/194/97/0 四行",
        ],
    }),
])

# T-1488 training family alignment for the fully-specified L1 groups (plus
# L1-11 whose training family output happens to match its expect although the
# L1 prompt itself omits min/max output).
TRAIN_ALIGNMENT = OrderedDict([
    ("L1-01", {
        "family": "列表求和与最大差",
        "alignment": "match_stdout",
        "detail": "训练输出累计和/峰值/二者差 3 行，与 L1 expect 语义一致；仅 prompt 措辞（遍历循环 vs 两个函数）不同，stdout 判据不要求函数结构",
    }),
    ("L1-05", {
        "family": "评级分档条件函数",
        "alignment": "label_mismatch",
        "detail": "阈值 90/60 相同，但训练固定输出甲档/乙档/丙档，L1 期望优秀/及格/不及格；训练池没有任何优秀/及格/不及格标签样本",
    }),
    ("L1-09", {
        "family": "列表倒序求和加总和",
        "alignment": "order_mismatch",
        "detail": "训练先输出总和再倒序逐行输出；L1 期望先倒序逐行输出再输出总和，输出顺序不同",
    }),
    ("L1-10", {
        "family": "区间累加与校验函数",
        "alignment": "match_stdout",
        "detail": "训练随机区间（样例 6..16），L1 为 1..13；两边均为总和/个数/校验 0/总和×2/个数×2 5 行，语义与顺序一致",
    }),
    ("L1-11", {
        "family": "列表最小与最大",
        "alignment": "match_expect_prompt_underspecified",
        "detail": "训练输出低值/高值/差/积 4 行，与 L1 expect 完全同构；但 L1 prompt 本身未要求输出 min/max，属 prompt 欠定而训练族恰好覆盖",
    }),
])


def _load_eval():
    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    rows = data.get("L1_rows") or []
    if len(rows) != 60:
        raise AssertionError(f"expected 60 L1_rows, got {len(rows)}")
    return data, rows


def _load_families():
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    samples = data.get("samples") or []
    fam = {}
    for s in samples:
        name = s.get("family")
        if name and name not in fam:
            fam[name] = {
                "task": s.get("task", ""),
                "expected_stdout": s.get("expected_stdout", ""),
            }
    return data, fam


def build_audit():
    eval_data, rows = _load_eval()
    summary_data, families = _load_families()

    by_group = OrderedDict()
    for g in GROUPS:
        by_group[g] = []
    for r in rows:
        g = str(r.get("id", ""))[:5]
        if g not in by_group:
            raise AssertionError(f"unexpected L1 group {g!r} in row {r.get('id')!r}")
        by_group[g].append(r)

    groups_out = []
    for g, meta in GROUPS.items():
        gr = by_group[g]
        if len(gr) != 5:
            raise AssertionError(f"{g}: expected 5 tasks, got {len(gr)}")
        sample = gr[0]
        entry = OrderedDict([
            ("group", g),
            ("n_tasks", len(gr)),
            ("task_ids", [r.get("id") for r in gr]),
            ("spec_status", meta["spec_status"]),
            ("reasons", list(meta["reasons"])),
            ("prompt_sample", sample.get("prompt", "")),
            ("expect_sample", sample.get("expect", "")),
            ("reference_sample", sample.get("reference", "")),
        ])
        align = TRAIN_ALIGNMENT.get(g)
        if align:
            fam_name = align["family"]
            if fam_name not in families:
                raise AssertionError(f"training family missing from T-1488 summary: {fam_name}")
            entry["train_family"] = OrderedDict([
                ("family", fam_name),
                ("alignment", align["alignment"]),
                ("detail", align["detail"]),
                ("sample_task", families[fam_name]["task"]),
                ("sample_expected_stdout", families[fam_name]["expected_stdout"]),
            ])
        else:
            entry["train_family"] = None
        groups_out.append(entry)

    counts_groups = Counter(g["spec_status"] for g in groups_out)
    counts_tasks = Counter()
    for g in groups_out:
        counts_tasks[g["spec_status"]] += g["n_tasks"]

    fully_groups = [g["group"] for g in groups_out if g["spec_status"] == "fully_specified"]
    unders_groups = [g["group"] for g in groups_out if g["spec_status"] == "underspecified_output_or_label"]
    missing_groups = [g["group"] for g in groups_out if g["spec_status"] == "missing_operand"]

    # Strict prompt-only upper bound and the subset reachable if a training
    # family stdout template already matches expect (even if prompt is terse).
    strict_upper = counts_tasks["fully_specified"]
    family_matched = []
    for g in groups_out:
        tf = g.get("train_family")
        if tf and tf["alignment"] in ("match_stdout", "match_expect_prompt_underspecified"):
            family_matched.append(g["group"])
    family_upper = sum(5 for g in groups_out if g["group"] in family_matched)

    # T-1546 baseline semantic count from the eval JSON, if present.
    baseline_l1_semantic = None
    for key in ("l1_semantic_ok", "L1_semantic_ok", "semantic_ok"):
        if isinstance(eval_data.get(key), int):
            baseline_l1_semantic = eval_data.get(key)
            break
    if baseline_l1_semantic is None:
        summary = eval_data.get("summary") or {}
        if isinstance(summary.get("l1_semantic_ok"), int):
            baseline_l1_semantic = summary["l1_semantic_ok"]

    out = OrderedDict([
        ("card", "T-1600"),
        ("title", "LightPrism L1 题面→期望可确定性审计与训练族对齐（零训练）"),
        ("source_eval", str(EVAL_JSON.relative_to(ROOT)).replace("\\", "/")),
        ("source_summary", str(SUMMARY_JSON.relative_to(ROOT)).replace("\\", "/")),
        ("n_groups", len(groups_out)),
        ("n_tasks", sum(g["n_tasks"] for g in groups_out)),
        ("spec_status_counts_groups", dict(counts_groups)),
        ("spec_status_counts_tasks", dict(counts_tasks)),
        ("fully_specified_groups", fully_groups),
        ("underspecified_output_or_label_groups", unders_groups),
        ("missing_operand_groups", missing_groups),
        ("strict_prompt_upper_bound_tasks", strict_upper),
        ("family_matched_groups", family_matched),
        ("family_matched_upper_bound_tasks", family_upper),
        ("g2_threshold_tasks", 15),
        ("g2_candidate_groups_from_family_stdout", family_matched),
        ("g2_reachable_from_strict_prompt_groups", family_matched),
        ("baseline_t1546_l1_semantic_ok", baseline_l1_semantic),
        ("groups", groups_out),
        ("train_alignment_table", [
            OrderedDict([
                ("group", g),
                ("family", v["family"]),
                ("alignment", v["alignment"]),
                ("detail", v["detail"]),
            ]) for g, v in TRAIN_ALIGNMENT.items()
        ]),
    ])
    return out


def selftest():
    out = build_audit()
    assert out["n_groups"] == 12
    assert out["n_tasks"] == 60
    assert out["spec_status_counts_tasks"] == {
        "fully_specified": 20,
        "underspecified_output_or_label": 25,
        "missing_operand": 15,
    }
    assert out["fully_specified_groups"] == ["L1-01", "L1-05", "L1-09", "L1-10"]
    assert out["underspecified_output_or_label_groups"] == ["L1-03", "L1-04", "L1-07", "L1-08", "L1-11"]
    assert out["missing_operand_groups"] == ["L1-02", "L1-06", "L1-12"]
    assert out["strict_prompt_upper_bound_tasks"] == 20
    assert out["family_matched_groups"] == ["L1-01", "L1-10", "L1-11"]
    assert out["family_matched_upper_bound_tasks"] == 15
    assert out["g2_threshold_tasks"] == 15
    assert all(g["n_tasks"] == 5 for g in out["groups"])
    if OUT_JSON.exists():
        disk = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        assert disk == out, "on-disk audit JSON is stale; re-run scripts/audit_l1_spec.py"
    print("SELFTEST OK T-1600")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    out = build_audit()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(ROOT)} ({out['n_groups']} groups / {out['n_tasks']} tasks)")
    print("strict_prompt_upper_bound=%d family_matched_upper_bound=%d" % (
        out["strict_prompt_upper_bound_tasks"], out["family_matched_upper_bound_tasks"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())