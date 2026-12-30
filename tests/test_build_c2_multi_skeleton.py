# -*- coding: utf-8 -*-
"""T-1702 C2 多骨架/操作数对齐数据构建契约测试（纯 CPU）。"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_c2_multi_skeleton as m  # noqa: E402


def test_four_generators_have_four_distinct_skeletons_and_align_operands():
    for key in ("F01", "F07", "F04", "F11"):
        gen = m.GENERATORS[key]
        codes, skels = set(), set()
        for v in range(4):
            task, code, exp, meta = gen(random.Random(1000 + v), v)
            assert m.operand_alignment_ok(key, task, code, meta), (key, v)
            assert meta["skeleton"] in {f"{key}-A", f"{key}-B", f"{key}-C", f"{key}-D"}
            skels.add(meta["skeleton"])
            codes.add(code)
            assert exp.strip()
        assert len(codes) == 4 and len(skels) == 4
        # every skeleton gets a name profile; pools vary across seeds
        names = {tuple(gen(random.Random(2000 + i), 0)[3]["names"]) for i in range(10)}
        assert len(names) >= 4


def test_f01_sum_max_and_diff_contract():
    for i in range(12):
        task, code, exp, meta = m.gen_f01(random.Random(100 + i), i % 4)
        nums = meta["operands"]["list"]
        assert 4 <= len(nums) <= 7 and all(2 <= x <= 80 for x in nums)
        assert exp == f"{sum(nums)}\n{max(nums)}\n{sum(nums) - max(nums)}\n"
        assert json.loads(m.re.search(r"\[[^\]]+\]", task).group(0)) == nums


def test_f07_label_threshold_and_pass_count_contract():
    for i in range(30):
        task, code, exp, meta = m.gen_f07(random.Random(200 + i), i % 4)
        scores = meta["operands"]["scores"]
        assert len(scores) == 3 and all(0 <= x <= 100 for x in scores)
        labels = ["优秀" if x >= 90 else ("及格" if x >= 60 else "不及格") for x in scores]
        assert exp == "\n".join(labels + [str(sum(1 for x in scores if x >= 60))]) + "\n"
        assert "优秀" in task and "及格" in task and "不及格" in task
        assert "90" in task and "60" in task
        assert '"不及格"' not in code
        for x in (90, 60, *scores):
            assert str(x) in code
            assert str(x) in task


def test_f04_order_contract_and_f11_check_contract():
    for i in range(20):
        task, code, exp, meta = m.gen_f04(random.Random(300 + i), i % 4)
        nums = meta["operands"]["list"]
        s = sum(nums)
        want = "\n".join([str(x) for x in reversed(nums)] + [str(s)] +
                         [str(x + s) for x in nums] + [str(nums[0])]) + "\n"
        assert exp == want
        assert json.loads(m.re.search(r"\[[^\]]+\]", task).group(0)) == nums
    for i in range(20):
        task, code, exp, meta = m.gen_f11(random.Random(400 + i), i % 4)
        N = meta["operands"]["range"][1]
        assert 2 <= N <= 80
        assert exp == f"{N * (N + 1) // 2}\n{N}\n0\n{N * (N + 1)}\n{N * 2}\n"
        assert str(N) in task and str(N) in code
        assert "次数乘次数加次数" in task


def test_synthesize_mini_unique_no_eval_overlap():
    repo = ROOT
    idx = m.load_fingerprint_index(repo)
    l1 = m.load_l1_prompts_norm(repo)
    from lightprism.demo.train_demo import load_demo_vocab
    vocab = load_demo_vocab(repo / "data" / "vocab_4096.json")
    for key in ("F01", "F07", "F04"):
        ss, st = m.synthesize_family(key, m.DEFAULT_SEED, idx, l1, vocab=vocab,
                                     checker=None, count=20)
        assert len(ss) == 20 and st["operand_alignment_ok"] == 20
        assert len({s["task"] for s in ss}) == 20 and len({s["code"] for s in ss}) == 20
        assert all(s["sample_id"].startswith(f"T1702-{key}-") for s in ss)
        assert all(s["code_tokens"] <= m.MAX_TOKENS for s in ss)
        assert all(not (set(s["ngrams5"]) & idx["all_grams"]) for s in ss)
        assert all(s["ast_hash"] not in idx["all_ast_hashes"] for s in ss)


def test_audit_json_contract_and_sha():
    doc = json.loads((ROOT / "reports" / "c2_multi_skeleton_audit_2026-12.json").read_text(encoding="utf-8"))
    out = m.validate_audit(doc)
    assert out["rows"] == 35325
    assert out["sha256"] == "a0162cb416fde85dc4322f2de4cad542ba48dd7034988ab0aabc2da885b1c0ab"
    assert out["changed_rows"] == 5887 and out["unchanged_rows"] == 29438
    assert out["changed_family_rows"] == {
        "列表求和与最大差": 1472,
        "评级分档条件函数": 1471,
        "列表倒序求和加总和": 1472,
        "区间累加与校验函数": 1472,
    }
    rf = doc["repaired_families"]
    assert set(rf) == {"F01", "F07", "F04", "F11"}
    for k, group in (("F01", "L1-01"), ("F07", "L1-05"), ("F04", "L1-09"), ("F11", "L1-10")):
        x = rf[k]
        assert x["eval_group"] == group
        assert x["unique_samples"] == 330 and x["verify_pass"] == 330
        assert x["skeleton_variants"] == 4 and x["min_skeleton_count"] >= 60
        assert x["name_profiles"] >= 6 and x["operand_alignment_rate"] == 1.0
    assert doc["fingerprint"] == {
        "eval_items": 220, "ast_hit_samples": 0, "5gram_hit_samples": 0,
        "l1_prompt_exact_hits": 0,
    }
    assert all(v["pass"] is True for v in doc["gates"].values())


def test_selftest_cli_and_report_tokens():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_c2_multi_skeleton.py"), "--selftest"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "SELFTEST OK T-1702 C2DATA" in r.stdout
    report = (ROOT / "reports" / "C2数据卡_多骨架操作数对齐审计_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1702", "C2", "L1-01", "L1-05", "L1-09", "L1-10",
                  "a0162cb416fde85dc4322f2de4cad542ba48dd7034988ab0aabc2da885b1c0ab",
                  "5,887", "29,438", "1320/1320", "4 套", "零训练", "不改题面"):
        assert token in report, token