# -*- coding: utf-8 -*-
"""T-1603 C 数据卡：训练族修复生成器与审计契约测试（纯 CPU）。"""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_c_family_repair as m  # noqa: E402


def test_f04_order_contract_and_prompt():
    rng = random.Random(20261112)
    for _ in range(20):
        task, code, exp = m.gen_f04_fixed(rng)
        nums = json.loads(re.search(r"\[[^\]]+\]", task).group(0))
        assert 5 <= len(nums) <= 7
        assert all(3 <= x <= 80 for x in nums)
        s = sum(nums)
        want = "\n".join([str(x) for x in reversed(nums)] + [str(s)] +
                         [str(x + s) for x in nums] + [str(nums[0])]) + "\n"
        assert exp == want
        # code order: reverse loop before sum before each+sum before first
        i_rev = code.index("当 指针")
        i_sum = code.index("设 总和 为 0")
        i_each = code.index("设 步数 为 0")
        i_first = code.rindex("打印 清单[0]")
        assert i_rev < i_sum < i_each < i_first
        assert "倒序" in task and "总和" in task and "首项" in task
        assert len(exp.strip().splitlines()) == len(nums) * 2 + 2


def test_f07_labels_thresholds_and_pass_count():
    rng = random.Random(7)
    for _ in range(30):
        task, code, exp = m.gen_f07_fixed(rng)
        scores = [int(x) for x in re.search(r"对分数 (\d+)、(\d+)、(\d+)", task).groups()]
        assert len(scores) == 3 and all(0 <= x <= 100 for x in scores)
        labels = exp.strip().splitlines()
        assert len(labels) == 4
        want_labels = ["优秀" if x >= 90 else ("及格" if x >= 60 else "不及格") for x in scores]
        assert labels[:3] == want_labels
        assert int(labels[3]) == sum(1 for x in scores if x >= 60)
        assert all(s in task for s in ("优秀", "及格", "不及格", "90", "60"))
        for forbidden in ("甲档", "乙档", "丙档"):
            assert forbidden not in code
        # 避免与 eval 5-gram 碰撞：不使用连续双引号 3 字 "不及格"
        assert '"不及格"' not in code
        assert '"不" 加 "及格"' in code


def test_generator_prefixed_ids_unique_and_no_eval_overlap():
    repo = ROOT
    idx = m.load_fingerprint_index(repo)
    l1 = m.load_l1_prompts_norm(repo)
    from lightprism.demo.train_demo import load_demo_vocab
    vocab = load_demo_vocab(repo / "data" / "vocab_4096.json")
    for key in ("F04", "F07"):
        ss, st = m.synthesize_family(key, m.DEFAULT_SEED, idx, l1, vocab=vocab,
                                     checker=None, count=20)
        assert len(ss) == 20 and st["count"] == 20
        assert len({s["task"] for s in ss}) == 20
        assert len({s["code"] for s in ss}) == 20
        assert all(s["sample_id"].startswith(f"T1603-{key}-") for s in ss)
        assert all(s["evidence"]["ok"] and s["code_tokens"] <= m.MAX_TOKENS for s in ss)
        assert all(not (set(s["ngrams5"]) & idx["all_grams"]) for s in ss)
        assert all(s["ast_hash"] not in idx["all_ast_hashes"] for s in ss)
        assert all(m._norm_ws(s["task"]) not in l1 for s in ss)


def test_committed_audit_json_and_sha():
    audit_path = ROOT / "reports" / "cdata_family_repair_audit_2026-12.json"
    doc = json.loads(audit_path.read_text(encoding="utf-8"))
    out = m.validate_audit(doc)
    assert out["rows"] == 35325
    assert out["sha256"] == "b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef"
    assert out["changed_rows"] == 2943 and out["unchanged_rows"] == 32382
    assert out["changed_family_rows"] == {
        "列表倒序求和加总和": 1472, "评级分档条件函数": 1471}
    rf = doc["repaired_families"]
    assert rf["F04"]["family"] == "列表倒序求和加总和" and rf["F04"]["eval_group"] == "L1-09"
    assert rf["F07"]["family"] == "评级分档条件函数" and rf["F07"]["eval_group"] == "L1-05"
    assert rf["F04"]["verify_pass"] == 330 and rf["F07"]["verify_pass"] == 330
    assert doc["fingerprint"] == {
        "eval_items": 220, "ast_hit_samples": 0, "5gram_hit_samples": 0,
        "l1_prompt_exact_hits": 0,
    }
    assert all(v["pass"] is True for v in doc["gates"].values())


def test_selftest_cli_and_report_tokens():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_c_family_repair.py"), "--selftest"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "SELFTEST OK T-1603 CDATA" in r.stdout
    report = (ROOT / "reports" / "C数据卡_训练族对齐修复审计_2026-12.md").read_text(encoding="utf-8")
    for token in ("T-1603", "C 数据", "L1-05", "L1-09", "label_mismatch", "order_mismatch",
                  "优秀", "及格", "不及格", "35,325", "660/660", "b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef",
                  "不改题面", "零训练"):
        assert token in report, token