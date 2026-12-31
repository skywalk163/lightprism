# -*- coding: utf-8 -*-
"""T-1771：配对 pre/post 修复数据协议生成器与 smoke 评测测试（不联网、零训练）。"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_repair_pairs.py"
SMOKE = REPO / "data" / "eval" / "repair_pairs_smoke.jsonl"
L1 = REPO / "data" / "eval" / "ladder" / "L1.json"
SMOKE_SHA256 = "28d9b0386bb1ed570acd1ef019f530d04c38d8ba4bd8ec95e3738951182e9277"

if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from lightprism.sequence import parse_sequence  # noqa: E402
from lightprism.tokens import ParseError, TokenSpace  # noqa: E402


def _load_module():
    spec = importlib.util.spec_from_file_location("build_repair_pairs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


rp = _load_module()


def _load_smoke():
    return rp.read_jsonl(SMOKE)


# ---------------------------------------------------------------------------
# smoke 文件：60 条、5 族分布、sha 稳定、schema/序列/证据齐全
# ---------------------------------------------------------------------------
def test_smoke_file_count_family_sha_and_size():
    assert SMOKE.is_file()
    assert SMOKE.stat().st_size <= 1024 * 1024
    assert rp.file_sha256(SMOKE) == SMOKE_SHA256
    rows = _load_smoke()
    assert len(rows) == 60
    fam = {}
    for r in rows:
        fam[r["family"]] = fam.get(r["family"], 0) + 1
    assert fam == {"L1-01": 12, "L1-05": 12, "L1-09": 12, "L1-10": 12, "RUNTIME-INDEX": 12}
    assert all(r["split"] == "smoke_frozen" for r in rows)
    assert len({r["sample_id"] for r in rows}) == 60
    # 模板族：15 个族（5×3），smoke 不与其他 split 混入
    tmpl = {r["template_family"] for r in rows}
    assert len(tmpl) == 15
    # 12 条 ERR=RUNTIME 全来自运行时索引越界族
    rt = [r for r in rows if r["pre_validation"] == "ERR=RUNTIME"]
    assert len(rt) == 12 and all(r["family"] == "RUNTIME-INDEX" for r in rt)
    # 其余 48 条语义失败为 ERR=CHECKER_FAIL
    cf = [r for r in rows if r["pre_validation"] == "ERR=CHECKER_FAIL"]
    assert len(cf) == 48 and all(r["family"] != "RUNTIME-INDEX" for r in cf)


def test_smoke_schema_sequence_and_evidence():
    rows = _load_smoke()
    ts = TokenSpace()
    for r in rows:
        for key in rp.REQUIRED_FIELDS:
            assert key in r, f"{r.get('sample_id')} 缺 {key}"
        assert r["post_validation"] == "PASS"
        assert r["pre_validation"] in ("ERR=RUNTIME", "ERR=CHECKER_FAIL")
        assert r["pre_validation"] != "PASS"
        assert r["pre_expected_stdout"] == ""
        # 决策 token 全在 TokenSpace 合法集合内
        for step in ("pre", "on_fail"):
            for point, option in r["decisions"][step].items():
                assert ts.decision(point, option).text.startswith("<D:")
        # sequence_marked：parse_sequence + validate 合法
        parsed = parse_sequence(r["sequence_marked"])
        assert parsed.validate(require_task=True) == []
        assert parsed.task == r["task"].strip()
        assert [c.text for c in parsed.codes] == [
            r["pre_code"].rstrip("\n"), r["gold_post_code"].rstrip("\n")]
        assert [v.code for v in parsed.validations] == [r["pre_validation"], "PASS"]
        assert all(d.text in r["sequence_marked"] for d in parsed.decisions)
        # 证据字段齐全、可回溯
        for tag, code, val in (("pre", r["pre_code"], r["pre_validation"]),
                               ("post", r["gold_post_code"], "PASS")):
            ev = r[f"{tag}_evidence"]
            for field in ("checker", "checker_cmd", "rc", "check_pass", "diagnostic_code",
                          "diagnostics", "stdout", "stdout_normalized", "stdout_match",
                          "error", "source_sha256"):
                assert field in ev, f"{r['sample_id']} {tag}_evidence 缺 {field}"
            assert ev["source_sha256"] == rp.source_sha256(code)
            assert rp.validation_from_evidence(ev) == val
        pre_ev, post_ev = r["pre_evidence"], r["post_evidence"]
        assert post_ev["check_pass"] is True and post_ev["stdout_match"] is True
        assert post_ev["rc"] == 0
        assert post_ev["stdout_normalized"] == rp.norm_stdout(r["post_expected_stdout"])
        assert not (pre_ev["check_pass"] and pre_ev["stdout_match"])
        assert pre_ev["source_sha256"] != post_ev["source_sha256"]
        assert r["pre_code"] != r["gold_post_code"]


def test_smoke_bug_family_coverage():
    rows = _load_smoke()
    by_fam = {}
    for r in rows:
        by_fam.setdefault(r["family"], []).append(r)
    assert any("初始最大值" in r["bug"] for r in by_fam["L1-01"])
    assert any("遍历边界" in r["bug"] for r in by_fam["L1-01"])
    assert any("累加错误" in r["bug"] for r in by_fam["L1-01"])
    assert any("90 阈值边界" in r["bug"] for r in by_fam["L1-05"])
    assert any("60 阈值边界" in r["bug"] for r in by_fam["L1-05"])
    assert any("标签错误" in r["bug"] for r in by_fam["L1-05"])
    assert any("off-by-one" in r["bug"] for r in by_fam["L1-09"])
    assert any("首项重复" in r["bug"] for r in by_fam["L1-09"])
    assert any("累加器初始化" in r["bug"] for r in by_fam["L1-10"])
    assert any("循环边界" in r["bug"] for r in by_fam["L1-10"])
    assert any("校验返回错误" in r["bug"] for r in by_fam["L1-10"])
    assert all("list index out of range" in r["pre_evidence"]["error"]
               for r in by_fam["RUNTIME-INDEX"])


def test_smoke_has_no_eval_prompt_leak():
    smoke_tasks = {r["task"] for r in _load_smoke()}
    ladder = json.loads(L1.read_text(encoding="utf-8"))
    ladder_prompts = {t["prompt"] for t in ladder}
    assert smoke_tasks & ladder_prompts == set()
    # 代码也不与 ladder reference 逐字相同
    ladder_refs = {t["reference"].strip() for t in ladder}
    smoke_codes = {r["gold_post_code"].strip() for r in _load_smoke()}
    smoke_codes |= {r["pre_code"].strip() for r in _load_smoke()}
    assert smoke_codes & ladder_refs == set()


def test_validate_pair_record_accepts_all_smoke():
    rows = _load_smoke()
    for r in rows:
        assert rp.validate_pair_record(r) == [], r["sample_id"]


# ---------------------------------------------------------------------------
# 反证：伪造 <V:PASS> / 错误映射会被拒绝
# ---------------------------------------------------------------------------
def test_forged_pass_and_wrong_mapping_rejected():
    rows = _load_smoke()
    base = next(r for r in rows if r["pre_validation"] == "ERR=CHECKER_FAIL")

    # 1) 把 pre_validation 伪造成 PASS
    forged = copy.deepcopy(base)
    forged["pre_validation"] = "PASS"
    issues = rp.validate_pair_record(forged)
    assert any("pre_validation 不得为 PASS" in s for s in issues)
    assert any("不一致" in s for s in issues)

    # 2) 错误映射：把语义失败（CHECKER_FAIL）写成 ERR=RUNTIME
    wrong_map = copy.deepcopy(base)
    wrong_map["pre_validation"] = "ERR=RUNTIME"
    issues = rp.validate_pair_record(wrong_map)
    assert any("不一致" in s or "验证 token" in s for s in issues)

    # 3) 只改序列里的 <V:…>（不同步字段）→ 被拦
    bad_seq = copy.deepcopy(base)
    bad_seq["sequence_marked"] = bad_seq["sequence_marked"].replace(
        f"<V:{base['pre_validation']}>", "<V:PASS>", 1)
    issues = rp.validate_pair_record(bad_seq)
    assert any("验证 token" in s for s in issues)

    # 4) post 验证码不是 PASS → 被拦
    bad_post = copy.deepcopy(base)
    bad_post["post_validation"] = "ERR=CHECKER_FAIL"
    issues = rp.validate_pair_record(bad_post)
    assert any("post_validation 必须为 PASS" in s for s in issues)

    # 5) 伪造决策 token（不在 TokenSpace）→ 被拦
    bad_dec = copy.deepcopy(base)
    bad_dec["sequence_marked"] = bad_dec["sequence_marked"].replace(
        "<D:EDIT=PATCH>", "<D:EDIT=NEW_FILE>", 1)
    issues = rp.validate_pair_record(bad_dec)
    assert issues
    with pytest.raises(ParseError):
        parse_sequence(bad_dec["sequence_marked"])

    # 6) 伪造 evidence：pre 声称 check_pass=true 且 stdout_match=true → 被拦
    bad_ev = copy.deepcopy(base)
    bad_ev["pre_evidence"]["check_pass"] = True
    bad_ev["pre_evidence"]["stdout_match"] = True
    issues = rp.validate_pair_record(bad_ev)
    assert any("pre_evidence" in s for s in issues)

    # 7) 改源码不同步 sha → 被拦
    bad_sha = copy.deepcopy(base)
    bad_sha["pre_code"] = bad_sha["pre_code"] + "\n打印 1\n"
    issues = rp.validate_pair_record(bad_sha)
    assert any("source_sha256" in s for s in issues)


def test_runtime_index_record_maps_to_runtime():
    rows = [r for r in _load_smoke() if r["family"] == "RUNTIME-INDEX"]
    assert len(rows) == 12
    for r in rows:
        assert r["pre_validation"] == "ERR=RUNTIME"
        assert r["pre_evidence"]["check_pass"] is False
        assert r["pre_evidence"]["error"].startswith("IndexError")
        assert r["pre_evidence"]["diagnostic_code"] == "INPROC:IndexError"
        assert r["post_validation"] == "PASS"
        assert r["post_evidence"]["check_pass"] is True and r["post_evidence"]["stdout_match"]


# ---------------------------------------------------------------------------
# 映射规则单测
# ---------------------------------------------------------------------------
def test_validation_mapping_rules():
    assert rp.validation_from_inproc({"check_pass": True, "stdout": "1\n"}, "1\n") == "PASS"
    assert rp.validation_from_inproc({"check_pass": True, "stdout": "2\n"}, "1\n") == "ERR=CHECKER_FAIL"
    assert rp.validation_from_inproc(
        {"check_pass": False, "stdout": None, "error": "IndexError: list index out of range"},
        "1\n") == "ERR=RUNTIME"
    assert rp.validation_from_inproc(
        {"check_pass": False, "stdout": None, "error": "SyntaxError: bad"}, "1\n") == "ERR=CHECKER_FAIL"
    assert rp.validation_from_inproc(
        {"check_pass": False, "stdout": None, "error": "ZeroDivisionError: division"},
        "1\n") == "ERR=RUNTIME"


def test_write_jsonl_roundtrip_keeps_sha(tmp_path):
    rows = _load_smoke()
    out = tmp_path / "smoke_roundtrip.jsonl"
    sha = rp.write_jsonl(out, rows)
    assert sha == SMOKE_SHA256
    assert rp.read_jsonl(out) == rows


# ---------------------------------------------------------------------------
# 生成器确定性 + 真 checker（无 light 源码时跳过真跑部分）
# ---------------------------------------------------------------------------
def test_generator_deterministic_with_real_checker():
    root = rp._resolve_light_root()
    if root is None:
        pytest.skip("本机找不到 light 仓根，跳过真 InProcChecker 生成测试（CI 无 light 源码）")
    c1 = rp._get_checker(root)
    if not c1.available():
        pytest.skip(f"InProcChecker 不可用: {getattr(c1, '_error', '')}")
    c2 = rp._get_checker(root)
    all1, smoke1 = rp.build_dataset(c1, light_root_label=str(root), per_family=3,
                                    smoke_per_family=1, seed=rp.DEFAULT_SEED)
    all2, smoke2 = rp.build_dataset(c2, light_root_label=str(root), per_family=3,
                                    smoke_per_family=1, seed=rp.DEFAULT_SEED)
    assert len(all1) == 15 and len(smoke1) == 5
    assert all1 == all2 and smoke1 == smoke2
    assert {r["family"] for r in all1} == {f for f, _ in rp.FAMILIES}
    # 真跑复核 smoke 的 pre/post
    for rec in smoke1:
        assert rp.validate_pair_record(rec, checker=c1) == [], rec["sample_id"]
    # 样例：pre 真失败、post 真通过（直接用 checker 再跑一遍）
    r = smoke1[0]
    pre_res = c1.check(r["pre_code"])
    post_res = c1.check(r["gold_post_code"])
    assert rp.validation_from_inproc(pre_res, r["post_expected_stdout"]) == r["pre_validation"] != "PASS"
    assert post_res.get("check_pass") is True
    assert rp.norm_stdout(post_res.get("stdout")) == rp.norm_stdout(r["post_expected_stdout"])
