#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1838 判据：PAIRCAUSAL_MASKDEC 纯逻辑、真实数据识别/计数、mixed_train 开关与静态接线、审计 JSON 一致性。"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import pairfix_mask as pm  # noqa: E402

AUDIT = REPO / "reports" / "pairfix_mask_audit_2027-01.json"
ATTR = REPO / "reports" / "pairfix_attribution_2027-01.json"
PREREG = REPO / "reports" / "下一单变量训练预注册_PAIRCAUSAL_MASKDEC_2027-01.md"
MIXED = REPO / "scripts" / "mixed_train.py"
RUNNER = REPO / "scripts" / "run_paircausal_maskdec_c500.sh"
MASK_MODULE = REPO / "scripts" / "pairfix_mask.py"
SFT = REPO / "data" / "sft" / "train_sequences.jsonl"
UNIFIED = REPO / "data" / "unified" / "translation_tasks.jsonl"

PAIR_SHA = "ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2"
MIX2_SHA = "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"


class _FakeVocab:
    def __init__(self, kinds):
        self.kinds = dict(kinds)

    def kind_of(self, token_id):
        return self.kinds.get(int(token_id), "code")


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _local_pairs_path():
    cands = []
    env = os.environ.get("PAIRFIX_PAIRS_TRAIN")
    if env:
        cands.append(Path(env))
    cands += [REPO.parent / "repair_pairs_causal" / "translation_pairs_train.jsonl",
              Path("/home/workbuddy/dswork/repair_pairs_causal/translation_pairs_train.jsonl")]
    for c in cands:
        if c.is_file():
            return c
    return None


def test_mask_module_pure_stdlib_and_public_api():
    src = MASK_MODULE.read_text(encoding="utf-8")
    assert "import torch" not in src and "lightprism" not in src
    for fn in ("maskdec_enabled", "is_pair_repair_sequence", "apply_maskdec_weights"):
        assert callable(getattr(pm, fn))


def test_maskdec_enabled_default_off_and_explicit_one():
    assert pm.maskdec_enabled({}) is False
    assert pm.maskdec_enabled({"PAIRCAUSAL_MASKDEC": "0"}) is False
    assert pm.maskdec_enabled({"PAIRCAUSAL_MASKDEC": ""}) is False
    assert pm.maskdec_enabled({"PAIRCAUSAL_MASKDEC": "true"}) is False
    assert pm.maskdec_enabled({"PAIRCAUSAL_MASKDEC": "01"}) is False
    assert pm.maskdec_enabled({"PAIRCAUSAL_MASKDEC": "1"}) is True
    assert pm.maskdec_enabled({"PAIRCAUSAL_MASKDEC": " 1 "}) is True
    # 默认环境（未设置）为关闭
    old = os.environ.pop("PAIRCAUSAL_MASKDEC", None)
    try:
        assert pm.maskdec_enabled() is False
        os.environ["PAIRCAUSAL_MASKDEC"] = "1"
        assert pm.maskdec_enabled() is True
        os.environ["PAIRCAUSAL_MASKDEC"] = "0"
        assert pm.maskdec_enabled() is False
    finally:
        os.environ.pop("PAIRCAUSAL_MASKDEC", None)
        if old is not None:
            os.environ["PAIRCAUSAL_MASKDEC"] = old


def test_is_pair_repair_sequence_rules():
    pair = "<TASK>t</TASK>\n<D:EDIT=PATCH>\n<CODE>\n甲\n</CODE>\n<V:ERR=CHECKER_FAIL>\n<D:NEXT=EDIT>\n<CODE>\n乙\n</CODE>\n<V:PASS>\n"
    assert pm.is_pair_repair_sequence(pair) is True
    # 负例：单 CODE 块即使含 <D:> 也不算
    assert pm.is_pair_repair_sequence(pair.replace("</CODE>", "", 1)) is False
    # 负例：两个 </CODE> 但无 <D:
    assert pm.is_pair_repair_sequence("<TASK>t</TASK>\n<CODE>a</CODE>\n<CODE>b</CODE>\n<V:PASS>\n") is False
    # 负例：两个 <CODE> 开标签但只有一个 </CODE>
    assert pm.is_pair_repair_sequence("<D:EDIT=PATCH><CODE>a</CODE><CODE>b") is False
    # 负例：MIX2 单块翻译形态（<CODE> 与 <LIGHT>）
    assert pm.is_pair_repair_sequence("<TASK>x</TASK>\n<CODE>\nprint(1)\n</CODE>\n<V:PASS>\n") is False
    assert pm.is_pair_repair_sequence("<FORMAT>light</FORMAT>\n<TASK>x</TASK>\n<LIGHT>\nx\n</LIGHT>\n<V:PASS>\n") is False
    # 类型健壮性
    for bad in ("", None, b"<D:</CODE></CODE>", 123):
        assert pm.is_pair_repair_sequence(bad) is False


def test_apply_maskdec_weights_unit():
    vocab = _FakeVocab({1: "decision", 2: "validation", 3: "code", 4: "structure", 5: "text"})
    ids = [3, 1, 5, 2, 4, 1]
    weights = [0.35, 1.0, 0.8, 0.3, 0.35, 1.0]
    orig_w = list(weights)
    new_w, counts = pm.apply_maskdec_weights(vocab, ids, weights)
    assert new_w == [0.35, 0.0, 0.8, 0.0, 0.35, 0.0]
    assert new_w is not weights
    assert weights == orig_w  # 入参不被修改
    assert counts == {"decision": 2, "validation": 1, "total": 3}
    assert len(new_w) == len(ids) and len(ids) == len(orig_w)
    # 无 decision/validation 时权重原样、计数 0
    new_w2, counts2 = pm.apply_maskdec_weights(vocab, [3, 4, 5], [0.35, 0.3, 1.0])
    assert new_w2 == [0.35, 0.3, 1.0] and counts2 == {"decision": 0, "validation": 0, "total": 0}
    # 空输入
    assert pm.apply_maskdec_weights(vocab, [], []) == ([], {"decision": 0, "validation": 0, "total": 0})
    # 元组入参可用，返回 list
    new_w3, counts3 = pm.apply_maskdec_weights(vocab, (1, 3), (1.0, 0.5))
    assert isinstance(new_w3, list) and new_w3 == [0.0, 0.5] and counts3["total"] == 1
    # 长度不一致报错
    with pytest.raises(ValueError):
        pm.apply_maskdec_weights(vocab, [1, 2], [1.0])


def test_real_negative_rows_all_false():
    sft_rows = [json.loads(x) for x in SFT.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(sft_rows) == 363
    assert sum(pm.is_pair_repair_sequence(r.get("sequence", "")) for r in sft_rows) == 0
    uni_rows = [json.loads(x) for x in UNIFIED.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(uni_rows) == 1394
    assert sum(pm.is_pair_repair_sequence(r.get("sequence_marked", "")) for r in uni_rows) == 0


def test_real_pair_rows_identified_and_masked_exact_27000():
    p = _local_pairs_path()
    if p is None:
        pytest.skip("本地无 4,500 配对训练文件；audit JSON 记录来源 sha 并已由 tests/test_pairfix_attribution.py 校验")
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PAIR_SHA
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    assert len(rows) == 4500
    seqs = [r["sequence_marked"] for r in rows]
    assert sum(pm.is_pair_repair_sequence(s) for s in seqs) == 4500

    # 用真实标签串构造合成 id 流，按真实标记流调用 apply_maskdec_weights
    tags = sorted({t for s in seqs for t in re.findall(r"<[DV]:[^>]+>", s)})
    kinds = {}
    for i, tag in enumerate(tags, start=1):
        kinds[i] = "decision" if tag.startswith("<D:") else "validation"
    tag_to_id = {tag: i for i, tag in enumerate(tags, start=1)}
    vocab = _FakeVocab(kinds)
    ids = []
    dec = Counter()
    val = Counter()
    for s in seqs:
        toks = re.findall(r"<[DV]:[^>]+>", s)
        ids.extend(tag_to_id[t] for t in toks)
        dec.update(t for t in toks if t.startswith("<D:"))
        val.update(t for t in toks if t.startswith("<V:"))
    weights = [1.0] * len(ids)
    new_w, counts = pm.apply_maskdec_weights(vocab, ids, weights)
    assert counts == {"decision": 18000, "validation": 9000, "total": 27000}
    assert len(new_w) == 27000 and all(w == 0.0 for w in new_w)
    assert weights == [1.0] * 27000  # 原权重不动
    assert dict(dec) == {"<D:EDIT=PATCH>": 9000, "<D:RETRY=YES>": 4500, "<D:NEXT=EDIT>": 4500}
    assert dict(val) == {"<V:ERR=CHECKER_FAIL>": 3600, "<V:ERR=RUNTIME>": 900, "<V:PASS>": 4500}
    a = _j(AUDIT)
    assert a["pair_rows_recompute"]["identified_true"] == 4500
    assert a["pair_rows_recompute"]["masked_total"] == 27000
    assert a["pair_rows_recompute"]["decision_breakdown"] == dict(dec)
    assert a["pair_rows_recompute"]["validation_breakdown"] == dict(val)


def _literal_assignment(name: str):
    tree = ast.parse(MIXED.read_text(encoding="utf-8"))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == name):
            return ast.literal_eval(node.value)
    raise AssertionError("missing assignment: %s" % name)


def test_mixed_train_maskdec_switch_static_and_legacy_preserved():
    src = MIXED.read_text(encoding="utf-8")
    for kw in ("import pairfix_mask as _pairfix_mask",
               "MASKDEC_ENABLED = _pairfix_mask.maskdec_enabled()",
               "MASKDEC_EXPECTED = {",
               '"pair_rows_seen": 4500',
               '"masked_decision_tokens": 18000',
               '"masked_validation_tokens": 9000',
               '"masked_total": 27000',
               '"pairfix_maskdec": {',
               '"PAIRCAUSAL_MASKDEC"',
               'os.environ.get("PAIRCAUSAL_MASKDEC", "0")',
               "MASKDEC_SHIM_TEMPLATE",
               "if MASKDEC_ENABLED:",
               '_maskdec_block = ""',
               'SHIM.write_text(SHIM_TEMPLATE.replace("__MASKDEC_SHIM__", _maskdec_block), encoding="utf-8")',
               "# ---- T-1838 PAIRCAUSAL_MASKDEC runtime shim",
               "_orig_encode_with_weights = td.encode_with_weights",
               "def encode_with_weights(vocab, text, control_weight=0.35,",
               "td.encode_with_weights = encode_with_weights",
               "if not _pairfix_mask.is_pair_repair_sequence(text):",
               "new_weights, counts = _pairfix_mask.apply_maskdec_weights(vocab, ids, weights)",
               "_maskdec_atexit.register(_maskdec_dump_stats)",
               "[PAIRCAUSAL_MASKDEC] ",
               'if not maskdec_status["expected_ok"] and rc == 0:',
               "rc = 5",
               'maskdec_status["applied"] = bool(MASKDEC_ENABLED)',
               # T-1819 兼容 shim / 运行期适配保持不变
               "non_pair[:-32] + pairs + non_pair[-32:]",
               "_ac_compat", "block_selector", "--additional-steps",
               "TRAIN_STEPS", "sequence_marked", "_paircausal_entry.py"):
        assert kw in src, kw
    # 默认关闭：env 值不是 "1" 时 maskdec_enabled 为 False（逻辑测试见上）；模板占位只在开启时替换
    assert 'if MASKDEC_ENABLED:\n    _maskdec_block =' in src
    assert "else:\n    _maskdec_block = \"\"" in src


def test_shim_template_default_off_has_no_mask_and_on_template_wraps():
    tpl = _literal_assignment("SHIM_TEMPLATE")
    assert tpl.count("__MASKDEC_SHIM__") == 1
    off = tpl.replace("__MASKDEC_SHIM__", "")
    assert "_pairfix_mask" not in off and "apply_maskdec_weights" not in off
    assert "encode_with_weights" not in off and "PAIRCAUSAL_MASKDEC" not in off
    # 默认 shim 仍保留 T-1819 的配对渲染与激活重算兼容
    assert "sequence_marked" in off and "_ac_compat" in off and "non_pair[:-32] + pairs + non_pair[-32:]" in off
    block = _literal_assignment("MASKDEC_SHIM_TEMPLATE")
    for kw in ("__SCRIPTS_DIR__", "__STATS_PATH__", "import pairfix_mask as _pairfix_mask",
               "_orig_encode_with_weights = td.encode_with_weights",
               "def encode_with_weights(vocab, text, control_weight=0.35,",
               "if not _pairfix_mask.is_pair_repair_sequence(text):",
               "new_weights, counts = _pairfix_mask.apply_maskdec_weights(vocab, ids, weights)",
               "td.encode_with_weights = encode_with_weights",
               "_maskdec_atexit.register(_maskdec_dump_stats)",
               '"pair_rows_seen": 0', '"masked_decision_tokens": 0',
               '"masked_validation_tokens": 0', '"masked_total": 0'):
        assert kw in block, kw


def test_maskdec_shim_block_wraps_and_records_stats(tmp_path):
    block = _literal_assignment("MASKDEC_SHIM_TEMPLATE")
    stats_path = tmp_path / "pairfix_maskdec_stats.json"
    block = block.replace("__SCRIPTS_DIR__", repr(str(SCRIPTS)))
    block = block.replace("__STATS_PATH__", repr(str(stats_path)))
    vocab = _FakeVocab({1: "decision", 2: "validation", 3: "code", 4: "structure"})

    def base_encode(vocab, text, control_weight=0.35, literal_loss_weight=1.0, copy_loss_weight=1.0):
        if text.startswith("PAIR"):
            return [3, 1, 3, 2, 4], [control_weight, 1.0, 0.7, 1.0, 0.3]
        return [3, 4], [control_weight, 1.0]

    td = SimpleNamespace(encode_with_weights=base_encode)
    ns = {"td": td, "sys": sys, "json": json, "Path": Path}
    exec(compile(block, "<maskdec-shim-block>", "exec"), ns)
    pair_text = "PAIR <D:EDIT=PATCH></CODE></CODE>"
    mix2_text = "MIX2 <TASK>x</TASK><CODE>y</CODE><V:PASS>"
    ids1, w1 = td.encode_with_weights(vocab, pair_text)
    assert ids1 == [3, 1, 3, 2, 4]
    assert w1 == [0.35, 0.0, 0.7, 0.0, 0.3]  # decision/validation 置 0，code/structure 保留
    ids2, w2 = td.encode_with_weights(vocab, mix2_text)
    assert ids2 == [3, 4] and w2 == [0.35, 1.0]  # MIX2 行完全不动
    st = ns["_MASKDEC_STATS"]
    assert st["enabled"] is True
    assert st["texts_seen"] == 2
    assert st["pair_rows_seen"] == 1 and st["masked_rows"] == 1
    assert st["masked_decision_tokens"] == 1
    assert st["masked_validation_tokens"] == 1
    assert st["masked_total"] == 2
    ns["_maskdec_dump_stats"]()
    saved = json.loads(stats_path.read_text(encoding="utf-8"))
    assert saved == st
    assert saved["pair_rows_seen"] == 1 and saved["masked_total"] == 2
    ns["_maskdec_atexit"].unregister(ns["_maskdec_dump_stats"])


def test_runner_maskdec_outputs_guards_and_suffix_2027_01c():
    sh = RUNNER.read_text(encoding="utf-8")
    for kw in ("PAIRCAUSAL_MASKDEC=1", "export PAIRCAUSAL_MASKDEC=1",
               "--name PAIRCAUSAL_MASKDEC --task T-1838",
               "--steps 306", "--additional-steps", "--base-step",
               "--eval-every 25", "--lr 3e-4",
               "max_new_tokens=480", "constrain_structure=True", "max_same_token_run=0",
               "PAIRCAUSAL_MASKDEC_BLOCKED", "scripts/pairfix_mask.py",
               "PAIRCAUSAL_MASKDEC_OUTDIR", "exp_work/out/PAIRCAUSAL_MASKDEC",
               "t1358_paircausal_maskdec_g2_eval_2027-01c.json",
               "diag_paircausal_maskdec_2027-01c.json",
               "heldout_500_2027-01c.json",
               "MIX2_ROWS=79311", "PAIR_ROWS=4500",
               "MERGED_ROWS=$((MIX2_ROWS + PAIR_ROWS))",
               "PAIR_SHA", "MIX2_SHA", "INIT_STEP=4900",
               "t1358_paircausal_maskdec_g2_eval_2027-01c.json"):
        assert kw in sh, kw
    # 不覆盖旧 2027-01 / 2027-01b 产物
    for old in ("2027-01b.json", "t1358_paircausal_g2_eval_2027-01b",
                "diag_paircausal.json", "heldout_500.json",
                "out/PAIRCAUSAL}", "--name PAIRCAUSAL --"):
        assert old not in sh, old
    assert "2027-01c" in sh
    # 不含权重/大文件二进制
    assert ".pt" in sh and "MIX2_best.pt" in sh  # 仅引用外部 init，不放权重
    assert "base64" not in sh


def test_audit_json_contract_and_matches_t1837_attribution():
    a = _j(AUDIT)
    at = _j(ATTR)
    assert a["task"] == "T-1838" and a["series"] == "lightprism-pairfix"
    assert a["status"] == "maskdec_implemented_zero_training"
    assert a["training_executed"] is False
    assert a["variable"] == "PAIRCAUSAL_MASKDEC"
    assert "verdict" not in a
    fs = a["frozen_sources"]
    assert fs["merged"] == {"rows": 83811, "sha256": at["provenance_exclusion"]["merged"]["sha256"]}
    assert fs["mix2"] == {"rows": 79311, "sha256": at["provenance_exclusion"]["mix2_head"]["sha256"]}
    assert fs["pair_train"]["rows"] == 4500 and fs["pair_train"]["sha256"] == at["provenance_exclusion"]["pair_tail"]["sha256"] == PAIR_SHA
    assert fs["pair_eval"]["rows"] == 500 and fs["decisions"]["rows"] == 241
    assert fs["init_checkpoint"]["step"] == 4900 and fs["init_checkpoint"]["slim"] is True

    pr = a["pair_rows_recompute"]
    pair = at["token_bias"]["pair_rows"]
    assert pr["sha256"] == pair["sha256"] == PAIR_SHA and pr["sha256_verified"] is True
    assert pr["rows"] == 4500 and pr["identified_true"] == 4500 and pr["identified_false"] == 0
    assert pr["decision_tokens"] == pair["decision_tokens"] == 18000
    assert pr["validation_tokens"] == pair["validation_tokens"] == 9000
    assert pr["masked_total"] == 27000 == pair["marked_total"]
    assert pr["decision_breakdown"] == pair["decision_breakdown"]
    assert pr["validation_breakdown"] == pair["validation_breakdown"]

    mx = a["mix2_rows"]
    mix2 = at["token_bias"]["mix2_rows"]
    assert mx["rows"] == mix2["rows"] == 79311 and mx["sha256"] == mix2["sha256"] == MIX2_SHA
    assert mx["local_file_available"] is False
    assert mx["identified_true_expected"] == 0 and mx["identified_false_expected"] == 79311
    assert mx["decision_tokens"] == mix2["decision_tokens"] == 0
    assert mx["validation_tokens"] == mix2["validation_tokens"] == 79311
    assert mx["validation_breakdown"] == mix2["validation_breakdown"] == {"<V:PASS>": 79311}
    assert "derived" in mx["verification_mode"]

    nc = a["negative_checks"]
    assert nc["sft_train_sequences"]["rows"] == 363
    assert nc["sft_train_sequences"]["identified_true"] == 0
    assert nc["sft_train_sequences"]["identified_false"] == 363
    assert nc["unified_translation"]["rows"] == 1394 and nc["unified_translation"]["identified_true"] == 0
    assert nc["synthetic_mix2_single_code"]["identified"] is False
    assert nc["synthetic_light_block"]["identified"] is False

    assert a["rule"]["name"] == "is_pair_repair_sequence"
    assert a["rule"]["expression"] == "text.count('</CODE>') >= 2 and '<D:' in text"

    ms = a["mask_semantics"]
    assert ms["masked_kinds"] == ["decision", "validation"]
    assert ms["weights_zeroed_value"] == 0.0
    assert ms["input_token_ids_modified"] is False
    assert ms["only_loss_weight_changed"] is True and ms["applies_only_to_pair_rows"] is True
    assert ms["mix2_rows_masked"] == 0 and ms["sft_rows_masked"] == 0
    assert "off" in ms["default_state"] and ms["env_flag"] == "PAIRCAUSAL_MASKDEC=1"

    exp = a["expected_runtime_stats"]
    for k, v in (("pair_rows_seen", 4500), ("masked_decision_tokens", 18000),
                 ("masked_validation_tokens", 9000), ("masked_total", 27000)):
        assert exp[k] == v, k
    assert exp["stats_meta_key"] == "pairfix_maskdec"
    assert exp["log_marker"] == "[PAIRCAUSAL_MASKDEC]"

    imp = a["implementation"]
    for rel in (imp["mask_module"], imp["train_driver"], imp["runner"], imp["tests"],
                a["prereg"]["report"], a["prereg"]["attribution_json"], a["prereg"]["attribution_md"]):
        assert (REPO / rel).is_file(), rel
    assert imp["runner_experiment"] == "PAIRCAUSAL_MASKDEC" and imp["output_suffix"] == "2027-01c"
    assert imp["does_not_overwrite"] == ["2027-01", "2027-01b"]
    con = a["consistency"]
    assert con["matches_t1837_attribution_json"] is True and con["matches_t1819_train_log"] is True
    assert con["pair_decision_tokens"] == 18000 and con["pair_validation_tokens"] == 9000
    assert con["masked_total"] == 27000 and con["mix2_validation_pass_tokens"] == 79311
    assert any("零训练" in n for n in a["honesty_notes"])
    assert any("local_file_available=false" in n for n in a["honesty_notes"])
