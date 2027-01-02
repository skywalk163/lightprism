#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1887 判据：PAIRCAUSAL_DECW 权重口径（0.25 / 27000）、旧 MASKDEC 回归、
mixed_train 接线、runner 静态字段、slim 导出/分片逻辑。"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import pairfix_mask as pm  # noqa: E402
import export_slim_ckpt as esc  # noqa: E402

MIXED = REPO / "scripts" / "mixed_train.py"
RUNNER = REPO / "scripts" / "run_paircausal_decw_c500.sh"
MASK_MODULE = REPO / "scripts" / "pairfix_mask.py"


class _FakeVocab:
    def __init__(self, kinds):
        self.kinds = dict(kinds)

    def kind_of(self, token_id):
        return self.kinds.get(int(token_id), "code")


def test_decw_enabled_default_off_and_only_025_enables():
    assert pm.decw_enabled({}) is False
    assert pm.decw_enabled({"PAIRCAUSAL_DECW": ""}) is False
    assert pm.decw_enabled({"PAIRCAUSAL_DECW": "0"}) is False
    assert pm.decw_enabled({"PAIRCAUSAL_DECW": "1"}) is False
    assert pm.decw_enabled({"PAIRCAUSAL_DECW": "0.5"}) is False
    assert pm.decw_enabled({"PAIRCAUSAL_DECW": "0.25"}) is True
    assert pm.decw_enabled({"PAIRCAUSAL_DECW": " 0.25 "}) is True
    assert pm.decw_weight({"PAIRCAUSAL_DECW": "0.25"}) == 0.25
    assert pm.decw_weight({}) is None
    old = os.environ.pop("PAIRCAUSAL_DECW", None)
    try:
        assert pm.decw_enabled() is False
        os.environ["PAIRCAUSAL_DECW"] = "0.25"
        assert pm.decw_enabled() is True
    finally:
        os.environ.pop("PAIRCAUSAL_DECW", None)
        if old is not None:
            os.environ["PAIRCAUSAL_DECW"] = old


def test_apply_decw_weights_sets_decision_and_validation_to_025():
    vocab = _FakeVocab({1: "decision", 2: "validation", 3: "code", 4: "structure", 5: "text"})
    ids = [3, 1, 5, 2, 4, 1]
    weights = [0.35, 1.0, 0.8, 1.0, 0.35, 1.0]
    orig = list(weights)
    new_w, counts = pm.apply_decw_weights(vocab, ids, weights)
    assert weights == orig  # 入参列表原对象不被修改
    assert new_w is not weights
    assert new_w == pytest.approx([0.35, 0.25, 0.8, 0.25, 0.35, 0.25])
    assert counts == {
        "masked_decision_tokens": 2,
        "masked_validation_tokens": 1,
        "weighted_total": 3,
        "weight": 0.25,
    }
    # 无 decision/validation 时保持原权重、计数 0
    new_w2, counts2 = pm.apply_decw_weights(vocab, [3, 4, 5], [0.35, 0.35, 0.8])
    assert new_w2 == pytest.approx([0.35, 0.35, 0.8])
    assert counts2["weighted_total"] == 0
    with pytest.raises(ValueError):
        pm.apply_decw_weights(vocab, [1, 2], [1.0])


def test_decw_4500_rows_totals_18000_9000_27000():
    vocab = _FakeVocab({1: "decision", 2: "validation", 3: "code"})
    ids = [3, 1, 1, 1, 1, 2, 2, 3]
    weights = [1.0] * len(ids)
    stats = {"pair_rows_seen": 0, "masked_decision_tokens": 0,
             "masked_validation_tokens": 0, "weighted_total": 0, "weight": 0.25}
    for _ in range(4500):
        new_w, c = pm.apply_decw_weights(vocab, ids, weights)
        assert new_w[0] == 1.0 and new_w[-1] == 1.0
        assert new_w[1:5] == [0.25] * 4 and new_w[5:7] == [0.25] * 2
        stats["pair_rows_seen"] += 1
        stats["masked_decision_tokens"] += c["masked_decision_tokens"]
        stats["masked_validation_tokens"] += c["masked_validation_tokens"]
        stats["weighted_total"] += c["weighted_total"]
    assert stats == {"pair_rows_seen": 4500, "masked_decision_tokens": 18000,
                     "masked_validation_tokens": 9000, "weighted_total": 27000,
                     "weight": 0.25}


def test_old_maskdec_regression_unchanged():
    vocab = _FakeVocab({1: "decision", 2: "validation", 3: "code", 4: "structure", 5: "text"})
    ids = [3, 1, 5, 2, 4, 1]
    weights = [0.35, 1.0, 0.8, 0.3, 0.35, 1.0]
    orig = list(weights)
    new_w, counts = pm.apply_maskdec_weights(vocab, ids, weights)
    assert new_w == pytest.approx([0.35, 0.0, 0.8, 0.0, 0.35, 0.0])
    assert weights == orig
    assert counts == {"decision": 2, "validation": 1, "total": 3}
    assert pm.maskdec_enabled({"PAIRCAUSAL_MASKDEC": "1"}) is True
    assert pm.maskdec_enabled({}) is False
    assert pm.is_pair_repair_sequence(
        "<D:EDIT=PATCH><CODE>a</CODE><V:ERR=CHECKER_FAIL><CODE>b</CODE><V:PASS>") is True
    assert pm.is_pair_repair_sequence("<CODE>a</CODE><CODE>b</CODE>") is False


def test_mask_module_pure_stdlib_and_public_api():
    src = MASK_MODULE.read_text(encoding="utf-8")
    assert "import torch" not in src and "lightprism" not in src
    for fn in ("maskdec_enabled", "is_pair_repair_sequence", "apply_maskdec_weights",
               "decw_enabled", "decw_weight", "apply_decw_weights"):
        assert callable(getattr(pm, fn))


def test_mixed_train_pairfix_decw_meta_and_old_path_preserved():
    src = MIXED.read_text(encoding="utf-8")
    assert "PAIRCAUSAL_DECW" in src and "pairfix_decw" in src
    assert "apply_decw_weights" in src
    assert "pairfix_decw_stats.json" in src
    for key in ('"pair_rows_seen": 4500', '"masked_decision_tokens": 18000',
                '"masked_validation_tokens": 9000', '"weighted_total": 27000',
                '"weight": 0.25', 'stats.get("enabled") is True',
                '"expected_ok"', "if not decw_status[\"expected_ok\"] and rc == 0"):
        assert key in src
    assert "PAIRCAUSAL_DECW != 0.25 (default): no token weights modified" in src
    # 旧 MASKDEC 路径仍在且默认关闭逻辑未变
    assert "apply_maskdec_weights" in src and "PAIRCAUSAL_MASKDEC" in src
    assert "PAIRCAUSAL_MASKDEC != 1 (default): no token weights modified" in src
    assert src.count("[PAIRCAUSAL_DECW]") >= 1


def test_runner_static_contract():
    src = RUNNER.read_text(encoding="utf-8")
    assert "export PAIRCAUSAL_DECW=0.25" in src
    assert "unset PAIRCAUSAL_MASKDEC" in src
    assert "--name PAIRCAUSAL_DECW025 --task T-1888" in src
    assert "--steps 306 --additional-steps" in src
    # 输出 2027-01e；不写 2027-01c 产物
    assert "t1358_paircausal_decw025_g2_eval_2027-01e.json" in src
    assert "diag_l1_breakdown_2027-01e.json" in src
    assert "heldout_500_2027-01e.json" in src
    assert "reports/t1358_paircausal_maskdec" not in src
    assert "diag_l1_breakdown_2027-01c" not in src and "heldout_500_2027-01c" not in src
    # baseline summary 预置检查
    assert "reports/paircausal_summary_2027-01b.json" in src
    assert "baseline summary missing in container" in src
    # slim 导出/分片（≤100MB）与停止/删除提示
    assert "export_slim_ckpt.py" in src
    assert "best_slim.pt" in src and "best_slim_chunks" in src and "best_slim_manifest.json" in src
    chunk_bytes = 94371840
    assert str(chunk_bytes) in src and chunk_bytes <= 100 * 1000 * 1000
    assert "openi task stop" in src and "openi task delete" in src
    # runner 校验统计字段
    for key in ("pair_rows_seen", "masked_decision_tokens", "masked_validation_tokens",
                "weighted_total", "expected_ok"):
        assert key in src


def test_export_slim_ckpt_roundtrip_and_chunk_protocol(tmp_path):
    torch = pytest.importorskip("torch")
    src = tmp_path / "best.pt"
    full = {
        "model": {"a.weight": torch.ones(4, 3, dtype=torch.float32),
                  "b.bias": torch.zeros(3, dtype=torch.float32),
                  "idx": torch.tensor([1, 2], dtype=torch.long)},
        "model_config": {"dim": 3},
        "tokenizer_layout": {"total": 10},
        "step": 5206,
        "best_val": 0.1,
        "best_step": 5206,
        "optimizer": {"state": {"x": torch.ones(2)}},
        "rng": torch.tensor([3], dtype=torch.long),
    }
    torch.save(full, str(src))
    out = tmp_path / "best_slim.pt"
    info = esc.export_slim(src, out)
    assert Path(info["slim_path"]) == out
    assert info["slim_bytes"] == out.stat().st_size
    assert info["slim_sha256"] == esc.sha256_file(out)
    blob = torch.load(str(out), map_location="cpu", weights_only=False)
    assert blob["slim"] is True and blob["dtype"] == "float16"
    assert "optimizer" not in blob and "rng" not in blob
    assert set(blob["model"].keys()) == {"a.weight", "b.bias", "idx"}
    assert blob["model"]["a.weight"].dtype == torch.float16
    assert blob["model"]["b.bias"].dtype == torch.float16
    assert blob["model"]["idx"].dtype == torch.long
    assert blob["step"] == 5206 and blob["best_val"] == 0.1
    assert blob["source_sha256"] == info["source_sha256"] == esc.sha256_file(src)
    assert blob["model_config"] == {"dim": 3} and blob["tokenizer_layout"] == {"total": 10}

    chunks_dir = tmp_path / "chunks"
    chunk_info = esc.split_chunks(out, chunks_dir, prefix="best_slim", chunk_bytes=32)
    assert chunk_info["chunk_count"] == len(chunk_info["chunks"]) >= 1
    names = [c["name"] for c in chunk_info["chunks"]]
    assert names == [f"best_slim_{i:03d}" for i in range(len(names))]
    assert chunk_info["total_bytes"] == out.stat().st_size
    re = b"".join((chunks_dir / n).read_bytes() for n in names)
    assert hashlib.sha256(re).hexdigest() == info["slim_sha256"]
    # 默认分片 ≤ 100MB
    assert esc.DEFAULT_CHUNK_BYTES <= 100 * 1000 * 1000
