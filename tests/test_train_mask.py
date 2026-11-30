# -*- coding: utf-8 -*-
"""T-0575：loss 掩码的口径测试。

覆盖卡面第 4 条：

1. 任务/提示段（``<FORMAT>`` 行 + ``<TASK>…</TASK>``）**不计 loss**；
2. 只对代码段与判决 token（``<D:…>`` / ``<V:…>``）计 loss；
3. 控制 token 权重参数化（默认 0.3）且只作用于**结构位置**；
4. 打包后权重 / 类型与 targets 一位不差，pad 位置权重恒 0。

数值断言不靠「看起来对」：直接拿模型 forward 的加权 loss 与手算的
``Σ per_token·w / Σ w`` 对齐，并证明「改掉提示段的目标不影响 loss」。
"""

from __future__ import annotations

import pytest

from lightprism.demo.train_demo import (
    DEFAULT_STRUCTURE_WEIGHT,
    TOKEN_CODE,
    TOKEN_DECISION,
    TOKEN_PROMPT,
    TOKEN_STRUCTURE,
    TOKEN_TYPES,
    TOKEN_VALIDATION,
    DemoTrainConfig,
    DemoTrainer,
    encode_with_mask,
    encode_with_weights,
    load_demo_vocab,
    pack_stream_masked,
    prompt_spans,
    token_type_id,
)
from lightprism.model import LightPrismModel, PrismConfig

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = ROOT / "data" / "vocab_4096.json"

torch = pytest.importorskip("torch", reason="掩码的 loss 口径需要 torch")

CODE_SEQ = (
    "<FORMAT>json</FORMAT>\n"
    "<TASK>计算 3 加 4</TASK>\n"
    "<CODE>\n打印(3 加 4)。\n</CODE>\n"
    "<V:PASS>\n"
)


def _decision_seq(vocab) -> str:
    label = sorted(vocab.decisions)[0]
    return (
        "<FORMAT>runtime</FORMAT>\n"
        "<TASK>把结果写进文件</TASK>\n"
        f"<D:{label}>\n"
        "<CODE>\n设 x 为 1\n</CODE>\n"
        "<V:PASS>\n"
    )


def _tiny_model(vocab) -> LightPrismModel:
    cfg = PrismConfig(vocab_size=vocab.vocab_size, dim=32, n_layers=1, n_heads=2,
                      max_seq=64, ffn_mult=2.0, qk_norm=True, tie_embedding=True)
    torch.manual_seed(0)
    return LightPrismModel(cfg)


# ---- 1. 提示段的字符区间 ------------------------------------------------
def test_prompt_spans_cover_format_line_and_task_segment():
    spans = prompt_spans(CODE_SEQ)
    assert spans, "没有识别出任何提示段"
    # FORMAT 整行
    assert spans[0][0] == 0
    assert CODE_SEQ[spans[0][0]:spans[0][1]].startswith("<FORMAT>")
    assert "\n" not in CODE_SEQ[spans[0][0]:spans[0][1] - 1]
    # TASK 段
    task_start = CODE_SEQ.index("<TASK>")
    task_end = CODE_SEQ.index("</TASK>") + len("</TASK>")
    assert any(a <= task_start and b >= task_end for a, b in spans)
    # 代码段不在掩码内
    code_start = CODE_SEQ.index("<CODE>")
    assert not any(a <= code_start < b for a, b in spans)


def test_prompt_spans_can_be_disabled():
    assert prompt_spans(CODE_SEQ, mask_format=False)
    spans = prompt_spans("<TASK>只有任务</TASK>\n<CODE>\nx\n</CODE>\n")
    assert len(spans) == 1 and spans[0][0] == 0


# ---- 2. 按 token 类型给权重 ---------------------------------------------
def test_encode_with_mask_weights_follow_token_types():
    vocab = load_demo_vocab(VOCAB_PATH)
    ids, weights, types = encode_with_mask(vocab, CODE_SEQ)
    assert len(ids) == len(weights) == len(types)
    assert weights and max(weights) == 1.0

    seen = {name: 0 for name in TOKEN_TYPES}
    for tid, w, t in zip(ids, weights, types):
        name = TOKEN_TYPES[t]
        seen[name] += 1
        if name == TOKEN_PROMPT:
            assert w == 0.0, f"提示段 token {vocab.tokens[tid]!r} 权重应为 0"
        elif name == TOKEN_STRUCTURE:
            assert w == pytest.approx(DEFAULT_STRUCTURE_WEIGHT)
        else:
            assert w == 1.0

    assert seen[TOKEN_PROMPT] > 0, "FORMAT/TASK 段没有被掩住"
    assert seen[TOKEN_CODE] > 0
    assert seen[TOKEN_STRUCTURE] > 0, "<CODE>/</CODE> 应作为结构位置计控制权重"
    assert seen[TOKEN_VALIDATION] > 0, "<V:PASS> 是判决 token，必须计 loss"


def test_decision_tokens_are_counted_not_masked():
    vocab = load_demo_vocab(VOCAB_PATH)
    seq = _decision_seq(vocab)
    ids, weights, types = encode_with_mask(vocab, seq)
    decision_n = sum(1 for t in types if TOKEN_TYPES[t] == TOKEN_DECISION)
    assert decision_n > 0, "决策 token 没有出现"
    for tid, w, t in zip(ids, weights, types):
        if TOKEN_TYPES[t] == TOKEN_DECISION:
            assert w == 1.0


def test_structure_weight_is_configurable():
    vocab = load_demo_vocab(VOCAB_PATH)
    _, weights, types = encode_with_mask(vocab, CODE_SEQ, structure_weight=0.7)
    struct_w = [w for w, t in zip(weights, types) if TOKEN_TYPES[t] == TOKEN_STRUCTURE]
    assert struct_w and all(w == pytest.approx(0.7) for w in struct_w)


def test_legacy_weighting_unchanged_when_mask_off():
    """关掉 mask 时仍是旧口径：控制 token = control_weight，文本 = 1.0。"""
    vocab = load_demo_vocab(VOCAB_PATH)
    ids, weights = encode_with_weights(vocab, CODE_SEQ, control_weight=3.0)
    assert len(ids) == len(weights)
    assert all(w in (1.0, 3.0) for w in weights)
    assert max(weights) == 3.0 and min(weights) == 1.0


# ---- 3. 打包对齐 --------------------------------------------------------
def test_pack_stream_masked_aligns_targets_weights_and_types():
    vocab = load_demo_vocab(VOCAB_PATH)
    ids, weights, types = encode_with_mask(vocab, CODE_SEQ)
    seqs = [(ids, weights, types)] * 6
    inp, tgt, w, tt = pack_stream_masked(seqs, 32, vocab.pad_id)
    assert inp and len(inp) == len(tgt) == len(w) == len(tt)
    for i in range(len(inp)):
        assert len(inp[i]) == len(tgt[i]) == len(w[i]) == len(tt[i]) == 32
    # targets 错位一位：块内 inp[1:] == tgt[:-1]
    assert inp[0][1:] == tgt[0][:-1]


# ---- 4. 数值：掩码真的把提示段排除在 loss 之外 --------------------------
def test_masked_loss_equals_manual_weighted_sum():
    vocab = load_demo_vocab(VOCAB_PATH)
    ids, weights, types = encode_with_mask(vocab, CODE_SEQ)
    inp, tgt, w, tt = pack_stream_masked([(ids, weights, types)] * 5, 64, vocab.pad_id)
    model = _tiny_model(vocab)
    input_ids = torch.tensor([inp[0]], dtype=torch.long)
    targets = torch.tensor([tgt[0]], dtype=torch.long)
    loss_w = torch.tensor([w[0]], dtype=torch.float32)
    type_ids = torch.tensor([tt[0]], dtype=torch.long)

    _, loss = model(input_ids, targets, loss_weights=loss_w)
    logits, _ = model(input_ids)
    per = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
        reduction="none").view(targets.shape)
    manual = float((per * loss_w).sum() / loss_w.sum())
    assert float(loss) == pytest.approx(manual, rel=1e-5)


def test_change_prompt_targets_does_not_change_masked_loss():
    """提示段权重 0 的硬证据：把那一段的 target 打乱，loss 必须纹丝不动。"""
    vocab = load_demo_vocab(VOCAB_PATH)
    ids, weights, types = encode_with_mask(vocab, CODE_SEQ)
    inp, tgt, w, tt = pack_stream_masked([(ids, weights, types)] * 5, 64, vocab.pad_id)
    model = _tiny_model(vocab)
    input_ids = torch.tensor([inp[0]], dtype=torch.long)
    targets = torch.tensor([tgt[0]], dtype=torch.long)
    loss_w = torch.tensor([w[0]], dtype=torch.float32)
    type_ids = torch.tensor([tt[0]], dtype=torch.long)

    _, base = model(input_ids, targets, loss_weights=loss_w)
    mask = type_ids == token_type_id(TOKEN_PROMPT)
    assert bool(mask.any())
    mutated = targets.clone()
    mutated[mask] = (mutated[mask] + 7) % vocab.vocab_size
    _, after = model(input_ids, mutated, loss_weights=loss_w)
    assert float(after) == pytest.approx(float(base), abs=1e-6)

    # 反向对照：改代码段的目标必须让 loss 变
    code_mask = type_ids == token_type_id(TOKEN_CODE)
    mutated2 = targets.clone()
    mutated2[code_mask] = (mutated2[code_mask] + 7) % vocab.vocab_size
    _, changed = model(input_ids, mutated2, loss_weights=loss_w)
    assert abs(float(changed) - float(base)) > 1e-6


# ---- 5. 按类型统计 ------------------------------------------------------
def test_type_stats_groups_loss_by_token_type():
    vocab = load_demo_vocab(VOCAB_PATH)
    ids, weights, types = encode_with_mask(vocab, _decision_seq(vocab))
    inp, tgt, w, tt = pack_stream_masked([(ids, weights, types)] * 5, 64, vocab.pad_id)
    model = _tiny_model(vocab)
    trainer = DemoTrainer.__new__(DemoTrainer)  # 只借方法，不跑 __init__（不建数据/设备）
    trainer.torch = torch
    logits, _ = model(torch.tensor([inp[0]], dtype=torch.long))
    stats = trainer._type_stats(logits, torch.tensor([tgt[0]], dtype=torch.long),
                                torch.tensor([tt[0]], dtype=torch.long))
    assert stats
    assert set(stats) <= set(TOKEN_TYPES)
    assert stats[TOKEN_CODE]["n"] > 0
    assert stats[TOKEN_DECISION]["n"] > 0, "决策 token 应有独立统计"
    for name, item in stats.items():
        assert item["n"] > 0
        assert item["loss"] == item["loss"]  # 不是 NaN


# ---- 6. 默认值 ----------------------------------------------------------
def test_config_defaults_mask_on_and_structure_weight_point_three():
    cfg = DemoTrainConfig()
    assert cfg.loss_mask is True
    assert cfg.structure_weight == pytest.approx(0.3)
    assert cfg.keep_best == 1 and cfg.keep_last == 1