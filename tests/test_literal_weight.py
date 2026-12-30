# -*- coding: utf-8 -*-
"""T-1602: --literal-loss-weight 5.0x 行为与打包对齐测试（CPU only）。"""
from __future__ import annotations

from pathlib import Path

import pytest

from lightprism.demo.train_demo import (
    DemoTrainConfig,
    build_arg_parser,
    encode_with_mask,
    encode_with_weights,
    load_demo_vocab,
    pack_stream_masked,
)

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "data" / "vocab_4096.json"

SEQ = (
    "<TASK>对列表 [60, 15] 写求和并输出 \"记录\"</TASK>\n"
    "<CODE>\n"
    "设 数据 为 [60, 15]\n"
    "打印 \"记录\"\n"
    "</CODE>\n"
    "<V:PASS>\n"
)


def _lit_positions(vocab):
    ids, offsets = vocab.encode_with_offsets(SEQ)
    from lightprism.demo.train_demo import _literal_token_mask
    ids2, _offs, mask = _literal_token_mask(vocab, SEQ)
    assert ids2 == ids
    return ids, mask


def test_helpers_and_default_backward_compat():
    vocab = load_demo_vocab(VOCAB)
    ids, weights = encode_with_weights(vocab, SEQ, control_weight=0.35)
    ids0, weights0 = encode_with_weights(
        vocab, SEQ, control_weight=0.35, literal_loss_weight=1.0)
    assert ids == ids0 and weights == weights0
    # 默认 1.0：仅控制 token=0.35，文字 token=1.0
    assert all((w == 0.35 if tid in vocab.control_ids else w == 1.0)
               for tid, w in zip(ids, weights))


def test_literal_tokens_weighted_in_code_only():
    vocab = load_demo_vocab(VOCAB)
    ids, mask = _lit_positions(vocab)
    # 代码区里的数字与字符串 token 被标记
    marked_pieces = ["".join(vocab.tokens[i] for i, m in zip(ids, mask) if m)]
    assert "60" in marked_pieces[0] and "15" in marked_pieces[0]
    assert "记录" in marked_pieces[0]
    # 任务区（<TASK> 内）的 60/15/"记录" 不应被标记
    task_marked = False
    seen_task = 0
    for tid, m in zip(ids, mask):
        piece = vocab.tokens[tid] if tid < vocab.size else ""
        if piece == "<TASK>":
            seen_task += 1
            continue
        if piece == "</TASK>":
            seen_task = 0
            continue
        if seen_task and m:
            task_marked = True
            break
    assert not task_marked
    # 模板文字不应被加权
    code_text = "设 数据 为"
    lit_pieces = "".join(vocab.tokens[i] for i, m in zip(ids, mask) if m)
    assert "设" not in lit_pieces and "数据" not in lit_pieces

    ids5, weights5 = encode_with_weights(
        vocab, SEQ, control_weight=0.35, literal_loss_weight=5.0)
    assert ids5 == ids
    lit_count = 0
    for tid, w, m in zip(ids5, weights5, mask):
        if tid in vocab.control_ids:
            assert w == 0.35
        elif m:
            assert w == 5.0
            lit_count += 1
        else:
            assert w == 1.0
    assert lit_count >= 6  # 60/15/引号/记录等均被计权


def test_escaped_quote_and_unclosed_string():
    vocab = load_demo_vocab(VOCAB)
    text = "<TASK>无关 99</TASK>\n<CODE>\n打印 \"a\\\"b\"\n</CODE>\n<V:PASS>\n"
    from lightprism.demo.train_demo import _literal_token_mask
    ids, _offs, mask = _literal_token_mask(vocab, text)
    pieces = "".join(vocab.tokens[i] for i, m in zip(ids, mask) if m)
    assert "a" in pieces and "b" in pieces
    # 任务区 99 不应被加权
    assert "99" not in pieces


def test_encode_with_mask_literal_weight_optional():
    vocab = load_demo_vocab(VOCAB)
    ids, weights, types = encode_with_mask(
        vocab, SEQ, structure_weight=0.3, mask_prompt=True,
        literal_loss_weight=5.0)
    assert ids
    assert any(w == 5.0 for w in weights)
    # 1.0 时保持旧口径（代码文本 1.0 / 结构 0.3 / prompt 0）
    _, w1, _ = encode_with_mask(vocab, SEQ, structure_weight=0.3, mask_prompt=True)
    assert set(w1) <= {0.0, 0.3, 1.0}


def test_pack_stream_masked_aligns_weights_to_targets():
    vocab = load_demo_vocab(VOCAB)
    ids, weights = encode_with_weights(
        vocab, SEQ, control_weight=0.35, literal_loss_weight=5.0)
    seq_len = 8
    # 拼接多份保证至少一个完整块
    seqs = [(ids, weights, [0] * len(ids))] * 6
    inp, tgt, wrows, trows = pack_stream_masked(seqs, seq_len, vocab.pad_id)
    assert inp and tgt and len(wrows) == len(inp) == len(trows)
    # 第一块 targets 应等于原序列第 1..seq_len 位（未跨样本；SEQ 很长）
    first_w = wrows[0]
    for pos, w in enumerate(first_w):
        if tgt[0][pos] == vocab.pad_id:
            assert w == 0.0
        else:
            # 权重应等于该 target 在原始拼接序列中的权重
            assert w == weights[pos + 1]


def test_config_and_cli_default_and_override():
    cfg = DemoTrainConfig()
    assert cfg.literal_loss_weight == 1.0
    parser = build_arg_parser()
    a = parser.parse_args([])
    assert a.literal_loss_weight == 1.0
    b = parser.parse_args(["--literal-loss-weight", "5.0"])
    assert b.literal_loss_weight == 5.0