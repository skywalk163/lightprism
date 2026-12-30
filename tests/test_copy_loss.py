# -*- coding: utf-8 -*-
"""T-1701: --copy-loss-weight 5.0x（题面内完整字面量）行为测试（CPU only）。"""
from __future__ import annotations

from pathlib import Path

from lightprism.demo.train_demo import (
    DemoTrainConfig,
    _copy_literal_char_spans,
    _copy_token_mask,
    build_arg_parser,
    encode_with_mask,
    encode_with_weights,
    load_demo_vocab,
    pack_stream_masked,
)

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "data" / "vocab_4096.json"

SEQ = (
    '<TASK>用 30、12 和 160 算 "记录"，不要 6</TASK>\n'
    "<CODE>\n"
    "设 数据 为 [30, 12, 20, 60, 160]\n"
    '打印 "记录"\n'
    '打印 "模板"\n'
    "打印 30 加 12\n"
    "</CODE>\n"
    "<V:PASS>\n"
)


def test_copy_literal_spans_prompt_and_code():
    spans = _copy_literal_char_spans(SEQ)
    assert spans
    # locate code literals by direct substring scanning in full SEQ
    code_start = SEQ.index("<CODE>") + len("<CODE>")
    code_end = SEQ.index("</CODE>")
    code = SEQ[code_start:code_end]
    marked_text = []
    for a, b in spans:
        marked_text.append(SEQ[a:b])
    joined = "|".join(marked_text)
    assert "30" in joined and "12" in joined and "160" in joined
    assert "记录" in joined
    # template literal 20 / 模板 not in prompt; 60 is substring of 160 but not standalone 60 in prompt
    for bad in ("20", "60", "模板", "数据"):
        assert bad not in marked_text, bad
    # prompt region itself is not marked as code literal span
    prompt_end = SEQ.index("</TASK>")
    assert all(a >= code_start for a, _ in spans)
    assert all(b <= code_end for _, b in spans)


def test_copy_weights_only_prompt_literals():
    vocab = load_demo_vocab(VOCAB)
    ids, weights = encode_with_weights(
        vocab, SEQ, control_weight=0.35, literal_loss_weight=1.0,
        copy_loss_weight=5.0)
    ids5, mask = _copy_token_mask(vocab, SEQ)[0], _copy_token_mask(vocab, SEQ)[2]
    assert ids5 == ids
    # reconstruct code-region token weights; marked tokens are 5.0, other non-control text 1.0
    marked_count = 0
    for tid, w, m in zip(ids, weights, mask):
        if tid in vocab.control_ids:
            assert w == 0.35
        elif m:
            assert w == 5.0
            marked_count += 1
        else:
            assert w == 1.0
    assert marked_count >= 8  # 30/12/160/记录等
    # prompt tokens must not be weighted 5.0 (only code spans marked)
    assert mask.count(True) == marked_count


def test_backward_compat_default_and_both_flags():
    vocab = load_demo_vocab(VOCAB)
    ids0, w0 = encode_with_weights(vocab, SEQ, control_weight=0.35)
    ids1, w1 = encode_with_weights(
        vocab, SEQ, control_weight=0.35, literal_loss_weight=1.0,
        copy_loss_weight=1.0)
    assert ids0 == ids1 and w0 == w1
    # literal-only weights all code literals incl 20/60/模板; copy-only excludes template literals
    _, wl = encode_with_weights(vocab, SEQ, control_weight=0.35, literal_loss_weight=5.0)
    assert 5.0 in wl and wl != w1
    # both flags >1: union of literal + copy spans (copy raises subset, literal covers rest)
    _, wc = encode_with_weights(
        vocab, SEQ, control_weight=0.35, literal_loss_weight=5.0, copy_loss_weight=5.0)
    assert wc == wl


def test_escaped_string_and_unclosed_string():
    text = '<TASK>输出 "a\\"b" 和 未闭合</TASK>\n<CODE>\n打印 "a\\"b"\n打印 "未闭合\n</CODE>\n<V:PASS>\n'
    spans = _copy_literal_char_spans(text)
    pieces = [text[a:b] for a, b in spans]
    assert any('a\\"b' in p for p in pieces)
    assert any("未闭合" in p for p in pieces)


def test_encode_with_mask_copy_weight_optional():
    vocab = load_demo_vocab(VOCAB)
    ids, weights, types = encode_with_mask(
        vocab, SEQ, structure_weight=0.3, mask_prompt=True,
        literal_loss_weight=1.0, copy_loss_weight=5.0)
    assert ids
    assert any(w == 5.0 for w in weights)
    # default 1.0 unchanged set
    _, w0, _ = encode_with_mask(vocab, SEQ, structure_weight=0.3, mask_prompt=True)
    assert set(w0) <= {0.0, 0.3, 1.0}


def test_pack_stream_masked_aligns_copy_weights():
    vocab = load_demo_vocab(VOCAB)
    ids, weights = encode_with_weights(
        vocab, SEQ, control_weight=0.35, literal_loss_weight=1.0, copy_loss_weight=5.0)
    seq_len = 8
    seqs = [(ids, weights, [0] * len(ids))] * 8
    inp, tgt, wrows, trows = pack_stream_masked(seqs, seq_len, vocab.pad_id)
    assert inp and len(inp) == len(tgt) == len(wrows) == len(trows)
    for pos, w in enumerate(wrows[0]):
        if tgt[0][pos] == vocab.pad_id:
            assert w == 0.0
        else:
            assert w == weights[pos + 1]


def test_config_and_cli_defaults_and_override():
    cfg = DemoTrainConfig()
    assert cfg.copy_loss_weight == 1.0
    parser = build_arg_parser()
    assert parser.parse_args([]).copy_loss_weight == 1.0
    assert parser.parse_args(["--copy-loss-weight", "5.0"]).copy_loss_weight == 5.0