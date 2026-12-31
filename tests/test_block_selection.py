# -*- coding: utf-8 -*-
"""T-1775：PRISM 块选择推理插件测试（CPU 小模型，不依赖 CUDA）。

覆盖卡面四类断言：
1. 默认关闭/未传时输出与旧实现完全一致（且根本不走选块分支）；
2. 开启且 budget=all / topk 覆盖全部 / 短序列回退 dense 时等价于 dense；
3. 预算受限时块选择真实生效、确定性，且严格保持因果（未来 token 不影响过去 logits）；
4. 增量 KV cache（prefill / 分块 prefill / 逐步 decode）与整段前向一致；非法配置报错；
   以及 infer.PrismGenerator 默认不传插件、开启时才传入。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="块选择插件测试需要 torch（CPU）")

from lightprism.infer import GenConfig, PrismGenerator  # noqa: E402
from lightprism.model import Attention, LightPrismModel, PrismConfig  # noqa: E402
from lightprism.plugins.block_selection import (  # noqa: E402
    BlockSelector,
    BlockSelectorConfig,
    ScoringBlockSelector,
    build_block_relevance,
    resolve_block_selector,
)
from lightprism.tokenizer import CharTokenizer, PrismTokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------
def _make_model(seed: int = 0, max_seq: int = 64) -> LightPrismModel:
    torch.manual_seed(seed)
    cfg = PrismConfig(vocab_size=128, dim=64, n_layers=2, n_heads=4, max_seq=max_seq)
    model = LightPrismModel(cfg)
    model.eval()
    return model


def _random_ids(seq_len: int, vocab: int = 128, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (1, seq_len), generator=g)


def _cfg(**kw) -> BlockSelectorConfig:
    base = dict(enabled=True, block_size=8, budget=0.5, local_blocks=1,
                dense_fallback_threshold=0)
    base.update(kw)
    return BlockSelectorConfig(**base)


# ---------------------------------------------------------------------------
# 1. 默认关闭 / 与旧实现一致
# ---------------------------------------------------------------------------
def test_disabled_path_matches_old_and_never_calls_selector(monkeypatch):
    model = _make_model()
    ids = _random_ids(32)
    with torch.no_grad():
        dense, _ = model(ids)
        # 显式传 enabled=False 的配置（默认关闭）
        off_cfg = BlockSelectorConfig(enabled=False)
        off, _ = model(ids, block_selector=off_cfg)
        inc_off, _ = model.incremental_forward(ids, block_selector=off_cfg)
        inc_default, _ = model.incremental_forward(ids)

        # 只看传入 None 的旧调用路径
        calls = []
        orig = ScoringBlockSelector.select_mask

        def _boom(self, *a, **k):  # pragma: no cover - 被调用即失败
            calls.append(1)
            raise AssertionError("关闭状态下不应调用块选择")

        monkeypatch.setattr(ScoringBlockSelector, "select_mask", _boom)
        none_logits, _ = model(ids, block_selector=None)
        none_inc, _ = model.incremental_forward(ids, block_selector=None)
        monkeypatch.setattr(ScoringBlockSelector, "select_mask", orig)

    assert calls == []
    assert torch.equal(dense, off) and torch.equal(dense, none_logits)
    assert torch.equal(dense, inc_off) and torch.equal(dense, inc_default)
    assert torch.equal(dense, none_inc)
    assert torch.allclose(dense, inc_off, atol=1e-5)


def test_resolve_and_default_config_disabled():
    assert resolve_block_selector(None) is None
    assert resolve_block_selector(False) is None
    assert resolve_block_selector(BlockSelectorConfig()) is None
    assert resolve_block_selector({"enabled": False}) is None
    assert GenConfig().block_selection is None
    assert BlockSelectorConfig().enabled is False
    assert BlockSelectorConfig().block_size == 64
    assert BlockSelectorConfig().budget == 1.0


def test_attention_forward_with_cache_default_identical():
    torch.manual_seed(0)
    cfg = PrismConfig(vocab_size=128, dim=64, n_layers=1, n_heads=4, max_seq=64)
    attn = Attention(cfg).eval()
    x = torch.randn(1, 24, 64)
    cos = torch.ones(24, 8)
    sin = torch.zeros(24, 8)
    with torch.no_grad():
        out_old, kv_old = attn.forward_with_cache(x, cos, sin, past_kv=None)
        out_new, kv_new = attn.forward_with_cache(
            x, cos, sin, past_kv=None, block_selector=BlockSelectorConfig(enabled=False))
        out_none, _ = attn.forward_with_cache(x, cos, sin, past_kv=None, block_selector=None)
    assert torch.equal(out_old, out_new) and torch.equal(out_old, out_none)
    assert torch.equal(kv_old[0], kv_new[0])


# ---------------------------------------------------------------------------
# 2. 开启且预算=all / dense 回退 等价于 dense
# ---------------------------------------------------------------------------
def test_budget_all_and_dense_fallback_equal_dense():
    model = _make_model()
    ids = _random_ids(32)
    with torch.no_grad():
        dense, _ = model(ids)
        for cfg in (
            _cfg(budget=1.0),
            _cfg(topk_blocks=99),
            _cfg(dense_fallback_threshold=32),
            _cfg(dense_fallback_threshold=1000),
            _cfg(local_blocks=99),
        ):
            logits, _ = model(ids, block_selector=cfg)
            assert torch.allclose(logits, dense, atol=1e-6, rtol=0), cfg
            assert resolve_block_selector(cfg) is not None  # 配置本身是 enabled=True
            mask = resolve_block_selector(cfg).select_mask(
                torch.randn(1, 2, 32, 16), torch.randn(1, 2, 32, 16), q_offset=0)
            assert mask is None


def test_budget_all_via_dict_true_dense_fallback_at_short_seq():
    model = _make_model()
    ids = _random_ids(16)
    with torch.no_grad():
        dense, _ = model(ids)
        # 默认 dense_fallback_threshold=128：16 token 短序列即使 budget=0.25 也回退 dense
        logits, _ = model(ids, block_selector={"enabled": True, "block_size": 4,
                                               "budget": 0.25, "dense_fallback_threshold": 128})
    assert torch.allclose(logits, dense, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. 预算受限：生效、确定性、因果
# ---------------------------------------------------------------------------
def test_block_relevance_and_mask_structure():
    torch.manual_seed(3)
    q = torch.randn(1, 2, 32, 16)
    k = torch.randn(1, 2, 32, 16)
    cfg = _cfg(block_size=8, budget=0.5, local_blocks=1)
    selector = resolve_block_selector(cfg)
    assert isinstance(selector, ScoringBlockSelector) and isinstance(selector, BlockSelector)

    mask = selector.select_mask(q, k, q_offset=0)
    assert mask is not None and mask.shape == (1, 1, 32, 32) and mask.dtype == torch.bool
    m = mask[0, 0]
    # 严格因果：上三角全 False
    assert not bool(m.triu(1).any())
    # 每个位置至少能看见自己（局部块包含当前块）
    idx = torch.arange(32)
    assert bool(m[idx, idx].all())
    # 选块真实生效：可见位置数少于完全因果
    causal = idx.unsqueeze(0) >= idx.unsqueeze(1)  # [i,j] j<=i
    assert int(m.sum()) < int(causal.sum())
    # 第 31 位：4 个候选块，keep=ceil(0.5*4)=2（含局部块 1 个）→ 可见位置 ≤ 16
    assert int(m[31].sum()) <= 16 and int(m[31].sum()) >= 8
    # 确定性：同样输入两次结果完全一致
    mask2 = selector.select_mask(q, k, q_offset=0)
    assert torch.equal(mask, mask2)


def test_build_block_relevance_is_causal_per_query_row():
    torch.manual_seed(4)
    q = torch.randn(1, 2, 24, 16)
    k = torch.randn(1, 2, 24, 16)
    scores1, valid1 = build_block_relevance(q, k, q_offset=0, block_size=8)
    assert scores1.shape == (1, 24, 3) and valid1.shape == (24, 3)
    # 修改未来 token（位置 >= 16 的 k 和 q）
    k2 = k.clone()
    q2 = q.clone()
    k2[:, :, 16:] = torch.randn_like(k2[:, :, 16:]) * 5
    q2[:, :, 16:] = torch.randn_like(q2[:, :, 16:]) * 5
    scores2, valid2 = build_block_relevance(q2, k2, q_offset=0, block_size=8)
    assert torch.equal(valid1, valid2)
    assert torch.allclose(scores1[:, :16, :], scores2[:, :16, :], atol=1e-6, rtol=0)
    # 块 2（key 16..23）对位置 <16 的 query 无可见 key → -inf
    assert torch.isneginf(scores1[0, :16, 2]).all()


def test_limited_budget_changes_logits_and_preserves_causality():
    model = _make_model()
    ids = _random_ids(32, seed=1)
    ids2 = ids.clone()
    ids2[:, 17:] = _random_ids(15, seed=99)   # 只改位置 17 及之后
    cfg = _cfg(block_size=8, budget=0.5, local_blocks=1)
    with torch.no_grad():
        dense, _ = model(ids)
        out1, _ = model(ids, block_selector=cfg)
        out2, _ = model(ids2, block_selector=cfg)
    # 选块真实改变输出
    assert not torch.allclose(out1, dense, atol=1e-6)
    # 因果：位置 0..16 的 logits 不依赖未来 token（位置 17+ 被改）
    assert torch.allclose(out1[:, :17], out2[:, :17], atol=1e-6, rtol=0)
    # 反向确认测试敏感：尾部确实变了
    assert not torch.allclose(out1[:, 17:], out2[:, 17:], atol=1e-4)


def test_chunked_incremental_causality_with_selection():
    model = _make_model()
    ids = _random_ids(32, seed=5)
    ids2 = ids.clone()
    ids2[:, 20:] = _random_ids(12, seed=77)
    cfg = _cfg(block_size=8, budget=0.5, local_blocks=1)
    with torch.no_grad():
        # 分块 prefill 0..15，然后逐步 decode；比较两序列在位置 <20 上的 logits
        l1, past1 = model.incremental_forward(ids[:, :16], block_selector=cfg)
        l2, past2 = model.incremental_forward(ids2[:, :16], block_selector=cfg)
    assert torch.allclose(l1, l2, atol=1e-6)
    with torch.no_grad():
        for pos in range(16, 20):
            step1 = ids[:, pos:pos + 1]
            step2 = ids2[:, pos:pos + 1]
            l1, past1 = model.incremental_forward(step1, past1, block_selector=cfg)
            l2, past2 = model.incremental_forward(step2, past2, block_selector=cfg)
            assert torch.allclose(l1[:, -1], l2[:, -1], atol=1e-6), f"pos={pos}"
        # 位置 20 起 token 不同 → logits 可不同（测试敏感）
        l1, past1 = model.incremental_forward(ids[:, 20:21], past1, block_selector=cfg)
        l2, past2 = model.incremental_forward(ids2[:, 20:21], past2, block_selector=cfg)
        assert not torch.allclose(l1[:, -1], l2[:, -1], atol=1e-4)


# ---------------------------------------------------------------------------
# 4. 增量缓存与整段前向一致 + 非法配置 + infer 接线
# ---------------------------------------------------------------------------
def test_incremental_cache_matches_full_with_selection():
    model = _make_model()
    ids = _random_ids(32, seed=7)
    cfg = _cfg(block_size=8, budget=0.5, local_blocks=1)
    with torch.no_grad():
        full, _ = model(ids, block_selector=cfg)

        # 一次性 prefill + 逐步 decode
        split = 16
        inc, past = model.incremental_forward(ids[:, :split], block_selector=cfg)
        assert torch.allclose(inc, full[:, :split], atol=1e-5, rtol=1e-4)
        for i in range(split, ids.shape[1]):
            step = ids[:, i:i + 1]
            inc, past = model.incremental_forward(step, past, block_selector=cfg)
            assert torch.allclose(inc[:, -1, :], full[:, i, :], atol=1e-5, rtol=1e-4), \
                f"位置 {i} 增量(选块)与整段前向不一致"

        # 分块 prefill（t>1 且 past_kv 非空）
        inc2, past2 = model.incremental_forward(ids[:, :8], block_selector=cfg)
        assert torch.allclose(inc2, full[:, :8], atol=1e-5, rtol=1e-4)
        inc3, past3 = model.incremental_forward(ids[:, 8:16], past2, block_selector=cfg)
        assert torch.allclose(inc3, full[:, 8:16], atol=1e-5, rtol=1e-4)
        for i in range(16, ids.shape[1]):
            inc4, past3 = model.incremental_forward(ids[:, i:i + 1], past3, block_selector=cfg)
            assert torch.allclose(inc4[:, -1, :], full[:, i, :], atol=1e-5, rtol=1e-4)


def test_invalid_config_raises():
    bad = [
        dict(block_size=0), dict(block_size=-8), dict(block_size=1.5), dict(block_size=True),
        dict(budget=0.0), dict(budget=-0.5), dict(budget=1.01), dict(budget="x"),
        dict(topk_blocks=-1), dict(topk_blocks=True), dict(local_blocks=-1),
        dict(dense_fallback_threshold=-1), dict(enabled="yes"), dict(scale_scores="no"),
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            BlockSelectorConfig(**kw)
    with pytest.raises(ValueError):
        ScoringBlockSelector(BlockSelectorConfig())          # disabled 不能构造
    with pytest.raises(TypeError):
        resolve_block_selector("bad")
    with pytest.raises(TypeError):
        resolve_block_selector({"enabled": True, "unknown_key": 1})
    with pytest.raises(ValueError):
        resolve_block_selector({"enabled": True, "block_size": 0})


def test_infer_generator_default_no_hook_and_enabled_passes_selector():
    tok = PrismTokenizer(CharTokenizer())
    cfg_model = PrismConfig(vocab_size=tok.vocab_size, dim=64, n_layers=1,
                            n_heads=4, max_seq=128)

    class RecordingModel(LightPrismModel):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.calls = []

        def incremental_forward(self, input_ids, past_kv=None, block_selector=None):
            self.calls.append(block_selector)
            return super().incremental_forward(
                input_ids, past_kv, block_selector=block_selector)

    torch.manual_seed(11)
    base_model = LightPrismModel(cfg_model).eval()
    rec_model = RecordingModel(cfg_model).eval()
    rec_model.load_state_dict(base_model.state_dict())

    # 默认 GenConfig：不传 block_selector，生成结果与普通模型逐 id 一致
    gen_base = PrismGenerator(base_model, tok, GenConfig(max_new_tokens=4))
    gen_rec = PrismGenerator(rec_model, tok, GenConfig(max_new_tokens=4))
    out_base = gen_base.generate("a")
    out_rec = gen_rec.generate("a")
    assert gen_rec.block_selector is None
    assert rec_model.calls and all(c is None for c in rec_model.calls)
    assert out_base["ids"] == out_rec["ids"]

    # 开启块选择：生成路径把 selector 传给 incremental_forward，且仍能完成生成
    rec_model.calls.clear()
    gen_on = PrismGenerator(rec_model, tok, GenConfig(
        max_new_tokens=4,
        block_selection={"enabled": True, "block_size": 4, "budget": 0.5,
                         "local_blocks": 1, "dense_fallback_threshold": 0},
    ))
    assert isinstance(gen_on.block_selector, ScoringBlockSelector)
    out_on = gen_on.generate("a")
    assert rec_model.calls and all(c is not None for c in rec_model.calls)
    assert "ids" in out_on and len(out_on["ids"]) <= 4
