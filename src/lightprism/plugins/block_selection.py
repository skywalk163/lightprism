# -*- coding: utf-8 -*-
"""PRISM 块选择评分推理插件（T-1775，**默认关闭**）。

定位
----
离线探测用的可插拔注意力块选择：把 key 序列切成 ``block_size`` 的块，对每个
query 位置按 **query 与 key 块的平均缩放点积相关度** 打分，只保留预算内的
top 块（外加最近的 ``local_blocks`` 个局部块），其余 key 位置在 softmax 前掩掉。
确定性的贪心块选择，无随机数；只在 eval 推理路径生效，不改变训练行为、不改
checkpoint 格式、不改 TokenSpace、不接光学硬件。

因果性
------
选择是 **逐 query 位置独立** 的：位置 ``i`` 的得分只由 ``q_i`` 与 ``k_{j<=i}``
计算，且最终 allow mask 恒有 ``j <= i``。因此未来 token 不会影响过去 logits
（预算受限时也成立），由 ``tests/test_block_selection.py`` 兜住。

默认关闭
--------
``BlockSelectorConfig.enabled`` 默认 ``False``；``resolve_block_selector(None/False/
disabled config)`` 返回 ``None``，``Attention.forward_with_cache`` 在 selector 为
``None`` 时走**原实现分支**（不构造掩码、不调用 SDPA 之外的任何算子），输出与旧
实现逐 token 一致。``budget >= 1.0``、``topk_blocks`` 覆盖全部候选块、序列长度
``<= dense_fallback_threshold`` 或 ``local_blocks`` 覆盖全部候选块时也回退 dense
（返回 ``None``）。

本模块顶层不 import torch（配置/解析可在无 torch 环境导入）；张量计算时才延迟
导入，便于纯配置单测与 CLI 帮助。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = [
    "BlockSelectorConfig",
    "BlockSelector",
    "ScoringBlockSelector",
    "resolve_block_selector",
    "build_block_relevance",
]


@dataclass(frozen=True)
class BlockSelectorConfig:
    """块选择配置。非法值在构造时直接 ``ValueError``（不静默兜底）。"""

    enabled: bool = False
    #: key 分块大小（token 数）
    block_size: int = 64
    #: >0 时按固定保留块数预算（覆盖 budget）
    topk_blocks: int = 0
    #: (0, 1]：每个 query 位置保留的候选 key 块比例；1.0 = dense
    budget: float = 1.0
    #: 每个 query 位置至少保留最近 N 个候选 key 块（因果局部窗口）
    local_blocks: int = 1
    #: 总序列长度 <= 该阈值时回退 dense（短序列选块无收益）
    dense_fallback_threshold: int = 128
    #: 相关度打分是否乘 1/sqrt(head_dim)（与注意力 logits 同尺度）
    scale_scores: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled 必须是 bool，实得 {self.enabled!r}")
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int) \
                or self.block_size <= 0:
            raise ValueError(f"block_size 必须是正整数，实得 {self.block_size!r}")
        if isinstance(self.topk_blocks, bool) or not isinstance(self.topk_blocks, int) \
                or self.topk_blocks < 0:
            raise ValueError(f"topk_blocks 必须是非负整数，实得 {self.topk_blocks!r}")
        try:
            budget = float(self.budget)
        except (TypeError, ValueError):
            raise ValueError(f"budget 必须是 (0, 1] 内的数，实得 {self.budget!r}") from None
        if not (0.0 < budget <= 1.0):
            raise ValueError(f"budget 必须在 (0, 1] 内，实得 {self.budget!r}")
        if isinstance(self.local_blocks, bool) or not isinstance(self.local_blocks, int) \
                or self.local_blocks < 0:
            raise ValueError(f"local_blocks 必须是非负整数，实得 {self.local_blocks!r}")
        if isinstance(self.dense_fallback_threshold, bool) \
                or not isinstance(self.dense_fallback_threshold, int) \
                or self.dense_fallback_threshold < 0:
            raise ValueError(
                f"dense_fallback_threshold 必须是非负整数，实得 {self.dense_fallback_threshold!r}")
        if not isinstance(self.scale_scores, bool):
            raise ValueError(f"scale_scores 必须是 bool，实得 {self.scale_scores!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "block_size": self.block_size,
            "topk_blocks": self.topk_blocks,
            "budget": float(self.budget),
            "local_blocks": self.local_blocks,
            "dense_fallback_threshold": self.dense_fallback_threshold,
            "scale_scores": self.scale_scores,
        }


class BlockSelector:
    """块选择器抽象：``select_mask(q, k, q_offset=...) -> bool mask [B,1,Tq,Tk] | None``。

    ``None`` 表示回退 dense（调用方走原实现分支）。``q``/``k`` 形状 ``[B,H,T,D]``，
    已过 QK-Norm 与 RoPE；``q_offset`` 是当前 query 段首 token 的绝对位置，
    也等于已有 KV 缓存长度（``k.shape[2] == q_offset + q.shape[2]``）。
    """

    name = "base"

    def __init__(self, config: BlockSelectorConfig) -> None:
        self.config = config

    def select_mask(self, q: Any, k: Any, *, q_offset: int = 0) -> Optional[Any]:
        raise NotImplementedError


def build_block_relevance(q: Any, k: Any, *, q_offset: int = 0,
                          block_size: int = 64, scale: bool = True) -> Tuple[Any, Any]:
    """逐 query 位置对 key 块的相关度打分（确定性、因果）。

    返回 ``(scores, block_valid)``：

    * ``scores``：``[B, Tq, n_kb]`` float32，``scores[b, i, blk]`` 是位置
      ``q_offset+i`` 的 query 与该 key 块内**可见 key（j <= q_offset+i）** 的平均
      缩放点积（对 heads 与可见 key 取平均）；无可见 key 的块为 ``-inf``；
    * ``block_valid``：``[Tq, n_kb]`` bool，表示该 query 对块是否有可见 key。

    ``n_kb = ceil(Tk / block_size)``；按 query 分块计算以限制峰值内存。
    """
    import torch

    if q.dim() != 4 or k.dim() != 4:
        raise ValueError(f"q/k 必须是 4D [B,H,T,D]，实得 {tuple(q.shape)} / {tuple(k.shape)}")
    if q.shape[0] != k.shape[0] or q.shape[1] != k.shape[1] or q.shape[3] != k.shape[3]:
        raise ValueError(f"q/k 的 B/H/D 不一致: {tuple(q.shape)} vs {tuple(k.shape)}")
    b, h, tq, d = q.shape
    tk = int(k.shape[2])
    q_offset = int(q_offset)
    if q_offset < 0 or q_offset + tq != tk:
        raise ValueError(f"q_offset={q_offset} + Tq={tq} 必须等于 Tk={tk}")
    if block_size <= 0:
        raise ValueError("block_size 必须为正整数")
    if tq == 0 or tk == 0:
        empty = torch.empty((b, tq, 0), dtype=torch.float32, device=q.device)
        return empty, torch.empty((tq, 0), dtype=torch.bool, device=q.device)

    n_kb = (tk + block_size - 1) // block_size
    scale_factor = (1.0 / (d ** 0.5)) if scale else 1.0
    scores = torch.full((b, tq, n_kb), float("-inf"), dtype=torch.float32, device=q.device)
    block_valid = torch.zeros((tq, n_kb), dtype=torch.bool, device=q.device)

    key_idx = torch.arange(tk, device=q.device)
    # query 分块：每块 block_size 行，logits 峰值 ~ B*H*block_size*Tk*4 bytes
    chunk = int(block_size)
    for qs in range(0, tq, chunk):
        qe = min(tq, qs + chunk)
        qc = qe - qs
        q_pos = q_offset + torch.arange(qs, qe, device=q.device)      # [qc]
        cut = int(q_pos.max().item()) + 1                             # 只算可见列
        q_part = q[:, :, qs:qe, :].float()
        k_part = k[:, :, :cut, :].float()
        logits = torch.matmul(q_part, k_part.transpose(-1, -2)) * scale_factor  # [B,H,qc,cut]
        valid = key_idx[:cut].unsqueeze(0) <= q_pos.unsqueeze(1)     # [qc,cut] bool
        nblk_cut = (cut + block_size - 1) // block_size
        pad = nblk_cut * block_size - cut
        if pad:
            logits = torch.nn.functional.pad(logits, (0, pad))
            valid_pad = torch.nn.functional.pad(valid, (0, pad), value=False)
        else:
            valid_pad = valid
        vals = logits.view(b, h, qc, nblk_cut, block_size)
        vmask = valid_pad.view(1, 1, qc, nblk_cut, block_size).to(vals.dtype)
        num = (vals * vmask).sum(dim=1).sum(dim=-1)                  # [B,qc,nblk_cut]
        cnt = valid_pad.view(qc, nblk_cut, block_size).sum(dim=-1)   # [qc,nblk_cut]
        den = (cnt.to(num.dtype) * h).unsqueeze(0).clamp(min=1.0)
        block_scores = num / den
        valid_blocks = cnt > 0
        block_scores = block_scores.masked_fill(~valid_blocks.unsqueeze(0), float("-inf"))
        scores[:, qs:qe, :nblk_cut] = block_scores
        block_valid[qs:qe, :nblk_cut] = valid_blocks
    return scores, block_valid


class ScoringBlockSelector(BlockSelector):
    """确定性 PRISM 块选择：逐 query 按块相关度 top-k + 局部块，返回因果 allow mask。"""

    name = "prism_block_score_v1"

    def __init__(self, config: BlockSelectorConfig) -> None:
        if not isinstance(config, BlockSelectorConfig):
            raise TypeError(f"config 必须是 BlockSelectorConfig，实得 {type(config)!r}")
        if not config.enabled:
            raise ValueError("ScoringBlockSelector 需要 enabled=True 的配置；"
                             "默认关闭时请用 resolve_block_selector 得到 None")
        super().__init__(config)

    def _blocks_to_keep(self, n_candidates: int) -> int:
        cfg = self.config
        if cfg.topk_blocks > 0:
            keep = int(cfg.topk_blocks)
        else:
            keep = int(math.ceil(float(cfg.budget) * n_candidates - 1e-12))
        return max(1, min(int(n_candidates), keep))

    def select_mask(self, q: Any, k: Any, *, q_offset: int = 0) -> Optional[Any]:
        import torch

        cfg = self.config
        b, h, tq, d = q.shape
        tk = int(k.shape[2])
        q_offset = int(q_offset)
        total_len = q_offset + tq
        if total_len <= cfg.dense_fallback_threshold:
            return None
        if total_len <= cfg.block_size:
            return None
        bs = cfg.block_size
        n_kb = (tk + bs - 1) // bs

        # 预算覆盖全部块 → dense 回退（不进入选块分支）
        if cfg.topk_blocks <= 0 and cfg.budget >= 1.0:
            return None
        if cfg.topk_blocks >= n_kb:
            return None
        # 局部窗口覆盖全部 key 块 → 每行都必然全选，直接回退 dense
        if cfg.local_blocks >= n_kb:
            return None

        scores, block_valid = build_block_relevance(
            q, k, q_offset=q_offset, block_size=bs, scale=cfg.scale_scores)
        # scores: [B,Tq,n_kb]；不同 batch 行独立选块（通常 B=1）
        allow = torch.zeros((b, tq, tk), dtype=torch.bool, device=q.device)
        device = q.device
        key_idx = torch.arange(tk, device=device)
        any_selection = False

        # 先把每个 query 位置能看见的候选块数算出来：位置 pos 只可能看块 0..pos//bs
        positions = q_offset + torch.arange(tq, device=device)
        cand_counts = (positions // bs + 1).clamp(max=n_kb)  # [Tq]

        for row in range(tq):
            pos = int(positions[row].item())
            n_cand = int(cand_counts[row].item())
            if n_cand <= 0:
                continue
            keep_k = self._blocks_to_keep(n_cand)
            local_k = min(int(cfg.local_blocks), n_cand)
            if keep_k >= n_cand:
                # 该行预算内覆盖全部候选块 → 因果 dense 行
                allow[:, row, : pos + 1] = True
                continue
            any_selection = True
            local_blocks = set(range(n_cand - local_k, n_cand)) if local_k > 0 else set()
            need = max(0, keep_k - len(local_blocks))
            for bi in range(b):
                chosen = set(local_blocks)
                if need > 0:
                    row_scores = scores[bi, row, :n_cand].clone()
                    # 无可见 key 的候选块（理论上块起点<=pos 时至少有一个可见 key，防御性处理）
                    row_scores = row_scores.masked_fill(
                        ~block_valid[row, :n_cand], float("-inf"))
                    # 稳定确定性排序：分数高优先；并列取块号大的（更靠近 query）
                    order = sorted(range(n_cand),
                                   key=lambda blk: (-float(row_scores[blk].item()), -blk))
                    for blk in order:
                        if len(chosen) >= keep_k:
                            break
                        # 跳过无可见 key 的块，避免白占预算
                        if not bool(block_valid[row, blk]):
                            continue
                        chosen.add(blk)
                for blk in chosen:
                    start = blk * bs
                    end = min(tk, start + bs, pos + 1)
                    if end > start:
                        allow[bi, row, start:end] = True

        if not any_selection:
            return None
        # 防御：任何行都不得出现未来位置
        causal = key_idx.unsqueeze(0) <= positions.unsqueeze(1)  # [Tq,Tk]
        allow = allow & causal.unsqueeze(0)
        return allow.unsqueeze(1)  # [B,1,Tq,Tk]，可由 SDPA 广播到 H


def resolve_block_selector(obj: Any) -> Optional[BlockSelector]:
    """把 None/False/bool/dict/配置/实例统一解析为 ``BlockSelector | None``。

    * ``None`` / ``False`` / ``enabled=False`` 的配置 → ``None``（默认关闭）；
    * ``True`` → 默认参数开启的 ``ScoringBlockSelector``；
    * ``Mapping`` → ``BlockSelectorConfig(**obj)``（非法键/值各自报 ``TypeError``/``ValueError``）；
    * ``BlockSelectorConfig`` → enabled 时返回 ``ScoringBlockSelector``，否则 ``None``；
    * 其他未知类型 → ``TypeError``（不静默忽略）。
    """
    if obj is None or obj is False:
        return None
    if obj is True:
        return ScoringBlockSelector(BlockSelectorConfig(enabled=True))
    if isinstance(obj, BlockSelectorConfig):
        return ScoringBlockSelector(obj) if obj.enabled else None
    if isinstance(obj, Mapping):
        try:
            cfg = BlockSelectorConfig(**dict(obj))
        except TypeError as exc:
            raise TypeError(f"非法块选择配置字段: {exc}") from None
        return ScoringBlockSelector(cfg) if cfg.enabled else None
    if isinstance(obj, BlockSelector):
        if not obj.config.enabled:
            return None
        return obj
    raise TypeError(f"无法解析 block_selector: {type(obj)!r}；"
                    "合法类型为 None/bool/dict/BlockSelectorConfig/BlockSelector")
