#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1838: PAIRCAUSAL_MASKDEC 纯逻辑模块（零依赖、零训练）。

* ``is_pair_repair_sequence``：判断文本是否为多 ``<CODE>`` 块配对修复序列
  （至少出现 2 次 ``</CODE>`` 且含 ``<D:``）。MIX2 单块翻译行返回 False。
* ``apply_maskdec_weights``：把 ``vocab.kind_of(token_id)`` 为 ``decision`` 或
  ``validation`` 的 token 的 loss weight 置 0.0，返回 ``(new_weights, counts)``；
  其余 token 权重原样保留，且不修改调用方传入的列表。
* ``maskdec_enabled``：读取 ``PAIRCAUSAL_MASKDEC`` 环境开关（仅 "1" 开启，默认关闭）。

对输入/上下文不做删改；仅置零 loss weight。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Sequence, Tuple

MASKDEC_ENV = "PAIRCAUSAL_MASKDEC"
MASKED_KINDS: Tuple[str, ...] = ("decision", "validation")


def maskdec_enabled(env: Mapping[str, str] | None = None) -> bool:
    """``PAIRCAUSAL_MASKDEC=1`` 才开启；未设置/0/其他值一律关闭（与 T-1819 默认一致）。"""
    source = os.environ if env is None else env
    return str(source.get(MASKDEC_ENV, "0")).strip() == "1"


def is_pair_repair_sequence(text: Any) -> bool:
    """多 ``<CODE>`` 块配对修复序列：至少 2 次 ``</CODE>`` 且含 ``<D:``。"""
    if not isinstance(text, str):
        return False
    return text.count("</CODE>") >= 2 and "<D:" in text


def apply_maskdec_weights(
    vocab: Any, token_ids: Sequence[int], weights: Sequence[float]
) -> Tuple[List[float], Dict[str, int]]:
    """把 decision/validation token 的 loss weight 置 0.0。

    Returns:
        (new_weights, counts)：new_weights 为新列表（不改入参）；counts 含
        ``decision`` / ``validation`` / ``total``。
    """
    ids = list(token_ids)
    src_weights = list(weights)
    if len(ids) != len(src_weights):
        raise ValueError(
            "token_ids 与 weights 长度不一致: %d != %d" % (len(ids), len(src_weights))
        )
    new_weights: List[float] = list(src_weights)
    counts = {"decision": 0, "validation": 0, "total": 0}
    for idx, tid in enumerate(ids):
        kind = vocab.kind_of(tid)
        if kind in MASKED_KINDS:
            new_weights[idx] = 0.0
            counts[kind] += 1
            counts["total"] += 1
    return new_weights, counts
