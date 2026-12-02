# -*- coding: utf-8 -*-
"""T-0579：DCU 上关闭不可用的 flash SDP 后端，改用 mem_efficient / math。

本机（SCNet BW 卡 + DTK 26.04 / torch 2.5.1+hip）上 ``F.scaled_dot_product_attention``
会挑 flash 后端，但 Aotriton 在编译期被关掉、``flash_attn_2_cuda*.so`` 也不存在，
于是前向直接 ``RuntimeError: No matching libraries found for flash_attn_2_cuda*.so``。
这里在解释器启动时（``site`` 阶段）把 flash 后端关掉，只保留 mem_efficient 与 math。

只影响 SDPA 的后端选择，不改模型结构、不改超参、不改数据口径。
设置 ``LP_DISABLE_FLASH_SDP=0`` 可关闭本补丁（用于对照排查）。
"""

import os

if os.environ.get("LP_DISABLE_FLASH_SDP", "1") == "1":
    try:
        import torch

        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    except Exception:  # pragma: no cover - 只是兜底，失败就退回 torch 默认
        pass
