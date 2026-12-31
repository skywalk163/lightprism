#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1775：PRISM 块选择推理插件离线基准（默认 dense 对照，支持 CPU fallback）。

测两组：

1. **attention 层基准**（默认 300M 注意力量级：dim=1024 / heads=16 / 1 层）：
   seq_len=2048/4096、budget=dense/0.5/0.25 的 prefill 吞吐、decode 单步吞吐、
   进程峰值内存（Windows 为 PeakWorkingSetSize；CUDA 为 max_memory_allocated）。
2. **整模型小配置基准**（默认 dim=128 / layers=2 / heads=4 / vocab=256，CPU 可跑）：
   同 seq_len 与预算下的 prefill 吞吐、峰值内存、与 dense 的 next-token argmax
   一致率、平均交叉熵与困惑度变化。

质量评测（冻结 30 题探针 L0 结构 / L1 语义）需要 300M checkpoint 与 GPU 推理；
本机没有时 JSON 中 ``quality_eval.status="not_ready"``，不伪造数字。

用法::

    python scripts/bench_block_selection.py --out reports/prism_block_selection_bench_2026-12.json
    python scripts/bench_block_selection.py --device cpu --mode all \
        --seq-lens 2048,4096 --budgets dense,0.5,0.25 --repeats 1
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

TASK_ID = "T-1775"
SCHEMA_VERSION = 1


def _parse_csv(text: str) -> List[str]:
    return [s.strip() for s in str(text).split(",") if s.strip()]


def _budget_specs(text: str) -> List[Tuple[str, Optional[float]]]:
    out: List[Tuple[str, Optional[float]]] = []
    for tok in _parse_csv(text):
        if tok.lower() in ("dense", "all", "1", "1.0", "100%", "100"):
            out.append(("dense", None))
        else:
            val = tok.rstrip("%")
            b = float(val)
            if tok.endswith("%"):
                b = b / 100.0
            if not (0.0 < b < 1.0):
                raise ValueError(f"非 dense 的 budget 必须在 (0,1) 内: {tok!r}")
            out.append((f"{b:g}", b))
    return out


def _sync(device: str) -> None:
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def _peak_memory_mb(device: str) -> Optional[float]:
    """峰值内存（MB）：CUDA 用 torch 统计；Windows 用进程 PeakWorkingSetSize。"""
    if str(device).startswith("cuda"):
        try:
            import torch

            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        except Exception:  # noqa: BLE001
            return None
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            psapi = ctypes.windll.psapi
            kernel32 = ctypes.windll.kernel32
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            handle = kernel32.GetCurrentProcess()
            ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
            if ok:
                return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
        except Exception:  # noqa: BLE001
            return None
    try:
        import resource

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux: KiB；macOS: bytes
        return round(rss / 1024 if sys.platform != "darwin" else rss / (1024 * 1024), 2)
    except Exception:  # noqa: BLE001
        return None


def _median(values: Sequence[float]) -> float:
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    return vals[mid] if n % 2 else 0.5 * (vals[mid - 1] + vals[mid])


def _selector_cfg(args, budget: Optional[float]):
    from lightprism.plugins.block_selection import BlockSelectorConfig

    if budget is None:
        return None
    return BlockSelectorConfig(
        enabled=True, block_size=args.block_size, budget=float(budget),
        local_blocks=args.local_blocks, dense_fallback_threshold=args.dense_fallback_threshold,
    )


def bench_attention(args, device: str, seq_lens: Sequence[int],
                    budgets: Sequence[Tuple[str, Optional[float]]]) -> List[Dict[str, Any]]:
    import torch

    from lightprism.model import Attention, PrismConfig, _rope_cache

    rows: List[Dict[str, Any]] = []
    max_seq = max(seq_lens)
    cfg = PrismConfig(vocab_size=256, dim=args.attention_dim, n_layers=1,
                      n_heads=args.attention_heads, max_seq=max_seq)
    torch.manual_seed(1234)
    attn = Attention(cfg).eval().to(device)
    for seq_len in seq_lens:
        g = torch.Generator(device="cpu").manual_seed(4321 + seq_len)
        x = torch.randn(1, seq_len, cfg.dim, generator=g).to(device)
        cos, sin = _rope_cache(seq_len, cfg.head_dim, cfg.rope_theta, device, x.dtype)
        x_step = torch.randn(1, 1, cfg.dim, generator=g).to(device)
        cos_step, sin_step = _rope_cache(1, cfg.head_dim, cfg.rope_theta, device, x.dtype,
                                         start=seq_len)
        for label, budget in budgets:
            sel_cfg = _selector_cfg(args, budget)
            # 先做一次不计时（建 RoPE/缓存分配），再计时 repeats 次取中位
            with torch.no_grad():
                _, kv = attn.forward_with_cache(x, cos, sin, past_kv=None,
                                                block_selector=sel_cfg)
            prefill_times: List[float] = []
            for _ in range(max(1, args.repeats)):
                _sync(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    _, kv = attn.forward_with_cache(x, cos, sin, past_kv=None,
                                                    block_selector=sel_cfg)
                _sync(device)
                prefill_times.append(time.perf_counter() - t0)
            prefill_s = _median(prefill_times)
            decode_times: List[float] = []
            for _ in range(max(1, args.repeats)):
                _sync(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    _, _kv2 = attn.forward_with_cache(x_step, cos_step, sin_step, past_kv=kv,
                                                      block_selector=sel_cfg)
                _sync(device)
                decode_times.append(time.perf_counter() - t0)
            decode_s = _median(decode_times)
            rows.append({
                "seq_len": int(seq_len),
                "budget": label,
                "block_size": None if sel_cfg is None else sel_cfg.block_size,
                "local_blocks": None if sel_cfg is None else sel_cfg.local_blocks,
                "prefill_s": round(prefill_s, 6),
                "prefill_ms": round(prefill_s * 1000.0, 2),
                "prefill_tokens_per_s": round(seq_len / prefill_s, 2) if prefill_s > 0 else None,
                "decode_step_s": round(decode_s, 6),
                "decode_step_ms": round(decode_s * 1000.0, 3),
                "decode_tokens_per_s": round(1.0 / decode_s, 2) if decode_s > 0 else None,
                "peak_memory_mb": _peak_memory_mb(device),
                "repeats": max(1, args.repeats),
            })
            print(f"[attention] seq={seq_len} budget={label} "
                  f"prefill={prefill_s:.2f}s decode={decode_s * 1000:.1f}ms", flush=True)
    return rows


def bench_model(args, device: str, seq_lens: Sequence[int],
                budgets: Sequence[Tuple[str, Optional[float]]]) -> List[Dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    from lightprism.model import LightPrismModel, PrismConfig

    rows: List[Dict[str, Any]] = []
    max_seq = max(seq_lens)
    cfg = PrismConfig(vocab_size=args.model_vocab, dim=args.model_dim,
                      n_layers=args.model_layers, n_heads=args.model_heads, max_seq=max_seq)
    torch.manual_seed(2026)
    model = LightPrismModel(cfg).eval().to(device)
    for seq_len in seq_lens:
        g = torch.Generator(device="cpu").manual_seed(9876 + seq_len)
        ids = torch.randint(0, args.model_vocab, (1, seq_len), generator=g).to(device)
        with torch.no_grad():
            dense_logits, _ = model(ids)
        targets = ids[:, 1:]
        dense_lp = dense_logits[:, :-1, :].float()
        dense_ce = float(F.cross_entropy(
            dense_lp.reshape(-1, args.model_vocab), targets.reshape(-1)).item())
        dense_ppl = float(torch.exp(torch.tensor(dense_ce)).item())
        dense_arg = dense_logits.argmax(dim=-1)
        for label, budget in budgets:
            sel_cfg = _selector_cfg(args, budget)
            times: List[float] = []
            logits = None
            for _ in range(max(1, args.repeats)):
                _sync(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    logits, _ = model(ids, block_selector=sel_cfg)
                _sync(device)
                times.append(time.perf_counter() - t0)
            sec = _median(times)
            assert logits is not None
            arg = logits.argmax(dim=-1)
            agreement = float((arg == dense_arg).float().mean().item())
            ce = float(F.cross_entropy(
                logits[:, :-1, :].float().reshape(-1, args.model_vocab),
                targets.reshape(-1)).item())
            ppl = float(torch.exp(torch.tensor(ce)).item())
            rows.append({
                "seq_len": int(seq_len),
                "budget": label,
                "block_size": None if sel_cfg is None else sel_cfg.block_size,
                "local_blocks": None if sel_cfg is None else sel_cfg.local_blocks,
                "prefill_s": round(sec, 6),
                "prefill_ms": round(sec * 1000.0, 2),
                "prefill_tokens_per_s": round(seq_len / sec, 2) if sec > 0 else None,
                "peak_memory_mb": _peak_memory_mb(device),
                "argmax_agreement_vs_dense": round(agreement, 6),
                "mean_ce": round(ce, 6),
                "ppl": round(ppl, 4),
                "ppl_dense": round(dense_ppl, 4),
                "ppl_delta_pct": round((ppl - dense_ppl) / dense_ppl * 100.0, 4)
                if dense_ppl > 0 else None,
                "repeats": max(1, args.repeats),
            })
            print(f"[model] seq={seq_len} budget={label} {sec:.2f}s "
                  f"agree={agreement:.4f} ppl_delta={rows[-1]['ppl_delta_pct']}%", flush=True)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-1775 PRISM 块选择推理插件离线基准")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--mode", default="all", choices=["all", "attention", "model"])
    ap.add_argument("--seq-lens", default="2048,4096")
    ap.add_argument("--budgets", default="dense,0.5,0.25")
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--local-blocks", type=int, default=1)
    ap.add_argument("--dense-fallback-threshold", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--attention-dim", type=int, default=1024)
    ap.add_argument("--attention-heads", type=int, default=16)
    ap.add_argument("--model-dim", type=int, default=128)
    ap.add_argument("--model-layers", type=int, default=2)
    ap.add_argument("--model-heads", type=int, default=4)
    ap.add_argument("--model-vocab", type=int, default=256)
    ap.add_argument("--out", default=str(REPO / "reports" / "prism_block_selection_bench_2026-12.json"))
    ap.add_argument("--quality-ckpt", default="", help="可选：300M checkpoint 路径（本机无则 not_ready）")
    args = ap.parse_args(argv)

    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 基准需要 torch: {exc}", file=sys.stderr)
        return 2

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        print("[错误] 指定了 cuda 但 torch.cuda.is_available()=False", file=sys.stderr)
        return 2
    seq_lens = [int(s) for s in _parse_csv(args.seq_lens)]
    budgets = _budget_specs(args.budgets)

    platform_info = {
        "device": dev,
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_threads": int(torch.get_num_threads()),
        "python": sys.version.split()[0],
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "fallback": dev == "cpu",
    }

    attention_rows: List[Dict[str, Any]] = []
    model_rows: List[Dict[str, Any]] = []
    if args.mode in ("all", "attention"):
        attention_rows = bench_attention(args, dev, seq_lens, budgets)
    if args.mode in ("all", "model"):
        model_rows = bench_model(args, dev, seq_lens, budgets)

    ckpt = Path(args.quality_ckpt) if args.quality_ckpt else None
    if ckpt is not None and ckpt.is_file() and dev == "cuda":
        quality = {"status": "pending", "reason": "checkpoint 与 GPU 就绪，但本脚本未内置探针评测；需 T-1770/T-1768 驱动"}
    else:
        reasons = []
        if dev != "cuda":
            reasons.append("本机无 CUDA GPU，CPU fallback 只跑随机权重基准")
        if ckpt is None or not ckpt.is_file():
            reasons.append("无 300M checkpoint（MIX2 best）")
        reasons.append("冻结 30 题探针（T-1768：L1 前 30，480/贪心/约束开/守卫 0）质量评测未跑")
        quality = {
            "status": "not_ready",
            "reason": "；".join(reasons),
            "probe": "T-1768 freeze: data/eval/ladder/L1.json items[0:30], "
                     "max_new_tokens=480, greedy, constrain_structure=True, max_same_token_run=0",
        }

    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_ID,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform_info,
        "config": {
            "seq_lens": seq_lens,
            "budgets": [b for b, _ in budgets],
            "block_size": args.block_size,
            "local_blocks": args.local_blocks,
            "dense_fallback_threshold": args.dense_fallback_threshold,
            "repeats": max(1, args.repeats),
            "attention_layer": {
                "dim": args.attention_dim, "heads": args.attention_heads, "layers": 1,
                "note": "300M 注意力量级（实际模型 dim=1024/heads=16）的单个 Attention 层",
            },
            "full_model": {
                "dim": args.model_dim, "layers": args.model_layers,
                "heads": args.model_heads, "vocab": args.model_vocab,
                "note": "CPU fallback 用的小配置随机权重模型；非 300M 检查点",
            },
        },
        "attention_bench": attention_rows,
        "model_bench": model_rows,
        "quality_eval": quality,
        "readiness": "not_ready",
        "readiness_reason": (
            "质量门槛未验证：开启块选择不得让 L0 结构下降、L1 语义下降 ≤1 题；"
            "本机无 GPU/300M checkpoint，未跑冻结 30 题探针，故标 not_ready。"
        ),
        "notes": [
            "dense = 不传 block_selector（原实现路径）；0.5/0.25 = BlockSelectorConfig(enabled=True, budget=…)",
            "attention_bench 为单层 Attention 前向耗时（prefill 整段 + KV cache 后单步 decode），非整网生成",
            "peak_memory_mb 在 CPU 上为进程 PeakWorkingSetSize（Windows）/ru_maxrss（*nix）；CUDA 为 max_memory_allocated",
            "model_bench 的 ppl 为随机权重小模型在随机 token 序列上的 next-token 困惑度，只用于衡量选块前后输出分布偏移，不代表真实语言质量",
            "GPU（C500 CUDA）上应重跑本脚本并把 quality_eval 替换为真实 30 题探针 L0/L1 结果后再决定阶段二接入",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"WROTE {out} ({out.stat().st_size} bytes); readiness={result['readiness']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
