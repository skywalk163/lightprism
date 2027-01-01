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
#: 2027-01 质量门槛（T-1806）：在冻结 L1 探针前 N 题上的语义/检查通过数相对 dense 的最大下降。
QUALITY_GATE_SEMANTIC_DROP_MAX = 1
QUALITY_GATE_CHECK_PASS_DROP_MAX = 1


def quality_gate_decision(per_budget: Sequence[Dict[str, Any]], *,
                          semantic_drop_max: int = QUALITY_GATE_SEMANTIC_DROP_MAX,
                          check_pass_drop_max: int = QUALITY_GATE_CHECK_PASS_DROP_MAX) -> Dict[str, Any]:
    """按预设质量门槛给 readiness（go / no-go / not_ready）。

    per_budget 每项：``budget``（"dense" 为基线）、``semantic_ok``、``check_pass``、
    ``speedup_vs_dense``（可选，decode 或 prefill 加速比；>1 表示比 dense 快）。
    规则：至少一个非 dense 预算同时满足「semantic_ok 下降 ≤ 1 题」「check_pass 下降 ≤ 1 题」
    且「测到加速（speedup_vs_dense > 1.0）」才 go；都测了但无一满足 → no-go；
    缺 dense 基线或缺预算测量 → not_ready。
    """
    dense = next((r for r in per_budget if r.get("budget") == "dense"), None)
    sparse = [r for r in per_budget if r.get("budget") != "dense"]
    if dense is None or not sparse:
        return {"readiness": "not_ready", "reason": "缺 dense 基线或稀疏预算测量", "passing": []}
    base_sem = dense.get("semantic_ok")
    base_cp = dense.get("check_pass")
    if base_sem is None or base_cp is None:
        return {"readiness": "not_ready", "reason": "dense 基线缺 semantic_ok/check_pass", "passing": []}
    passing: List[str] = []
    details: List[Dict[str, Any]] = []
    any_unmeasured = False
    for r in sparse:
        sem = r.get("semantic_ok")
        cp = r.get("check_pass")
        speed = r.get("speedup_vs_dense")
        if sem is None or cp is None:
            any_unmeasured = True
            details.append({"budget": r.get("budget"), "measured": False})
            continue
        sem_drop = int(base_sem) - int(sem)
        cp_drop = int(base_cp) - int(cp)
        quality_ok = sem_drop <= int(semantic_drop_max) and cp_drop <= int(check_pass_drop_max)
        speed_ok = bool(speed is not None and float(speed) > 1.0)
        ok = quality_ok and speed_ok
        details.append({"budget": r.get("budget"), "semantic_drop": sem_drop,
                        "check_pass_drop": cp_drop, "quality_ok": quality_ok,
                        "speedup_vs_dense": speed, "speed_ok": speed_ok, "ok": ok})
        if ok:
            passing.append(str(r.get("budget")))
    if passing:
        return {"readiness": "go", "reason": f"预算 {passing} 满足质量门槛且测到加速", "passing": passing,
                "details": details}
    if any_unmeasured and len(details) == sum(1 for d in details if not d.get("measured", True)):
        return {"readiness": "not_ready", "reason": "稀疏预算未全部测到", "passing": [],
                "details": details}
    return {"readiness": "no-go", "reason": "无稀疏预算同时满足质量门槛与加速", "passing": [],
            "details": details}


def _checkpoint_provenance(path: str) -> Dict[str, Any]:
    """T-1806：记录 checkpoint 文件 sha 与 slim provenance（只读，不加载权重）。"""
    import hashlib
    from collections.abc import Mapping as _Mapping

    info: Dict[str, Any] = {"path": str(path), "file_bytes": None, "file_sha256": None,
                            "source_sha256": None, "step": None, "best_val": None,
                            "slim": None, "mode": None, "provenance": None}
    p = Path(path)
    if not p.is_file():
        return info
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    info["file_bytes"] = p.stat().st_size
    info["file_sha256"] = h.hexdigest()
    full = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
    if info["file_sha256"] == full:
        info.update(mode="full", provenance="full_sha_match", source_sha256=full,
                    step=4900, slim=False)
        return info
    try:
        import torch  # type: ignore
        blob = torch.load(p, map_location="cpu", weights_only=False)
        meta: Dict[str, Any] = {}
        if isinstance(blob, _Mapping):
            for src in (blob, blob.get("meta") if isinstance(blob.get("meta"), _Mapping) else {}):
                if isinstance(src, _Mapping):
                    for key in ("source_sha256", "step", "best_val", "slim"):
                        if src.get(key) is not None and meta.get(key) is None:
                            meta[key] = src.get(key)
        del blob
        info["source_sha256"] = meta.get("source_sha256")
        info["step"] = meta.get("step")
        info["best_val"] = meta.get("best_val")
        info["slim"] = meta.get("slim")
        if (meta.get("source_sha256") == full and meta.get("step") is not None
                and int(meta.get("step")) == 4900 and meta.get("slim") is not False):
            info.update(mode="slim", provenance="slim_source_sha_match", slim=True)
    except Exception as exc:  # noqa: BLE001
        info["provenance_error"] = f"{type(exc).__name__}: {exc}"
    return info


def run_quality_eval(args, dev: str,
                     budgets: Sequence[Tuple[str, Optional[float]]]) -> Dict[str, Any]:
    """T-1806：在真实 MIX2 checkpoint + GPU 上跑 MIX2 小样本质量评测（冻结 L1 前 N 题）。"""
    import torch

    from lightprism.plugins.block_selection import BlockSelectorConfig, resolve_block_selector

    tasks_data = json.loads(Path(args.quality_tasks).read_text(encoding="utf-8"))
    items = tasks_data["items"] if isinstance(tasks_data, dict) else tasks_data
    tasks = [dict(t) for t in items[: int(args.quality_n)]]
    # 与 T-1804/T-1768 同口径的 checker 和 G2 评测
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_diag_c500", REPO / "scripts" / "run_diag_c500.py")
    rdc = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(rdc)
    from lightprism.demo.eval_ladder import InProcChecker
    from lightprism.demo.infer_demo import load_demo_generator

    checker = InProcChecker(args.light_root, timeout=10.0) if args.light_root else None
    if checker is None or not checker.available():
        return {"status": "blocked", "readiness": "not_ready",
                "reason": f"light checker 不可用（light_root={args.light_root!r}）"}
    per_budget: List[Dict[str, Any]] = []
    for label, budget in budgets:
        sel = None
        if budget is not None:
            cfg = BlockSelectorConfig(
                enabled=True, block_size=args.block_size, budget=float(budget),
                local_blocks=args.local_blocks, dense_fallback_threshold=args.dense_fallback_threshold)
            sel = resolve_block_selector(cfg)
        gen = load_demo_generator(str(args.quality_ckpt), max_new_tokens=int(args.quality_budget_tokens),
                                  device=dev, constrain_structure=True,
                                  mask_empty_slots=True, force_structure=True,
                                  max_blank_tokens=2, max_same_token_run=0)
        gen.core.cfg.block_selection = sel
        gen.core.block_selector = sel
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        res = rdc.eval_g2(gen, tasks, checker=checker,
                          max_new_tokens=int(args.quality_budget_tokens), check_timeout_s=10.0,
                          progress_every=10)
        L1 = (res.get("summary") or {}).get("L1") or {}
        entry = {
            "budget": label,
            "n": L1.get("n"),
            "semantic_ok": L1.get("semantic_ok"),
            "check_pass": L1.get("check_pass"),
            "counts_toward": L1.get("counts_toward"),
            "truncated": L1.get("truncated"),
            "empty_code": L1.get("empty_code"),
            "elapsed_s": res.get("elapsed_s"),
            "peak_memory_mb": (round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                               if dev == "cuda" else None),
        }
        per_budget.append(entry)
        del gen
        if dev == "cuda":
            torch.cuda.empty_cache()
    dense = next((r for r in per_budget if r["budget"] == "dense"), None)
    for r in per_budget:
        if dense and dense.get("elapsed_s") and r.get("elapsed_s"):
            r["speedup_vs_dense"] = round(float(dense["elapsed_s"]) / float(r["elapsed_s"]), 4)
        else:
            r["speedup_vs_dense"] = None
    gate = quality_gate_decision(per_budget)
    return {
        "status": "measured",
        "probe": f"data/eval/ladder/L1.json items[0:{int(args.quality_n)}] + InProcChecker(light src)",
        "decode": {"max_new_tokens": int(args.quality_budget_tokens), "decoding": "greedy",
                   "constrain_structure": True, "max_same_token_run": 0},
        "checkpoint": str(args.quality_ckpt),
        "checkpoint_provenance": _checkpoint_provenance(args.quality_ckpt),
        "thresholds": {
            "semantic_drop_max_questions": QUALITY_GATE_SEMANTIC_DROP_MAX,
            "check_pass_drop_max_questions": QUALITY_GATE_CHECK_PASS_DROP_MAX,
            "require_speedup_vs_dense": True,
        },
        "per_budget": per_budget,
        "readiness": gate["readiness"],
        "readiness_reason": gate["reason"],
        "passing_budgets": gate["passing"],
        "gate_details": gate.get("details", []),
        "plugin_default_enabled": False,
    }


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
    ap.add_argument("--budgets", nargs="+", default=["dense,0.5,0.25"],
                    help="预算列表：可逗号分隔或空格分隔（如 --budgets 1.0 0.75 0.5 0.25）")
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
    ap.add_argument("--out", "--out-json", dest="out",
                    default=str(REPO / "reports" / "prism_block_selection_bench_2026-12.json"))
    ap.add_argument("--out-md", default="")
    ap.add_argument("--quality-ckpt", "--checkpoint", dest="quality_ckpt", default="",
                    help="可选：300M checkpoint 路径（本机无则 not_ready）")
    ap.add_argument("--quality-tasks", default=str(REPO / "data" / "eval" / "ladder" / "L1.json"))
    ap.add_argument("--quality-n", type=int, default=30)
    ap.add_argument("--quality-budget-tokens", type=int, default=480)
    ap.add_argument("--light-root", default="")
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
    budget_text = ",".join(args.budgets) if isinstance(args.budgets, (list, tuple)) else str(args.budgets)
    budgets = _budget_specs(budget_text)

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
    readiness = "not_ready"
    readiness_reason = (
        "质量门槛未验证：开启块选择不得让 L0 结构下降、L1 语义下降 ≤1 题；"
        "本机无 GPU/300M checkpoint，未跑冻结 30 题探针，故标 not_ready。"
    )
    if ckpt is not None and ckpt.is_file() and dev == "cuda":
        quality = run_quality_eval(args, dev, budgets)
        readiness = str(quality.get("readiness") or "not_ready")
        readiness_reason = str(quality.get("reason") or quality.get("readiness_reason") or "")
    else:
        reasons = []
        if dev != "cuda":
            reasons.append("本机无 CUDA GPU，CPU fallback 只跑随机权重基准")
        if ckpt is None or not ckpt.is_file():
            reasons.append("无 300M checkpoint（MIX2 best）")
        reasons.append("冻结 30 题探针（T-1768：L1 前 30，480/贪心/约束开/守卫 0）质量评测未跑")
        quality = {
            "status": "blocked" if (dev == "cuda" and (ckpt is None or not ckpt.is_file())) else "not_ready",
            "reason": "；".join(reasons),
            "probe": "T-1768 freeze: data/eval/ladder/L1.json items[0:30], "
                     "max_new_tokens=480, greedy, constrain_structure=True, max_same_token_run=0",
        }
        if quality["status"] == "blocked":
            readiness = "not_ready"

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
        "readiness": readiness,
        "readiness_reason": readiness_reason,
        "notes": [
            "dense = 不传 block_selector（原实现路径）；0.5/0.25 = BlockSelectorConfig(enabled=True, budget=…)",
            "attention_bench 为单层 Attention 前向耗时（prefill 整段 + KV cache 后单步 decode），非整网生成",
            "peak_memory_mb 在 CPU 上为进程 PeakWorkingSetSize（Windows）/ru_maxrss（*nix）；CUDA 为 max_memory_allocated",
            "model_bench 的 ppl 为随机权重小模型在随机 token 序列上的 next-token 困惑度，只用于衡量选块前后输出分布偏移，不代表真实语言质量",
            "GPU（C500 CUDA）上应重跑本脚本并把 quality_eval 替换为真实 30 题探针 L0/L1 结果后再决定阶段二接入",
            "块选择插件默认 enabled=False；本脚本任何测量都不改默认推理路径",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if args.out_md:
        md = Path(args.out_md)
        lines = [
            "# PRISM 块选择探测（2027-01，C500 真机）",
            "",
            f"- 生成时间：{result['generated_at']}；平台：{platform_info.get('system')} {platform_info.get('machine')} {dev} GPU={platform_info.get('gpu')}",
            f"- readiness：**{readiness}**；原因：{readiness_reason}",
            f"- checkpoint：`{args.quality_ckpt or '(未提供)'}`",
            "",
            "## attention 层基准（单层 dim/heads/seq）",
            "",
            "| seq_len | budget | prefill_ms | decode_ms | peak_memory_mb |",
            "|---:|---|---:|---:|---:|",
        ]
        for r in attention_rows:
            lines.append(f"| {r.get('seq_len')} | {r.get('budget')} | {r.get('prefill_ms')} | {r.get('decode_step_ms')} | {r.get('peak_memory_mb')} |")
        lines += ["", "## 小配置整模型基准（随机权重代理）", "",
                  "| seq_len | budget | prefill_ms | argmax_agreement | ppl_delta_pct |",
                  "|---:|---|---:|---:|---:|"]
        for r in model_rows:
            lines.append(f"| {r.get('seq_len')} | {r.get('budget')} | {r.get('prefill_ms')} | {r.get('argmax_agreement_vs_dense')} | {r.get('ppl_delta_pct')} |")
        lines += ["", "## 质量评测（冻结 L1 前 N 题，真实 MIX2 权重）", ""]
        q = quality
        if q.get("status") == "measured":
            lines += ["| budget | n | semantic_ok | check_pass | elapsed_s | speedup_vs_dense |",
                      "|---|---:|---:|---:|---:|---:|"]
            for r in q["per_budget"]:
                lines.append(f"| {r.get('budget')} | {r.get('n')} | {r.get('semantic_ok')} | {r.get('check_pass')} | {r.get('elapsed_s')} | {r.get('speedup_vs_dense')} |")
            lines += ["", f"质量门槛：semantic_ok 下降 ≤ {QUALITY_GATE_SEMANTIC_DROP_MAX} 题、check_pass 下降 ≤ {QUALITY_GATE_CHECK_PASS_DROP_MAX} 题且测到加速；通过预算：{q.get('passing_budgets')}"]
        else:
            lines.append(f"状态：{q.get('status')}；{q.get('reason')}")
        lines += ["", "> 插件默认关闭（enabled=False）；未修改模型默认行为/G2/题面/checker/TokenSpace。", ""]
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text("\n".join(lines), encoding="utf-8")
    print(f"WROTE {out} ({out.stat().st_size} bytes); readiness={result['readiness']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
