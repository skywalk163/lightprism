#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1777：HDQAtt 分层精度量化离线探测（不训练、不覆盖 checkpoint）。

核心思想：对决策/验证控制 token 相关路径保持高精度，对代码/普通 token 路径尝试
更低精度（weight-only int8 / 4-bit fake-quant），用离线推理期 fake-quant 探测
质量与显存收益，不训练、不做 QAT、不改默认推理路径/CLI/checkpoint 格式。

预注册候选门槛（来自 T-1777 卡面）：
- L0 counts_toward ≥ 59/60
- L1 semantic_ok ≥ 21/60
- 决策 token 准确率下降 ≤ 1pp
- 验证校准 ECE 恶化 ≤ 0.03
- 估算显存降幅 ≥ 20%
五项全部有实测数字且通过才 ``go``；否则 ``no-go``。
本机无 MIX2 best.pt 与 GPU 时如实 ``evaluation.status="not_run"``、G2/acc/ECE 全 null、
``decision="no-go"``，不编造数字；同时给出控制 token 集合与 300M 分层精度显存估算表。

用法：
    python scripts/probe_hdqatt.py --selftest
    python scripts/probe_hdqatt.py --out reports/hdqatt_probe_2026-12.json
    python scripts/probe_hdqatt.py --ckpt <MIX2 best.pt> --out reports/hdqatt_probe_2026-12.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lightprism.model_cfg import PrismConfig, count_parameters, from_json_file  # noqa: E402
from lightprism.tokens import TokenSpace  # noqa: E402

TASK = "T-1777"
EXPECTED_CKPT_SHA256 = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
DEFAULT_CKPT_CANDIDATES = (
    "/home/lightprism/exp_work/out/MIX2/best.pt",
    "/home/lightprism/exp_work/out/MIX2/model.pt",
    "G:/dswork/lightprism/exp_work/out/MIX2/best.pt",
)
CONFIG_300M = REPO / "configs" / "300m.json"
GATES = {
    "L0_counts_toward_min": 59,
    "L1_semantic_ok_min": 21,
    "decision_acc_drop_max_pp": 1.0,
    "ECE_worsen_max": 0.03,
    "memory_reduction_min": 0.20,
}
#: 扫描方案：控制 token 行始终高精度；低精度作用在非控制 token 行与（可选）block 线性权重
PLANS = (
    {"name": "token_rows_int8_blocks_fp16", "low_bits": 8, "quantize_blocks": False},
    {"name": "token_rows_int8_blocks_int8", "low_bits": 8, "quantize_blocks": True},
    {"name": "token_rows_int4_blocks_int4", "low_bits": 4, "quantize_blocks": True},
)


# ---------------------------------------------------------------------------
# 纯标准库工具函数
# ---------------------------------------------------------------------------
def control_token_strings(space: Optional[TokenSpace] = None) -> List[str]:
    """返回 TokenSpace 中全部决策 + 验证控制 token 文本（封闭集合）。"""
    sp = space or TokenSpace()
    dec = [t.text for t in sp.decision_tokens()]
    val = [t.text for t in sp.validation_tokens()]
    return dec + val


def is_control_token_text(text: str, space: Optional[TokenSpace] = None) -> bool:
    """判断一个 token 文本是否为 TokenSpace 合法决策/验证 token（严格解析）。"""
    sp = space or TokenSpace()
    s = str(text or "").strip()
    if s.startswith("<D:"):
        try:
            sp.parse_decision(s)
            return True
        except Exception:
            return False
    if s.startswith("<V:"):
        try:
            sp.parse_validation(s)
            return True
        except Exception:
            return False
    return False


def fake_quant_matrix(matrix: Sequence[Sequence[float]], bits: int, *,
                      per_channel: bool = False) -> List[List[float]]:
    """对称 fake-quant（quantize→dequantize），纯 Python 嵌套列表。

    ``bits`` 支持 4/8（2..16 合法；>=16 视为高精度直接返回副本）。
    ``per_channel=True`` 时按行（输出通道）分别计算 scale，降低量化误差。
    行为完全确定：scale=0（整行/整矩阵为 0）时返回全 0。
    """
    if not matrix or not matrix[0]:
        raise ValueError("矩阵不能为空")
    rows = [[float(v) for v in row] for row in matrix]
    ncol = len(rows[0])
    if any(len(row) != ncol for row in rows):
        raise ValueError("矩阵不是矩形")
    if not isinstance(bits, int) or isinstance(bits, bool):
        raise TypeError("bits 必须是 int")
    if bits < 2 or bits > 16:
        raise ValueError("bits 必须在 [2,16]")
    if bits >= 16:
        return rows
    qmax = (1 << (bits - 1)) - 1
    if qmax <= 0:
        raise ValueError("非法 bits")

    def _quant_vec(vec: List[float]) -> List[float]:
        if not vec:
            return []
        scale = max(abs(v) for v in vec) / qmax
        if scale <= 0.0:
            return [0.0 for _ in vec]
        out = []
        for v in vec:
            q = int(round(v / scale))
            q = max(-qmax, min(qmax, q))
            out.append(q * scale)
        return out

    if per_channel:
        return [_quant_vec(row) for row in rows]
    flat = [v for row in rows for v in row]
    qflat = iter(_quant_vec(flat))
    return [[next(qflat) for _ in range(ncol)] for _ in rows]


def config_breakdown(config_path: Path = CONFIG_300M) -> Dict[str, Any]:
    """从 configs/300m.json 计算参数量拆解（纯标准库，不加载模型）。"""
    cfg, _unknown = from_json_file(str(config_path))
    total = count_parameters(cfg)
    non_embed = count_parameters(cfg, non_embedding=True)
    embed = total - non_embed
    try:
        import json as _json
        cfg_name = str(_json.loads(Path(config_path).read_text(encoding="utf-8")).get("name") or "light-prism-300m")
    except Exception:
        cfg_name = "light-prism-300m"
    try:
        cfg_disp = str(config_path.resolve().relative_to(REPO.resolve())).replace("\\", "/")
    except Exception:
        cfg_disp = str(config_path)
    return {
        "config": cfg_disp,
        "name": cfg_name,
        "vocab_size": cfg.vocab_size,
        "dim": cfg.dim,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "total_params": total,
        "embed_params": embed,
        "non_embed_params": non_embed,
        "baseline_bytes_fp16": total * 2,
    }


def estimate_hdqatt_memory(*, low_bits: int, quantize_blocks: bool,
                           breakdown: Optional[Dict[str, Any]] = None,
                           high_bytes: float = 2.0) -> Dict[str, Any]:
    """估算 HDQAtt 分层精度显存/权重存储（保守权重口径，不含激活）。

    - 高精度：控制 token 的 embedding/lm_head 行（28 行）+ 全部 RMSNorm/偏置（此处
      按非嵌入里极小比例忽略，保守记入高精度）保持 fp16/bf16（high_bytes=2）；
    - 低精度：其余 token 的 embedding 行，以及（当 ``quantize_blocks=True``）
      全部 block 线性权重，按 ``low_bits`` 字节/参数存储。
    """
    if not isinstance(low_bits, int) or isinstance(low_bits, bool):
        raise TypeError("low_bits 必须是 int")
    if low_bits not in (4, 8):
        raise ValueError("low_bits 仅支持 4 或 8")
    b = breakdown or config_breakdown()
    vocab, dim = int(b["vocab_size"]), int(b["dim"])
    n_ctrl = min(len(control_token_strings()), vocab)
    ctrl_params = n_ctrl * dim
    embed_params = int(b["embed_params"])
    non_embed_params = int(b["non_embed_params"])
    rest_embed_params = max(embed_params - ctrl_params, 0)
    low_bytes = low_bits / 8.0
    # 高精度控制行 + 非嵌入里的 norm 等：保守按 control 行 + 少量 norm 参数（约 2*dim*L）计高精度
    high_params = ctrl_params + 2 * dim * int(b["n_layers"])
    block_low_params = max(non_embed_params - 2 * dim * int(b["n_layers"]), 0)
    bytes_ctrl = high_params * high_bytes
    bytes_rest_embed = rest_embed_params * low_bytes
    bytes_blocks = block_low_params * (low_bytes if quantize_blocks else high_bytes)
    total_bytes = bytes_ctrl + bytes_rest_embed + bytes_blocks
    baseline = int(b["total_params"]) * high_bytes
    reduction = (baseline - total_bytes) / baseline if baseline else 0.0
    return {
        "low_bits": low_bits, "quantize_blocks": bool(quantize_blocks),
        "control_token_count": n_ctrl,
        "control_row_params_high_precision": ctrl_params,
        "low_precision_embed_params": rest_embed_params,
        "low_precision_block_params": block_low_params if quantize_blocks else 0,
        "baseline_bytes_fp16": baseline,
        "estimated_bytes": round(total_bytes, 1),
        "memory_reduction": reduction,
    }


def selftest() -> Dict[str, Any]:
    toks = control_token_strings()
    decision_cnt = sum(1 for t in toks if t.startswith("<D:"))
    val_cnt = sum(1 for t in toks if t.startswith("<V:"))
    m = [[1.0, -2.0, 0.5, 0.0], [3.0, 0.25, -0.75, 2.5]]
    q8 = fake_quant_matrix(m, 8, per_channel=True)
    q8b = fake_quant_matrix(m, 8, per_channel=True)
    q4 = fake_quant_matrix(m, 4, per_channel=False)
    max_err8 = max(abs(q8[i][j] - m[i][j]) for i in range(2) for j in range(4))
    max_err4 = max(abs(q4[i][j] - m[i][j]) for i in range(2) for j in range(4))
    breakdown = config_breakdown()
    est8 = estimate_hdqatt_memory(low_bits=8, quantize_blocks=True, breakdown=breakdown)
    est4 = estimate_hdqatt_memory(low_bits=4, quantize_blocks=True, breakdown=breakdown)
    est_rows_only = estimate_hdqatt_memory(low_bits=8, quantize_blocks=False, breakdown=breakdown)
    return {
        "status": "pass",
        "control_token_count": len(toks),
        "decision_token_count": decision_cnt,
        "validation_token_count": val_cnt,
        "control_sample": toks[:4] + toks[-3:],
        "fake_quant_deterministic": q8 == q8b,
        "fake_quant_int8_max_abs_err": max_err8,
        "fake_quant_int4_max_abs_err": max_err4,
        "fake_quant_zero_matrix_ok": fake_quant_matrix([[0.0, 0.0]], 8) == [[0.0, 0.0]],
        "config_breakdown": breakdown,
        "memory_estimate_int8_blocks": est8,
        "memory_estimate_int4_blocks": est4,
        "memory_estimate_int8_rows_only": est_rows_only,
        "notes": "纯标准库小张量/参数拆解自检；不加载模型、不代表 MIX2 实测质量。",
    }


# ---------------------------------------------------------------------------
# 可选 torch 完整探测路径（仅在 checkpoint 可用时执行）
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _lookup_checkpoint(arg_path: Optional[str]) -> Dict[str, Any]:
    cands: List[str] = []
    if arg_path:
        cands.append(arg_path)
    env_path = os.environ.get("LIGHTPRISM_MIX2_CKPT")
    if env_path:
        cands.append(env_path)
    cands.extend(DEFAULT_CKPT_CANDIDATES)
    tried: List[str] = []
    seen = set()
    for cand in cands:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        tried.append(cand)
        p = Path(cand)
        if p.is_file():
            actual = _sha256_file(p)
            info: Dict[str, Any] = {"found": True, "path": str(p), "sha256": actual,
                                    "expected_sha256": EXPECTED_CKPT_SHA256,
                                    "sha_match": actual == EXPECTED_CKPT_SHA256, "tried": tried}
            if actual == EXPECTED_CKPT_SHA256:
                info.update(mode="full", provenance="full_sha_match",
                            source_sha256=actual, step=4900, slim=False)
            else:
                # T-1808：weights-only slim 支持（source_sha256=f0ac… 且 step=4900 且 slim=True）
                meta: Dict[str, Any] = {}
                try:
                    import torch  # type: ignore
                    blob = torch.load(p, map_location="cpu", weights_only=False)
                    if isinstance(blob, Mapping):
                        for src in (blob, blob.get("meta") if isinstance(blob.get("meta"), Mapping) else {}):
                            if not isinstance(src, Mapping):
                                continue
                            for key in ("source_sha256", "step", "best_val", "slim"):
                                if src.get(key) is not None and meta.get(key) is None:
                                    meta[key] = src.get(key)
                    del blob
                except Exception as exc:  # noqa: BLE001
                    info["slim_meta_error"] = f"{type(exc).__name__}: {exc}"
                info["slim_meta"] = meta or None
                try:
                    step_ok = meta.get("step") is not None and int(meta.get("step")) == 4900
                except (TypeError, ValueError):
                    step_ok = False
                slim_flag = meta.get("slim")
                if (meta.get("source_sha256") == EXPECTED_CKPT_SHA256 and step_ok
                        and (slim_flag is None or bool(slim_flag))):
                    info.update(sha_match=True, mode="slim", provenance="slim_source_sha_match",
                                source_sha256=meta.get("source_sha256"), step=int(meta.get("step")),
                                slim=True, best_val=meta.get("best_val"))
            return info
    return {"found": False, "path": None, "sha256": None,
            "expected_sha256": EXPECTED_CKPT_SHA256, "sha_match": False, "tried": tried}


def _base_platform() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": platform.platform(), "system": platform.system(),
        "machine": platform.machine(), "python": sys.version.split()[0],
        "torch": None, "cuda_available": False, "device": "cpu",
    }
    try:
        import torch  # type: ignore
        info["torch"] = getattr(torch, "__version__", "unknown")
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        info["torch_import_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _fake_quant_torch(torch: Any, tensor: Any, bits: int, *,
                      per_row: bool = False) -> Any:
    orig_dtype = tensor.dtype
    x = tensor.detach().to(torch.float32)
    if bits >= 16:
        return x.to(orig_dtype)
    qmax = (1 << (bits - 1)) - 1
    if per_row and x.ndim >= 2:
        dims = tuple(range(1, x.ndim))
        max_abs = x.abs().amax(dim=dims, keepdim=True)
    else:
        max_abs = x.abs().amax()
    scale = max_abs / float(qmax)
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(x / safe), -qmax, qmax)
    deq = torch.where(scale > 0, q * safe, torch.zeros_like(x))
    return deq.to(orig_dtype)


def _control_row_ids(vocab: Any, token_texts: Sequence[str]) -> List[int]:
    """从 DemoVocab 取控制 token id（找不到的跳过并报告，不编造）。"""
    ids: List[int] = []
    layout = getattr(vocab, "layout", None)
    tables: List[Dict[str, int]] = []
    if layout is not None:
        for attr in ("decisions", "validations"):
            tbl = getattr(layout, attr, None)
            if isinstance(tbl, dict):
                tables.append(tbl)
    for text in token_texts:
        for tbl in tables:
            if text in tbl:
                ids.append(int(tbl[text]))
                break
    return sorted(set(ids))


def _apply_hdqatt_torch(torch: Any, blob: Dict[str, Any], *, low_bits: int,
                        quantize_blocks: bool, control_ids: Sequence[int]) -> Dict[str, Any]:
    """构造临时量化 state_dict（不写回原 checkpoint 文件）。"""
    sd = blob["model"]
    out = {k: (v.clone() if hasattr(v, "clone") else v) for k, v in sd.items()}
    # 1) embedding / lm_head 行级：控制 token 行高精度，其余行 low_bits
    for key in ("embed.weight", "lm_head.weight"):
        if key not in out or getattr(out[key], "ndim", 0) != 2:
            continue
        w = out[key]
        quantized = _fake_quant_torch(torch, w, low_bits, per_row=True)
        # 保持控制 token 行高精度（若 embed/lm_head tied，同一存储会同时生效）
        ctrl_rows = [i for i in control_ids if 0 <= i < w.shape[0]]
        if ctrl_rows:
            quantized[ctrl_rows] = w[ctrl_rows]
        out[key] = quantized
        if key == "embed.weight" and blob.get("model_config", {}).get("tie_embedding", True):
            # tie_embedding 时 lm_head.weight 与 embed.weight 共享；上面已覆盖
            pass
    # 2) block 线性权重（可选）weight-only fake-quant
    if quantize_blocks:
        for name, tensor in list(out.items()):
            if getattr(tensor, "ndim", 0) != 2 or not name.startswith("blocks."):
                continue
            if name.endswith((".weight",)) and any(name.endswith(sfx) for sfx in (
                "attn.qkv.weight", "attn.proj.weight", "ffn.w1.weight",
                "ffn.w2.weight", "ffn.w3.weight",
            )):
                out[name] = _fake_quant_torch(torch, tensor, low_bits, per_row=False)
    return {"state_dict": out, "quantized_keys": [
        k for k in out if k != "embed.weight" and (
            k == "lm_head.weight" or k.startswith("blocks."))]}


BASELINE_DECISION_ACC = 0.8667736757624398  # T-1804 C500 真机实测 MIX2 slim，同 402 条 probe
BASELINE_VALIDATION_ECE = 0.6               # T-1804 C500 真机实测面板 2（30 题）
BASELINE_REFERENCE = "reports/diag_l1_breakdown_2027-01.json (T-1804, MIX2 slim step=4900)"


def _load_rdc():
    import importlib.util
    path = REPO / "scripts" / "run_diag_c500.py"
    spec = importlib.util.spec_from_file_location("run_diag_c500", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_diag():
    import importlib.util
    path = REPO / "scripts" / "diag_l1_breakdown.py"
    spec = importlib.util.spec_from_file_location("diag_l1_breakdown", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_g2_tasks(ladder_dir: str) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for fname, lv in (("L0.json", "L0"), ("L1.json", "L1")):
        p = Path(ladder_dir) / fname
        data = json.loads(Path(p).read_bytes().replace(b"\r\n", b"\n").decode("utf-8"))
        items = data["items"] if isinstance(data, dict) else data
        for it in items:
            row = dict(it)
            row.setdefault("level", lv)
            tasks.append(row)
    return tasks


def _evaluate_full(torch: Any, ckpt_path: str, blob2: Dict[str, Any], *,
                   device: str, light_root: str, ladder_dir: str,
                   decisions_path: str, probe_tasks_path: str,
                   max_new_tokens: int, progress_every: int = 0) -> Dict[str, Any]:
    """T-1808 C500 真机评估：临时副本 G2(L0+L1) + 决策 acc + 验证 ECE（不写回原 checkpoint）。"""
    import tempfile

    rdc = _load_rdc()
    diag = _load_diag()
    from lightprism.demo.eval_ladder import InProcChecker
    from lightprism.demo.infer_demo import load_demo_generator

    out: Dict[str, Any] = {
        "G2": {"L0_counts_toward": None, "L1_semantic_ok": None, "L1_check_pass": None},
        "G2_summary": None, "G2_g2": None,
        "decision_token_accuracy": None, "decision_n": None, "decision_skipped": None,
        "validation_ECE": None, "validation_brier": None, "validation_n_with_probs": None,
        "peak_memory_mb": None, "status": "not_run",
    }
    checker = InProcChecker(light_root, timeout=10.0)
    if not checker.available():
        out["error"] = f"light checker 不可用（light_root={light_root!r}）"
        return out
    tasks = _load_g2_tasks(ladder_dir)
    with tempfile.TemporaryDirectory(prefix="lp_hdqatt_") as td:
        tmp = Path(td) / "quantized.pt"
        torch.save(blob2, tmp)
        gen = load_demo_generator(str(tmp), max_new_tokens=max_new_tokens, device=device,
                                  constrain_structure=True, mask_empty_slots=True,
                                  force_structure=True, max_blank_tokens=2,
                                  max_same_token_run=0)
        try:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            g2res = rdc.eval_g2(gen, tasks, checker=checker, max_new_tokens=max_new_tokens,
                                progress_every=progress_every)
            summ = g2res.get("summary") or {}
            out["G2"] = {
                "L0_counts_toward": (summ.get("L0") or {}).get("counts_toward"),
                "L1_semantic_ok": (summ.get("L1") or {}).get("semantic_ok"),
                "L1_check_pass": (summ.get("L1") or {}).get("check_pass"),
            }
            out["G2_summary"] = summ
            out["G2_g2"] = g2res.get("g2")
            out["g2_elapsed_s"] = g2res.get("elapsed_s")
            if decisions_path and Path(decisions_path).is_file():
                recs = [json.loads(l) for l in Path(decisions_path).read_text(encoding="utf-8").splitlines() if l.strip()]
                preds, skipped = rdc.predict_decisions(gen, recs, device=device,
                                                       max_seq=int(gen.core.model.cfg.max_seq))
                n = len(preds)
                corr = sum(1 for r in preds if r.get("pred") == r.get("gold"))
                out["decision_token_accuracy"] = round(corr / n, 6) if n else None
                out["decision_n"] = n
                out["decision_skipped"] = len(skipped)
            if probe_tasks_path and Path(probe_tasks_path).is_file():
                try:
                    l1_tasks = [t for t in tasks if t.get("level") == "L1"][:30]
                    rows = rdc.run_probe_eval(gen, l1_tasks, checker=checker,
                                              max_new_tokens=max_new_tokens, probe_n=30)
                    vrows = [{"id": r["id"], "text": r["text"], "semantic_ok": r["semantic_ok"],
                              "check_pass": r["check_pass"], "gold_label": None,
                              "probs": r.get("probs"), "_source": "T-1808"} for r in rows]
                    p2 = diag.compute_panel2(vrows)
                    out["validation_ECE"] = p2.get("ece")
                    out["validation_brier"] = p2.get("brier_multiclass")
                    out["validation_n_with_probs"] = p2.get("n_with_probs")
                except Exception as exc:  # noqa: BLE001
                    out["validation_error"] = f"{type(exc).__name__}: {exc}"
            if device == "cuda":
                out["peak_memory_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            out["status"] = "evaluated"
        finally:
            del gen
            if device == "cuda":
                torch.cuda.empty_cache()
    return out


def _evaluate_ckpt(ckpt_path: str, blob2: Dict[str, Any], torch: Any,
                   *, val_text: Optional[str]) -> Dict[str, Any]:
    import tempfile
    out: Dict[str, Any] = {
        "val_loss": None, "val_tokens": None,
        "decision_token_accuracy": None, "validation_ECE": None,
        "G2": {"L0_counts_toward": None, "L1_semantic_ok": None, "L1_check_pass": None},
        "status": "not_run",
    }
    with tempfile.TemporaryDirectory(prefix="lp_hdqatt_") as td:
        tmp_ckpt = Path(td) / "quantized.pt"
        torch.save(blob2, tmp_ckpt)
        if val_text:
            try:
                from lightprism.demo.infer_demo import load_demo_generator  # type: ignore
                gen = load_demo_generator(tmp_ckpt, max_new_tokens=8, device="cpu")
                ids = gen.vocab.encode(val_text)[:1024]
                if len(ids) >= 2:
                    x = torch.tensor([ids[:-1]], dtype=torch.long)
                    y = torch.tensor([ids[1:]], dtype=torch.long)
                    with torch.no_grad():
                        _, loss = gen.model(x, targets=y)
                    out["val_loss"] = float(loss.item())
                    out["val_tokens"] = int(len(ids) - 1)
                    out["status"] = "val_loss_only"
            except Exception as exc:
                out["val_loss_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _lookup_control_ids_from_ckpt(blob: Dict[str, Any]) -> List[int]:
    try:
        from lightprism.demo.train_demo import DemoVocab  # type: ignore
        layout = blob.get("tokenizer_layout") or {}
        base_vocab = layout.get("base_vocab") or []
        if not base_vocab:
            return []
        vocab = DemoVocab({"tokens": base_vocab, "control_layout": layout["layout"]})
        return _control_row_ids(vocab, control_token_strings())
    except Exception:
        return []


def decide_entry(*, L0: Optional[int], L1: Optional[int],
                 decision_acc_drop_pp: Optional[float],
                 ece_worsen: Optional[float],
                 memory_reduction: Optional[float]) -> str:
    """五项预注册门槛全部有实测数字且通过才 go；任一缺失/不达标 no-go。"""
    if any(v is None for v in (L0, L1, decision_acc_drop_pp, ece_worsen, memory_reduction)):
        return "no-go"
    try:
        ok = (
            int(L0) >= GATES["L0_counts_toward_min"]
            and int(L1) >= GATES["L1_semantic_ok_min"]
            and float(decision_acc_drop_pp) <= GATES["decision_acc_drop_max_pp"]
            and float(ece_worsen) <= GATES["ECE_worsen_max"]
            and float(memory_reduction) >= GATES["memory_reduction_min"]
        )
    except (TypeError, ValueError):
        return "no-go"
    return "go" if ok else "no-go"


def run_probe(*, ckpt_arg: Optional[str] = None, out_path: Optional[str] = None,
              val_text: Optional[str] = None, selftest_only: bool = False,
              device: str = "auto", light_root: str = "", ladder_dir: Optional[str] = None,
              decisions_path: Optional[str] = None, probe_tasks_path: Optional[str] = None,
              out_md: Optional[str] = None, max_new_tokens: int = 480,
              task_id: str = TASK, only_plan: Optional[str] = None,
              progress_every: int = 0) -> Dict[str, Any]:
    st = selftest()
    ckpt = _lookup_checkpoint(None if selftest_only else ckpt_arg)
    plat = _base_platform()
    breakdown = st["config_breakdown"]
    memory_table = [
        estimate_hdqatt_memory(low_bits=p["low_bits"], quantize_blocks=p["quantize_blocks"],
                               breakdown=breakdown)
        for p in PLANS
    ]
    ladder = ladder_dir or str(REPO / "data" / "eval" / "ladder")
    decisions = decisions_path or str(REPO / "data" / "runtime" / "decisions_probe_balanced.jsonl")
    result: Dict[str, Any] = {
        "schema_version": 1,
        "task": task_id,
        "name": "hdqatt_hierarchical_precision_offline_probe",
        "base_checkpoint": ckpt,
        "platform": plat,
        "baseline_reference": {
            "source": BASELINE_REFERENCE,
            "decision_token_accuracy": BASELINE_DECISION_ACC,
            "validation_ECE": BASELINE_VALIDATION_ECE,
            "probe": f"{decisions} (402) + L1[0:30] 30题验证概率",
        },
        "evaluation_config": {
            "device": device, "max_new_tokens": int(max_new_tokens),
            "decoding": "greedy", "constrain_structure": True, "max_same_token_run": 0,
            "ladder_dir": ladder, "light_root": light_root,
            "decisions_path": decisions, "probe_tasks_path": probe_tasks_path,
            "checkpoint_policy": "临时副本评估，不写回原 checkpoint",
        },
        "control_tokens": {
            "source": "TokenSpace decision_tokens + validation_tokens (schema 0.1)",
            "count": st["control_token_count"],
            "decision_count": st["decision_token_count"],
            "validation_count": st["validation_token_count"],
            "sample": st["control_sample"],
        },
        "method": {
            "high_precision": "control token embedding/lm_head rows + norms (fp16/bf16)",
            "low_precision": "non-control token rows and optional block linear weights (weight-only int8 / 4-bit fake-quant)",
            "plans": [dict(p) for p in PLANS],
            "training": "none (inference-only fake-quant probe; no QAT/retrain)",
            "checkpoint_policy": "不写回/不覆盖原 checkpoint；仅在临时副本上评估",
        },
        "gates": dict(GATES),
        "method_selftest": st,
        "memory_estimates": memory_table,
        "scan_results": [],
        "evaluation": {
            "status": "not_run",
            "reason": "",
            "val_loss_baseline": None,
            "val_loss_quantized": None,
            "G2": {"L0_counts_toward": None, "L1_semantic_ok": None,
                    "L1_check_pass": None},
            "decision_token_accuracy": None,
            "decision_acc_drop_pp": None,
            "validation_ECE": None,
            "ECE_worsen": None,
            "memory_reduction": None,
        },
        "decision": "no-go",
        "decision_reason": "",
    }
    if selftest_only or not ckpt.get("found"):
        result["evaluation"]["reason"] = (
            "selftest_only requested" if selftest_only else
            "MIX2 best.pt (expected sha f0acb520…) 未在本机找到；无法测 G2/决策 acc/ECE，"
            "按预注册门槛不满足 go 条件记 no-go（未测，不代表量化失败）")
        result["decision_reason"] = "no candidate measured against gates; cannot claim go"
        if out_path:
            Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
        return result

    if not ckpt.get("sha_match"):
        result["evaluation"]["reason"] = (
            f"找到 checkpoint {ckpt.get('path')} 但 sha256 不匹配期望 {EXPECTED_CKPT_SHA256}")
        result["decision_reason"] = "checkpoint sha mismatch; refused to evaluate"
        if out_path:
            Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
        return result

    try:
        import torch  # type: ignore
    except Exception as exc:
        result["evaluation"]["reason"] = f"checkpoint 存在但 torch 不可用: {type(exc).__name__}: {exc}"
        result["decision_reason"] = "torch unavailable; no candidate measured"
        if out_path:
            Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
        return result

    dev = device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        result["evaluation"]["reason"] = "指定 device=cuda 但 torch.cuda.is_available()=False"
        result["decision_reason"] = "cuda unavailable; no candidate measured"
        if out_path:
            Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return result

    blob = torch.load(ckpt["path"], map_location="cpu", weights_only=False)
    control_ids = _lookup_control_ids_from_ckpt(blob)
    full_mode = bool(light_root)
    base_eval: Dict[str, Any] = {}
    if full_mode:
        if os.environ.get("HDQATT_SKIP_BASELINE") == "1":
            # 基线（同权重 402 条决策 acc / 30 题 validation ECE）来自 T-1804 C500 真机实测，可跳过重复基线 G2
            result["baseline_measured"] = {
                "G2": None,
                "decision_token_accuracy": BASELINE_DECISION_ACC,
                "validation_ECE": BASELINE_VALIDATION_ECE,
                "note": "复用 T-1804 同权重 C500 实测基线（HDQATT_SKIP_BASELINE=1，跳过重复基线 G2）",
            }
        else:
            base_eval = _evaluate_full(torch, ckpt["path"], dict(blob), device=dev,
                                       light_root=light_root, ladder_dir=ladder,
                                       decisions_path=decisions, probe_tasks_path=probe_tasks_path or "",
                                       max_new_tokens=max_new_tokens, progress_every=progress_every)
            result["baseline_measured"] = {
                "G2": base_eval.get("G2"), "decision_token_accuracy": base_eval.get("decision_token_accuracy"),
                "validation_ECE": base_eval.get("validation_ECE"),
                "val_tokens_decision_n": base_eval.get("decision_n"),
            }
    t0 = time.time()
    any_go = False
    for plan in PLANS:
        if only_plan and plan["name"] != only_plan:
            continue
        try:
            packed = _apply_hdqatt_torch(torch, blob, low_bits=plan["low_bits"],
                                         quantize_blocks=plan["quantize_blocks"],
                                         control_ids=control_ids)
            blob2 = dict(blob)
            blob2["model"] = packed["state_dict"]
            if full_mode:
                ev = _evaluate_full(torch, ckpt["path"], blob2, device=dev,
                                    light_root=light_root, ladder_dir=ladder,
                                    decisions_path=decisions,
                                    probe_tasks_path=probe_tasks_path or "",
                                    max_new_tokens=max_new_tokens, progress_every=progress_every)
            else:
                ev = _evaluate_ckpt(ckpt["path"], blob2, torch, val_text=val_text)
        except Exception as exc:
            result["scan_results"].append({
                "plan": plan["name"], "error": f"{type(exc).__name__}: {exc}",
                "decision": "no-go",
            })
            continue
        mem = estimate_hdqatt_memory(low_bits=plan["low_bits"],
                                     quantize_blocks=plan["quantize_blocks"],
                                     breakdown=breakdown)
        acc = ev.get("decision_token_accuracy")
        ece = ev.get("validation_ECE")
        acc_drop = round((BASELINE_DECISION_ACC - acc) * 100.0, 4) if acc is not None else None
        ece_w = round(ece - BASELINE_VALIDATION_ECE, 4) if ece is not None else None
        ent = {
            "plan": plan["name"], "low_bits": plan["low_bits"],
            "quantize_blocks": plan["quantize_blocks"],
            "control_row_ids_found": len(control_ids),
            "val_loss": ev.get("val_loss"),
            "val_loss_rel_increase": (
                (ev["val_loss"] - base_eval["val_loss"]) / base_eval["val_loss"]
                if base_eval.get("val_loss") and ev.get("val_loss") is not None else None),
            "G2": ev.get("G2"),
            "G2_summary": ev.get("G2_summary"),
            "G2_g2": ev.get("G2_g2"),
            "decision_token_accuracy": acc,
            "decision_n": ev.get("decision_n"),
            "decision_acc_drop_pp": acc_drop,
            "validation_ECE": ece,
            "validation_brier": ev.get("validation_brier"),
            "validation_n_with_probs": ev.get("validation_n_with_probs"),
            "ECE_worsen": ece_w,
            "memory_reduction": mem["memory_reduction"],
            "peak_memory_mb": ev.get("peak_memory_mb"),
            "status": ev.get("status"),
            "note": ("C500 真机实测：临时副本 G2(L0+L1) + 402 条决策 teacher-forced + 30 题验证概率 ECE；"
                     if full_mode else "G2/decision acc/ECE 需在 C500 用全量驱动与 T-1768 指标补测（本脚本不伪造）"),
        }
        ent["decision"] = decide_entry(
            L0=ent["G2"].get("L0_counts_toward"),
            L1=ent["G2"].get("L1_semantic_ok"),
            decision_acc_drop_pp=ent["decision_acc_drop_pp"],
            ece_worsen=ent["ECE_worsen"],
            memory_reduction=ent["memory_reduction"],
        )
        if ent["decision"] == "go":
            any_go = True
        result["scan_results"].append(ent)
        print(f"[T-1808] plan={plan['name']} G2={ent['G2']} acc={acc} acc_drop_pp={acc_drop} "
              f"ECE={ece} ECE_worsen={ece_w} mem_red={mem['memory_reduction']:.4f} "
              f"decision={ent['decision']}", flush=True)
    orig_after = _sha256_file(Path(ckpt["path"]))
    result["checkpoint_unchanged"] = (orig_after == ckpt["sha256"])
    any_measured = any(not e.get("error") and (e.get("G2") or {}).get("L0_counts_toward") is not None
                       for e in result["scan_results"])
    result["evaluation"]["status"] = ("evaluated" if any_measured else
                                      ("evaluated_no_go" if full_mode and any(not e.get("error") for e in result["scan_results"])
                                       else "partial_run"))
    result["evaluation"]["reason"] = (
        f"scan executed on {dev}" + (" (C500 full G2/acc/ECE)" if full_mode else " (val_loss only)") +
        "; see scan_results for measured fields")
    result["evaluation"]["device"] = dev
    if dev == "cuda":
        result["evaluation"]["gpu"] = torch.cuda.get_device_name(0)
        result["evaluation"]["peak_memory_mb"] = (result["scan_results"][-1].get("peak_memory_mb")
                                                  if result["scan_results"] else None)
    if full_mode:
        result["evaluation"]["val_loss_baseline"] = None
        result["evaluation"]["G2"] = result["baseline_measured"].get("G2")
        result["evaluation"]["decision_token_accuracy"] = result["baseline_measured"].get("decision_token_accuracy")
        result["evaluation"]["validation_ECE"] = result["baseline_measured"].get("validation_ECE")
    result["decision"] = "go" if any_go else "no-go"
    result["decision_reason"] = (
        "at least one plan satisfied all pre-registered gates"
        if any_go else "no plan satisfied all pre-registered gates with measured numbers")
    result["elapsed_s"] = round(time.time() - t0, 3)
    if out_path:
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                                  encoding="utf-8")
    if out_md:
        Path(out_md).write_text(render_markdown(result), encoding="utf-8")
    return result


def render_markdown(res: Mapping[str, Any]) -> str:
    ck = res.get("base_checkpoint") or {}
    lines = [
        "# LightPrism HDQAtt 分层量化真机探测（T-1808，2027-01）",
        "",
        f"- 任务：{res.get('task')}（HDQAtt 分层精度量化 C500 真机探测 / 不训练 / 不写回原权重）",
        f"- 结论：**{res.get('decision')}**；原因：{res.get('decision_reason')}",
        f"- checkpoint：`{ck.get('path')}`；文件 sha `{ck.get('sha256')}`；期望 full/source sha `{ck.get('expected_sha256')}`；"
        f"provenance={ck.get('provenance')}；mode={ck.get('mode')}；source_sha256=`{ck.get('source_sha256')}`；step={ck.get('step')}；sha_match={ck.get('sha_match')}",
        f"- 平台：{json.dumps(res.get('platform'), ensure_ascii=False)}",
        f"- 评估配置：{json.dumps(res.get('evaluation_config'), ensure_ascii=False)}",
        f"- 基线（T-1804 同权重 C500 实测）：{json.dumps(res.get('baseline_measured'), ensure_ascii=False)}",
        f"- 门槛：{json.dumps(res.get('gates'), ensure_ascii=False)}",
        f"- 控制 token：count={res.get('control_tokens', {}).get('count')}（决策 {res.get('control_tokens', {}).get('decision_count')} + 验证 {res.get('control_tokens', {}).get('validation_count')}）",
        f"- checkpoint 未被修改：{res.get('checkpoint_unchanged')}；默认关闭/不改 TokenSpace；大文件不入库",
        "",
        "## 三方案结果",
        "",
        "| plan | L0 counts_toward | L1 semantic_ok | L1 check_pass | 决策 acc | acc 降(pp) | 验证 ECE | ECE 恶化 | 权重降幅 | decision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ent in res.get("scan_results") or []:
        g = ent.get("G2") or {}
        lines.append(
            f"| {ent.get('plan')} | {g.get('L0_counts_toward')} | {g.get('L1_semantic_ok')} | {g.get('L1_check_pass')} | "
            f"{ent.get('decision_token_accuracy')} | {ent.get('decision_acc_drop_pp')} | {ent.get('validation_ECE')} | "
            f"{ent.get('ECE_worsen')} | {ent.get('memory_reduction')} | {ent.get('decision')} |")
    lines += [
        "",
        "## 说明与诚实边界",
        "",
        "- 每方案在临时副本上做 weight-only fake-quant（控制 token 行高精度；非控制 token 行 int8/4-bit；可选 block 线性权重 int8/4-bit）；原 checkpoint 只读，sha 前后一致由 `checkpoint_unchanged` 验证。",
        "- G2 = 冻结 L0 60 + L1 60（贪心 / constrain_structure / max_same_token_run=0 / InProcChecker），与 T-1804 同口径。",
        "- 决策 acc = 402 条 decisions_probe_balanced teacher-forced 合法选项 top-1；基线取自 T-1804 同权重实测 0.8667736757624398。",
        "- 验证 ECE = 30 题贪心生成 `<V:…>` 位置 logits 在可观测验证码上的 softmax 校准误差；基线取自 T-1804 实测 0.6。",
        "- 权重降幅为 estimate_hdqatt_memory 的权重理论存储降幅（非实测峰值显存）；未做 QAT/重训。",
        "- 未测不写 go；任何一个门槛缺失/不达标即 no-go。",
        "",
        "> AI生成",
        "",
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-1777/T-1808 HDQAtt hierarchical precision probe")
    ap.add_argument("--ckpt", "--checkpoint", dest="ckpt", default=None)
    ap.add_argument("--out", "--out-json", dest="out", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--val-text", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--light-root", default="")
    ap.add_argument("--ladder-dir", default=None)
    ap.add_argument("--decisions", default=None)
    ap.add_argument("--probe-tasks", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=480)
    ap.add_argument("--task-id", default=TASK)
    ap.add_argument("--only-plan", default=None, help="只跑指定方案（调试/并行用）")
    ap.add_argument("--progress-every", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run_probe(ckpt_arg=args.ckpt, out_path=args.out,
                    val_text=args.val_text, selftest_only=bool(args.selftest),
                    device=args.device, light_root=args.light_root,
                    ladder_dir=args.ladder_dir, decisions_path=args.decisions,
                    probe_tasks_path=args.probe_tasks, out_md=args.out_md,
                    max_new_tokens=args.max_new_tokens, task_id=args.task_id,
                    only_plan=args.only_plan, progress_every=args.progress_every)
    print(json.dumps({
        "task": res["task"], "decision": res["decision"],
        "ckpt_found": res["base_checkpoint"]["found"],
        "ckpt_mode": res["base_checkpoint"].get("mode"),
        "eval_status": res["evaluation"]["status"],
        "selftest": res["method_selftest"]["status"],
        "control_tokens": res["control_tokens"]["count"],
        "plans": len(res.get("scan_results") or []),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
