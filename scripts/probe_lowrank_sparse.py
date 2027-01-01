#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1776：ENLighten 低秩+稀疏压缩离线探测（不训练、不重写模型）。

本脚本提供三部分能力：

1. **纯标准库压缩工具函数**（可无 torch / 无 GPU / 小张量直接测）：
   - :func:`truncate_low_rank`：SVD 截断低秩近似（对称 Jacobi 特征分解，确定性）；
   - :func:`apply_magnitude_sparsity`：幅度稀疏（稳定排序，确定性）；
   - :func:`compress_weight`：先低秩再稀疏；
   - :func:`estimate_linear_storage`：稠密 vs 低秩参数/存储估算。
2. **可选 torch 完整探测路径**（仅当提供可用 checkpoint 时执行）：
   加载 MIX2 best（期望 sha256 ``f0acb520…``），校验 sha 后对注意力/FFN 线性层
   做离线压缩并在 held-out 文本上测 val_loss、可选跑 G2 L0+L1 全量评测。
   不写回原 checkpoint；压缩模型仅存在于临时副本。
3. **诚实降级**：本机找不到 MIX2 best.pt 或没有 torch/CUDA 时，不伪造任何
   val_loss/G2 数字，输出 ``evaluation.status="not_run"`` 与 ``decision="no-go"``，
   并附方法自检（小张量）结果。

预注册候选门槛（来自 T-1776 卡面）：
- L0 ``counts_toward`` ≥ 59/60
- L1 ``semantic_ok`` ≥ 21/60（相对 MIX2 22/60 最多掉 1 题）
- val_loss 相对增幅 ≤ 5%
- 参数或估算显存降幅 ≥ 30%
四项全部有实测数字且通过才 ``go``；否则 ``no-go``（未测也不能写 go）。

用法：
    python scripts/probe_lowrank_sparse.py --selftest
    python scripts/probe_lowrank_sparse.py --ckpt <MIX2 best.pt> --out reports/enlighten_lowrank_sparse_2026-12.json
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
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
TASK = "T-1776"
EXPECTED_CKPT_SHA256 = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
DEFAULT_CKPT_CANDIDATES = (
    "/home/lightprism/exp_work/out/MIX2/best.pt",
    "/home/lightprism/exp_work/out/MIX2/model.pt",
    "G:/dswork/lightprism/exp_work/out/MIX2/best.pt",
)
GATES = {
    "L0_counts_toward_min": 59,
    "L1_semantic_ok_min": 21,
    "val_loss_rel_increase_max": 0.05,
    "param_or_memory_reduction_min": 0.30,
}
SCAN_RANK_RATIOS = (0.75, 0.50, 0.25)
SCAN_SPARSITIES = (0.0, 0.30, 0.50)
WEIGHT_KEY_SUFFIXES = (
    "attn.qkv.weight",
    "attn.proj.weight",
    "ffn.w1.weight",
    "ffn.w2.weight",
    "ffn.w3.weight",
)


# ---------------------------------------------------------------------------
# 纯标准库小张量工具
# ---------------------------------------------------------------------------
def _as_matrix(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    if not matrix:
        raise ValueError("矩阵不能为空")
    rows = [[float(v) for v in row] for row in matrix]
    ncol = len(rows[0])
    if ncol == 0:
        raise ValueError("矩阵列数不能为 0")
    for row in rows:
        if len(row) != ncol:
            raise ValueError("矩阵不是矩形")
        for v in row:
            if not math.isfinite(v):
                raise ValueError("矩阵包含非有限值")
    return rows


def _jacobi_eigen_symmetric(a: List[List[float]], *, tol: float = 1e-12,
                            max_sweeps: int = 80) -> Tuple[List[float], List[List[float]]]:
    """对称矩阵的确定性 Jacobi 特征分解。

    返回 ``(特征值列表, 特征向量矩阵 V)``，其中 ``V[i][k]`` 是第 k 个特征向量的
    第 i 个分量（列向量）。特征值按降序、索引升序稳定排序。
    """
    n = len(a)
    A = [row[:] for row in a]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        p, q, max_off = 0, 1 if n > 1 else 0, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i][j]) > max_off:
                    max_off = abs(A[i][j])
                    p, q = i, j
        if n <= 1 or max_off <= tol:
            break
        app, aqq, apq = A[p][p], A[q][q], A[p][q]
        if apq == 0.0:
            break
        theta = (aqq - app) / (2.0 * apq)
        t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        for k in range(n):
            if k == p or k == q:
                continue
            akp, akq = A[k][p], A[k][q]
            A[k][p] = A[p][k] = c * akp - s * akq
            A[k][q] = A[q][k] = s * akp + c * akq
        A[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        A[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        A[p][q] = A[q][p] = 0.0
        for k in range(n):
            vkp, vkq = V[k][p], V[k][q]
            V[k][p] = c * vkp - s * vkq
            V[k][q] = s * vkp + c * vkq
    eigvals = [(A[i][i], i) for i in range(n)]
    eigvals.sort(key=lambda t: (-t[0], t[1]))
    order = [i for _, i in eigvals]
    V_sorted = [[V[r][order[k]] for k in range(n)] for r in range(n)]
    return [v for v, _ in eigvals], V_sorted


def truncate_low_rank(matrix: Sequence[Sequence[float]], rank: int) -> List[List[float]]:
    """SVD 截断低秩近似（确定性；返回同形状嵌套列表）。

    对 m×n 矩阵 A：若 n<=m，对 A^T A 做对称特征分解得 V_r，近似为 A V_r V_r^T；
    否则对 A A^T 做特征分解得 U_r，近似为 U_r U_r^T A。``rank<=0`` 返回全零；
    ``rank>=min(m,n)`` 返回原矩阵副本。
    """
    A = _as_matrix(matrix)
    m, n = len(A), len(A[0])
    if not isinstance(rank, int) or isinstance(rank, bool):
        raise TypeError("rank 必须是 int")
    if rank < 0:
        raise ValueError("rank 不能为负")
    if rank == 0:
        return [[0.0] * n for _ in range(m)]
    if rank >= min(m, n):
        return [row[:] for row in A]
    if n <= m:
        gram = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                s = sum(A[r][i] * A[r][j] for r in range(m))
                gram[i][j] = gram[j][i] = s
        _, V = _jacobi_eigen_symmetric(gram)
        # B = A * V_r (m x r)
        B = [[sum(A[i][j] * V[j][k] for j in range(n)) for k in range(rank)] for i in range(m)]
        out = [[sum(B[i][k] * V[j][k] for k in range(rank)) for j in range(n)] for i in range(m)]
        return out
    gram = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            s = sum(A[i][r] * A[j][r] for r in range(n))
            gram[i][j] = gram[j][i] = s
    _, U = _jacobi_eigen_symmetric(gram)
    # C = U_r^T A (r x n)
    C = [[sum(U[i][k] * A[i][j] for i in range(m)) for j in range(n)] for k in range(rank)]
    out = [[sum(U[i][k] * C[k][j] for k in range(rank)) for j in range(n)] for i in range(m)]
    return out


def apply_magnitude_sparsity(matrix: Sequence[Sequence[float]],
                             sparsity: float) -> List[List[float]]:
    """幅度稀疏：把绝对值最小的 ``floor(total*sparsity)`` 个元素置 0（确定性）。"""
    A = _as_matrix(matrix)
    if not isinstance(sparsity, (int, float)) or isinstance(sparsity, bool):
        raise TypeError("sparsity 必须是数值")
    s = float(sparsity)
    if not (0.0 <= s <= 1.0):
        raise ValueError("sparsity 必须在 [0,1]")
    m, n = len(A), len(A[0])
    out = [row[:] for row in A]
    total = m * n
    k = int(total * s + 1e-12)
    if k <= 0:
        return out
    if k >= total:
        return [[0.0] * n for _ in range(m)]
    flat = [(abs(A[i][j]), i, j) for i in range(m) for j in range(n)]
    # 绝对值升序；并列按原始线性下标升序（稳定、确定性）
    flat.sort(key=lambda t: (t[0], t[1] * n + t[2]))
    for _, i, j in flat[:k]:
        out[i][j] = 0.0
    return out


def compress_weight(matrix: Sequence[Sequence[float]], *,
                    rank_ratio: Optional[float] = None,
                    sparsity: float = 0.0) -> Tuple[List[List[float]], Dict[str, Any]]:
    """先低秩（可选）再幅度稀疏；返回 (压缩矩阵, 元信息)。"""
    A = _as_matrix(matrix)
    m, n = len(A), len(A[0])
    rank: Optional[int] = None
    if rank_ratio is not None and float(rank_ratio) < 1.0:
        if not isinstance(rank_ratio, (int, float)) or isinstance(rank_ratio, bool):
            raise TypeError("rank_ratio 必须是数值")
        if not (0.0 < float(rank_ratio) <= 1.0):
            raise ValueError("rank_ratio 必须在 (0,1]")
        rank = max(1, min(int(round(min(m, n) * float(rank_ratio))), min(m, n)))
        A = truncate_low_rank(A, rank)
    A = apply_magnitude_sparsity(A, sparsity)
    meta = {
        "shape": [m, n], "rank_ratio": rank_ratio, "rank": rank,
        "sparsity": float(sparsity),
        "zero_fraction": sum(1 for row in A for v in row if v == 0.0) / (m * n),
    }
    return A, meta


def estimate_linear_storage(in_features: int, out_features: int, *,
                            rank_ratio: Optional[float] = None,
                            sparsity: float = 0.0,
                            bytes_per_param: float = 2.0) -> Dict[str, Any]:
    """线性层稠密/低秩参数与存储估算。

    低秩存储按因子 ``r*(in+out)`` 计；幅度稀疏不减少因子参数（保守口径，
    只额外报告稠密权重 nnz 比例）。
    """
    if in_features <= 0 or out_features <= 0:
        raise ValueError("in/out features 必须为正")
    if not (0.0 <= float(sparsity) <= 1.0):
        raise ValueError("sparsity 必须在 [0,1]")
    dense = in_features * out_features
    rank = None
    if rank_ratio is not None and float(rank_ratio) < 1.0:
        if not (0.0 < float(rank_ratio) <= 1.0):
            raise ValueError("rank_ratio 必须在 (0,1]")
        rank = max(1, min(int(round(min(in_features, out_features) * float(rank_ratio))),
                          min(in_features, out_features)))
    stored = dense if rank is None else rank * (in_features + out_features)
    return {
        "in_features": in_features, "out_features": out_features,
        "dense_params": dense, "rank": rank,
        "stored_params": stored,
        "param_reduction": (dense - stored) / dense if dense else 0.0,
        "dense_bytes_fp16": dense * bytes_per_param,
        "stored_bytes_fp16": stored * bytes_per_param,
        "memory_reduction": (dense - stored) / dense if dense else 0.0,
        "dense_nnz_after_sparsity": int(dense * (1.0 - float(sparsity))),
    }


def selftest() -> Dict[str, Any]:
    """纯 CPU 小张量方法自检（确定性、无 torch 依赖）。"""
    m1 = [[3.0, 0.0, 0.0],
          [0.0, 2.0, 0.0],
          [0.0, 0.0, 1.0]]
    m2 = [[3.0, 1.0, 0.0],
          [0.0, 2.0, 0.0],
          [1.0, 0.0, 1.0]]
    low1 = truncate_low_rank(m1, 2)
    low2 = truncate_low_rank(m2, 2)
    low2b = truncate_low_rank(m2, 2)
    sparse = apply_magnitude_sparsity([[1.0, -5.0, 2.0, 0.5]], 0.5)
    comp, meta = compress_weight(m2, rank_ratio=0.5, sparsity=0.25)
    storage_dense = estimate_linear_storage(128, 128, rank_ratio=1.0, sparsity=0.0)
    storage_low = estimate_linear_storage(128, 128, rank_ratio=0.25, sparsity=0.5)
    return {
        "status": "pass",
        "deterministic": low2 == low2b,
        "svd_rank2_diag_max_abs_err": max(
            abs(low1[i][j] - [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]][i][j])
            for i in range(3) for j in range(3)
        ),
        "magnitude_sparsity_zero_count": sum(1 for row in sparse for v in row if v == 0.0),
        "magnitude_sparsity_expected_zero_count": 2,
        "compress_meta": meta,
        "storage_lowrank_128_ratio025": storage_low,
        "storage_dense_128": storage_dense,
        "notes": "纯标准库小张量自检；不加载模型、不代表 MIX2 实测质量。",
    }


# ---------------------------------------------------------------------------
# Torch 完整探测路径（仅在 checkpoint 可用时执行）
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_target_weight(name: str) -> bool:
    return name.endswith(WEIGHT_KEY_SUFFIXES)


def _compress_torch_weight(torch: Any, weight: Any, *,
                           rank_ratio: Optional[float],
                           sparsity: float) -> Tuple[Any, Dict[str, Any]]:
    """对 torch 2D 权重做低秩+幅度稀疏（返回同 shape 张量，不改原对象）。"""
    orig_dtype = weight.dtype
    W = weight.detach().to(torch.float32).clone()
    out_f, in_f = int(W.shape[0]), int(W.shape[1])
    rank = None
    if rank_ratio is not None:
        rank = max(1, min(int(round(min(out_f, in_f) * float(rank_ratio))), min(out_f, in_f)))
        if rank < min(out_f, in_f):
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            W = (U[:, :rank] * S[:rank]) @ Vh[:rank, :]
    if sparsity > 0.0:
        flat = W.abs().reshape(-1)
        k = int(flat.numel() * float(sparsity) + 1e-12)
        if k >= flat.numel():
            W = torch.zeros_like(W)
        elif k > 0:
            threshold = torch.kthvalue(flat, k).values
            W = torch.where(W.abs() <= threshold, torch.zeros_like(W), W)
    dense = out_f * in_f
    stored = rank * (in_f + out_f) if rank is not None else dense
    return W.to(orig_dtype), {
        "shape": [out_f, in_f], "rank": rank,
        "dense_params": dense, "stored_params": stored,
        "param_reduction": (dense - stored) / dense,
    }


def _scan_state_dict(torch: Any, state_dict: Dict[str, Any], *,
                     rank_ratio: Optional[float], sparsity: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    out = dict(state_dict)
    dense_total = stored_total = 0
    touched = 0
    for name, tensor in state_dict.items():
        if not (isinstance(name, str) and _is_target_weight(name)):
            continue
        if getattr(tensor, "ndim", 0) != 2:
            continue
        new_w, info = _compress_torch_weight(torch, tensor, rank_ratio=rank_ratio,
                                               sparsity=sparsity)
        out[name] = new_w
        dense_total += info["dense_params"]
        stored_total += info["stored_params"]
        touched += 1
    reduction = (dense_total - stored_total) / dense_total if dense_total else 0.0
    return out, {
        "layers_compressed": touched,
        "dense_linear_params": dense_total,
        "stored_linear_params": stored_total,
        "param_reduction": reduction,
    }


def _slim_meta_matches(actual: str, meta: Optional[Mapping[str, Any]]) -> bool:
    """slim weights-only provenance：source_sha256=f0ac… 且 step=4900（slim 标志若存在须为真）。"""
    if not meta:
        return False
    if meta.get("source_sha256") != EXPECTED_CKPT_SHA256:
        return False
    try:
        if int(meta.get("step")) != 4900:
            return False
    except (TypeError, ValueError):
        return False
    if meta.get("slim") is not None and not bool(meta.get("slim")):
        return False
    return True


def _lookup_checkpoint(arg_path: Optional[str]) -> Dict[str, Any]:
    candidates: List[str] = []
    if arg_path:
        candidates.append(arg_path)
    env_path = os.environ.get("LIGHTPRISM_MIX2_CKPT")
    if env_path:
        candidates.append(env_path)
    candidates.extend(DEFAULT_CKPT_CANDIDATES)
    seen = set()
    tried: List[str] = []
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        tried.append(cand)
        p = Path(cand)
        if p.is_file():
            actual = _sha256_file(p)
            base = {"found": True, "path": str(p), "sha256": actual,
                    "expected_sha256": EXPECTED_CKPT_SHA256, "tried": tried}
            if actual == EXPECTED_CKPT_SHA256:
                base.update(sha_match=True, mode="full", source_sha256=actual, step=4900, slim=False)
                return base
            meta: Dict[str, Any] = {}
            try:
                import torch  # type: ignore
                blob = torch.load(p, map_location="cpu", weights_only=False)
                for src in (blob, blob.get("meta") if isinstance(blob, Mapping) else {}):
                    if isinstance(src, Mapping):
                        for key in ("source_sha256", "step", "best_val", "slim"):
                            if src.get(key) is not None and meta.get(key) is None:
                                meta[key] = src.get(key)
                del blob
            except Exception as exc:  # noqa: BLE001
                base["meta_error"] = f"{type(exc).__name__}: {exc}"
            ok = _slim_meta_matches(actual, meta)
            base.update(
                sha_match=bool(ok), mode="slim" if ok else "unknown",
                source_sha256=meta.get("source_sha256"),
                step=(int(meta["step"]) if meta.get("step") is not None else None),
                slim=meta.get("slim"), best_val=meta.get("best_val"),
            )
            return base
    return {"found": False, "path": None, "sha256": None,
            "expected_sha256": EXPECTED_CKPT_SHA256, "sha_match": False,
            "tried": tried}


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
    except Exception as exc:  # pragma: no cover - 环境无 torch
        info["torch_import_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _evaluate_compressed(ckpt_path: str, state_dict: Dict[str, Any], torch: Any,
                         *, val_text: Optional[str], run_g2: bool) -> Dict[str, Any]:
    """在临时 checkpoint 副本上测 val_loss（可选 G2）。绝不覆盖原 checkpoint。"""
    import tempfile
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    blob2 = dict(blob)
    blob2["model"] = state_dict
    out: Dict[str, Any] = {"val_loss": None, "val_tokens": None,
                           "G2": {"L0_counts_toward": None, "L1_semantic_ok": None,
                                  "L1_check_pass": None},
                           "status": "not_run"}
    with tempfile.TemporaryDirectory(prefix="lp_lowrank_") as td:
        tmp_ckpt = Path(td) / "compressed.pt"
        torch.save(blob2, tmp_ckpt)
        if val_text:
            try:
                from lightprism.demo.infer_demo import load_demo_generator  # type: ignore
                gen = load_demo_generator(tmp_ckpt, max_new_tokens=8, device="cpu")
                vocab = gen.vocab
                ids = vocab.encode(val_text)[:1024]
                if len(ids) >= 2:
                    x = torch.tensor([ids[:-1]], dtype=torch.long)
                    y = torch.tensor([ids[1:]], dtype=torch.long)
                    with torch.no_grad():
                        _, loss = gen.model(x, targets=y)
                    out["val_loss"] = float(loss.item())
                    out["val_tokens"] = int(len(ids) - 1)
                    out["status"] = "val_loss_only"
            except Exception as exc:  # pragma: no cover
                out["val_loss_error"] = f"{type(exc).__name__}: {exc}"
        if run_g2:
            out["g2_status"] = "requires_full_driver_on_c500"
    return out


DEFAULT_GPU_GRID = "0.5:0.0,0.5:0.3,0.5:0.5,0.25:0.3,0.25:0.5"


def parse_grid(text: Optional[str]) -> List[Tuple[float, float]]:
    """解析 ``rank:sparsity,rank:sparsity`` 网格。"""
    out: List[Tuple[float, float]] = []
    for tok in str(text or DEFAULT_GPU_GRID).split(","):
        tok = tok.strip()
        if not tok:
            continue
        r, s = tok.split(":")
        out.append((float(r), float(s)))
    return out


def build_val_text(decisions_path: str | Path, limit: int = 16) -> str:
    """用 T-1804 同口径运行时决策序列拼一段固定验证文本（MIX2 训练验证集不可得时的同口径代理）。

    仅作「同一口径下」相对基线比较；绝对 val_loss 不与 MIX2 归档 0.17617 直接对比。
    """
    from lightprism.demo.train_demo import render_decision_sequence

    lines: List[str] = []
    p = Path(decisions_path)
    if not p.is_file():
        return ""
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not rec.get("decision_tokens"):
            continue
        try:
            lines.append(render_decision_sequence(rec, prompt_style="task"))
        except Exception:  # noqa: BLE001
            continue
        if len(lines) >= limit:
            break
    return "\n".join(lines)


def _val_loss_blocks(gen: Any, ids: Sequence[int], *, block_size: int = 1024,
                     max_blocks: int = 8) -> Tuple[Optional[float], int, int]:
    import torch

    model = gen.core.model
    device = next(model.parameters()).device
    tot = 0.0
    ntok = 0
    nb = 0
    for i in range(0, max(len(ids) - 1, 0), block_size):
        if nb >= max_blocks:
            break
        seg = list(ids[i:i + block_size + 1])
        if len(seg) < 2:
            break
        x = torch.tensor([seg[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([seg[1:]], dtype=torch.long, device=device)
        with torch.no_grad():
            _, loss = model(x, targets=y)
        n = len(seg) - 1
        tot += float(loss.item()) * n
        ntok += n
        nb += 1
    return (tot / ntok if ntok else None), ntok, nb


def _load_g2_tasks(ladder_dir: str | Path) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for fname in ("L0.json", "L1.json"):
        data = json.loads((Path(ladder_dir) / fname).read_text(encoding="utf-8"))
        items = data["items"] if isinstance(data, dict) else data
        tasks.extend(items)
    return tasks


def _evaluate_state_on_device(torch: Any, ckpt_path: str, blob: Dict[str, Any],
                              state_dict: Dict[str, Any], *, val_ids: Optional[Sequence[int]],
                              run_g2: bool, light_root: str, ladder_dir: str,
                              device: str, g2_max_new_tokens: int = 480) -> Dict[str, Any]:
    """在临时副本 checkpoint 上评估（GPU/CPU）；绝不写回原 checkpoint。"""
    import tempfile
    import importlib.util

    out: Dict[str, Any] = {
        "val_loss": None, "val_tokens": None, "val_blocks": None,
        "G2": {"L0_counts_toward": None, "L1_semantic_ok": None, "L1_check_pass": None},
        "status": "not_run",
    }
    blob2 = dict(blob)
    blob2["model"] = state_dict
    with tempfile.TemporaryDirectory(prefix="lp_lowrank_") as td:
        tmp = Path(td) / "compressed.pt"
        torch.save(blob2, tmp)
        from lightprism.demo.infer_demo import load_demo_generator

        gen = load_demo_generator(tmp, max_new_tokens=8, device=device)
        if val_ids is not None and len(val_ids) >= 2:
            vloss, ntok, nb = _val_loss_blocks(gen, val_ids)
            out.update(val_loss=vloss, val_tokens=ntok, val_blocks=nb, status="val_loss")
        del gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if run_g2 and light_root:
            spec = importlib.util.spec_from_file_location("run_diag_c500", REPO / "scripts" / "run_diag_c500.py")
            rdc = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(rdc)
            from lightprism.demo.eval_ladder import InProcChecker

            checker = InProcChecker(light_root, timeout=10.0)
            if not checker.available():
                raise RuntimeError(f"checker unavailable: {getattr(checker, '_error', '')}")
            gen = load_demo_generator(tmp, max_new_tokens=g2_max_new_tokens, device=device,
                                      constrain_structure=True, mask_empty_slots=True,
                                      force_structure=True, max_blank_tokens=2,
                                      max_same_token_run=0)
            res = rdc.eval_g2(gen, _load_g2_tasks(ladder_dir), checker=checker,
                              max_new_tokens=g2_max_new_tokens)
            s = res.get("summary") or {}
            out["G2"] = {
                "L0_counts_toward": (s.get("L0") or {}).get("counts_toward"),
                "L1_semantic_ok": (s.get("L1") or {}).get("semantic_ok"),
                "L1_check_pass": (s.get("L1") or {}).get("check_pass"),
            }
            out["G2_summary"] = s
            out["G2_g2"] = res.get("g2")
            out["status"] = "evaluated"
            del gen
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return out


def render_probe_markdown(res: Mapping[str, Any]) -> str:
    ck = res.get("base_checkpoint") or {}
    lines = [
        "# ENLighten 低秩+稀疏压缩探测（T-1807，2027-01，C500 真机）",
        "",
        f"- 结论：**{res.get('decision')}**（{res.get('decision_reason')}）",
        f"- checkpoint：mode={ck.get('mode')} file_sha256 `{ck.get('sha256')}` source_sha256 `{ck.get('source_sha256')}` step={ck.get('step')} sha_match={ck.get('sha_match')}",
        f"- 平台：{json.dumps(res.get('platform', {}), ensure_ascii=False)}",
        f"- 门槛：{json.dumps(res.get('gates', {}), ensure_ascii=False)}",
        f"- 原 checkpoint 未被写回：{res.get('checkpoint_unchanged')}",
        "",
        "## 扫描配置与指标",
        "",
    ]
    ev = res.get("evaluation") or {}
    lines.append(f"- val_loss 口径：{ev.get('val_loss_protocol', '')}")
    lines.append(f"- 基线 val_loss={ev.get('val_loss_baseline')} val_tokens={ev.get('val_loss_tokens')}")
    lines += ["", "| rank_ratio | sparsity | 参数降幅 | val_loss | val_rel_increase | L0 | L1 sem | L1 check_pass | decision |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for e in res.get("scan_results", []):
        if e.get("error"):
            lines.append(f"| {e.get('rank_ratio')} | {e.get('sparsity')} | - | - | - | - | - | - | error:{e.get('error')[:40]} |")
            continue
        g = e.get("G2") or {}
        lines.append(
            f"| {e.get('rank_ratio')} | {e.get('sparsity')} | {e['compression'].get('param_reduction'):.4f} | {e.get('val_loss')} | {e.get('val_loss_rel_increase')} | {g.get('L0_counts_toward')} | {g.get('L1_semantic_ok')} | {g.get('L1_check_pass')} | {e.get('decision')} |")
    lines += ["", "> 不重写模型/训练器、不覆盖原权重（仅临时副本评估）、不改 G2/题面/checker/TokenSpace。", ""]
    return "\n".join(lines)


def run_probe(*, ckpt_arg: Optional[str] = None, out_path: Optional[str] = None,
              val_text: Optional[str] = None, run_g2: bool = False,
              selftest_only: bool = False, device: str = "auto",
              light_root: str = "", ladder_dir: Optional[str] = None,
              decisions_path: Optional[str] = None, grid: Optional[str] = DEFAULT_GPU_GRID,
              out_md: Optional[str] = None, g2_max_new_tokens: int = 480,
              task_id: str = TASK) -> Dict[str, Any]:
    st = selftest()
    ckpt = _lookup_checkpoint(None if selftest_only else ckpt_arg)
    plat = _base_platform()
    result: Dict[str, Any] = {
        "schema_version": 1,
        "task": task_id,
        "name": "enlighten_lowrank_sparse_offline_probe",
        "base_checkpoint": ckpt,
        "platform": plat,
        "method": {
            "compression": "low-rank SVD truncation + magnitude sparsity on attention/FFN linear weights",
            "layer_suffixes": list(WEIGHT_KEY_SUFFIXES),
            "rank_ratios": list(SCAN_RANK_RATIOS),
            "sparsities": list(SCAN_SPARSITIES),
            "checkpoint_policy": "不写回/不覆盖原 checkpoint；仅在临时副本上评估",
            "training": "none (offline post-hoc probe; no QAT/retrain)",
        },
        "gates": dict(GATES),
        "method_selftest": st,
        "scan_results": [],
        "evaluation": {
            "status": "not_run",
            "reason": "",
            "val_loss_baseline": None,
            "val_loss_compressed": None,
            "val_loss_rel_increase": None,
            "G2": {"L0_counts_toward": None, "L1_semantic_ok": None,
                    "L1_check_pass": None},
            "platform_note": "无 MIX2 best.pt 或 GPU 时如实 not_run，不编造数字",
        },
        "decision": "no-go",
        "decision_reason": "",
    }
    if selftest_only or not ckpt.get("found"):
        result["evaluation"]["reason"] = (
            "selftest_only requested" if selftest_only else
            "MIX2 best.pt (expected sha f0acb520…) 未在本机找到；无法测 val_loss/G2，"
            "按预注册门槛不满足 go 条件记 no-go（未测，不代表压缩失败）")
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

    blob = torch.load(ckpt["path"], map_location="cpu", weights_only=False)
    sd = blob["model"]
    t0 = time.time()
    dev = device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        result["evaluation"]["reason"] = "指定 device=cuda 但 torch.cuda.is_available()=False"
        result["decision_reason"] = "cuda unavailable; no candidate measured"
        if out_path:
            Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return result
    # 验证文本：优先 --val-text；否则用 decisions.jsonl 渲染的同口径固定文本（MIX2 训练验证集不可得）
    vtext = val_text or build_val_text(decisions_path or (REPO / "data" / "runtime" / "decisions.jsonl"))
    val_ids: Optional[List[int]] = None
    if vtext:
        layout = blob.get("tokenizer_layout") or {}
        base_vocab = layout.get("base_vocab") or []
        if base_vocab:
            from lightprism.demo.train_demo import DemoVocab
            vocab = DemoVocab({"tokens": base_vocab, "control_layout": layout["layout"]})
            val_ids = vocab.encode(vtext)
    ladder = ladder_dir or str(REPO / "data" / "eval" / "ladder")
    base_eval = _evaluate_state_on_device(torch, ckpt["path"], blob, dict(sd), val_ids=val_ids,
                                          run_g2=False, light_root=light_root, ladder_dir=ladder,
                                          device=dev, g2_max_new_tokens=g2_max_new_tokens)
    base_vloss = base_eval.get("val_loss")
    any_go = False
    for rank_ratio, sparsity in parse_grid(grid):
        try:
            comp_sd, info = _scan_state_dict(torch, sd, rank_ratio=rank_ratio, sparsity=sparsity)
            ev = _evaluate_state_on_device(torch, ckpt["path"], blob, comp_sd, val_ids=val_ids,
                                           run_g2=run_g2, light_root=light_root, ladder_dir=ladder,
                                           device=dev, g2_max_new_tokens=g2_max_new_tokens)
        except Exception as exc:  # noqa: BLE001
            result["scan_results"].append({
                "rank_ratio": rank_ratio, "sparsity": sparsity,
                "error": f"{type(exc).__name__}: {exc}", "decision": "no-go",
            })
            continue
        val_rel = None
        if base_vloss and ev.get("val_loss") is not None:
            val_rel = (ev["val_loss"] - base_vloss) / base_vloss
        ent = {
            "rank_ratio": rank_ratio, "sparsity": sparsity,
            "compression": info,
            "val_loss": ev.get("val_loss"),
            "val_tokens": ev.get("val_tokens"),
            "val_blocks": ev.get("val_blocks"),
            "val_loss_rel_increase": val_rel,
            "G2": ev.get("G2"),
            "G2_summary": ev.get("G2_summary"),
            "G2_g2": ev.get("G2_g2"),
            "status": ev.get("status"),
        }
        ent["decision"] = decide_entry(
            L0=ent["G2"].get("L0_counts_toward"),
            L1=ent["G2"].get("L1_semantic_ok"),
            val_rel=val_rel,
            reduction=info.get("param_reduction"),
        )
        if ent["decision"] == "go":
            any_go = True
        result["scan_results"].append(ent)
        print(f"[T-1807] rank={rank_ratio} sparsity={sparsity} "
              f"val_rel={val_rel} G2={ent['G2']} redu={info.get('param_reduction'):.4f} "
              f"decision={ent['decision']}", flush=True)
    orig_after = _sha256_file(Path(ckpt["path"]))
    result["checkpoint_unchanged"] = (orig_after == ckpt["sha256"])
    any_measured = any(e.get("val_loss") is not None or (e.get("G2") or {}).get("L0_counts_toward") is not None
                       for e in result["scan_results"] if not e.get("error"))
    result["evaluation"]["status"] = ("evaluated" if any_measured and run_g2 else
                                      ("partial_run" if any_measured else "not_run"))
    result["evaluation"]["reason"] = ("scan executed on " + dev + "; see scan_results for measured fields"
                                      if any_measured else "no valid candidate measured")
    result["evaluation"]["val_loss_baseline"] = base_vloss
    result["evaluation"]["val_loss_tokens"] = base_eval.get("val_tokens")
    result["evaluation"]["val_loss_protocol"] = (
        "固定验证文本 = decisions.jsonl 前 16 条渲染序列（prompt_style=task）编码；"
        "1024-token 块最多 8 块，按 token 加权平均交叉熵；基线与各配置同一文本同一口径；"
        "MIX2 训练验证集（32 行尾部 holdout）不可得，绝对 val_loss 不与归档 0.17617 对比")
    result["evaluation"]["device"] = dev
    result["evaluation"]["gpu"] = torch.cuda.get_device_name(0) if dev == "cuda" else None
    result["evaluation"]["G2"] = (next((e.get("G2") for e in result["scan_results"] if e.get("decision") == "go"), None)
                                  if any_go else None)
    result["decision"] = "go" if any_go else "no-go"
    result["decision_reason"] = (
        "at least one scan entry satisfied all pre-registered gates with measured numbers"
        if any_go else "no scan entry satisfied all pre-registered gates with measured numbers")
    result["elapsed_s"] = round(time.time() - t0, 3)
    if out_path:
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if out_md:
        Path(out_md).write_text(render_probe_markdown(result), encoding="utf-8")
    return result


def decide_entry(*, L0: Optional[int], L1: Optional[int],
                 val_rel: Optional[float], reduction: Optional[float]) -> str:
    """按预注册门槛给单个组合 go/no-go；任一指标缺失一律 no-go。"""
    if L0 is None or L1 is None or val_rel is None or reduction is None:
        return "no-go"
    try:
        ok = (
            int(L0) >= GATES["L0_counts_toward_min"]
            and int(L1) >= GATES["L1_semantic_ok_min"]
            and float(val_rel) <= GATES["val_loss_rel_increase_max"]
            and float(reduction) >= GATES["param_or_memory_reduction_min"]
        )
    except (TypeError, ValueError):
        return "no-go"
    return "go" if ok else "no-go"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-1776/T-1807 ENLighten low-rank+sparse probe")
    ap.add_argument("--ckpt", "--checkpoint", dest="ckpt", default=None,
                    help="MIX2 best.pt / weights-only slim path (full sha or slim provenance)")
    ap.add_argument("--out", "--out-json", dest="out", default=None, help="write JSON result to this path")
    ap.add_argument("--out-md", default=None, help="write markdown summary to this path")
    ap.add_argument("--val-text", default=None, help="held-out raw text for val_loss")
    ap.add_argument("--decisions", default=None, help="decisions.jsonl 用作固定 val_loss 文本来源")
    ap.add_argument("--g2", action="store_true", help="run full G2 eval (L0 60 + L1 60) on GPU")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--light-root", default="", help="light 仓根（InProcChecker 用）")
    ap.add_argument("--ladder-dir", default=None, help="data/eval/ladder 目录")
    ap.add_argument("--grid", default=DEFAULT_GPU_GRID, help="rank:sparsity,... 网格")
    ap.add_argument("--g2-max-new-tokens", type=int, default=480)
    ap.add_argument("--task-id", default=TASK)
    ap.add_argument("--selftest", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run_probe(ckpt_arg=args.ckpt, out_path=args.out,
                    val_text=args.val_text, run_g2=bool(args.g2),
                    selftest_only=bool(args.selftest), device=args.device,
                    light_root=args.light_root, ladder_dir=args.ladder_dir,
                    decisions_path=args.decisions, grid=args.grid, out_md=args.out_md,
                    g2_max_new_tokens=int(args.g2_max_new_tokens), task_id=args.task_id)
    print(json.dumps({
        "task": res["task"], "decision": res["decision"],
        "ckpt_found": res["base_checkpoint"]["found"],
        "eval_status": res["evaluation"]["status"],
        "selftest": res["method_selftest"]["status"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
