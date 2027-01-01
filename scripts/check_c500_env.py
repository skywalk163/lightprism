#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1802：LightPrism C500 环境 / 数据 / 权重只读自检。

只读检查，不改训练/评测代码，不伪造 CUDA：

* torch 版本、``torch.cuda.is_available()``、设备名、显存、SM100 算力信息；
* 冻结数据文件存在性与 sha256（CRLF→LF 归一后的 sha 与报告口径一致）；
* slim ``MIX2_best.pt`` 的文件 sha 与 provenance 元数据（``source_sha256``/``step``/``slim``）；
* 模型 config（``configs/300m.json``）可解析；
* 可选一次极小 forward smoke（单条短序列前向，不启动训练），记录耗时/峰值显存。

正常输出一个 JSON（``--out`` 写入文件并打印摘要）；torch 缺失时如实记
``torch_import_error`` 且 ``cuda_available=false``，**绝不**把 CPU/缺依赖写成 CUDA 可用。

用法::

    python scripts/check_c500_env.py --out reports/c500_bootstrap_2027-01.json \\
        --checkpoint /workspace/lp/MIX2_best.pt --data-dir data --forward-smoke --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
EXPECTED_FILES: Dict[str, Dict[str, Any]] = {
    "data/runtime/decisions_probe_balanced.jsonl": {
        "sha256": "ba323359cab5f29e318d927b55b7e7b29c553347d00a3b74eb0202c3e9e9ea13",
        "crlf_normalize": False, "role": "1a teacher-forced 探针（402 行）",
    },
    "data/runtime/decisions.jsonl": {
        "sha256": "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668",
        "crlf_normalize": True, "role": "运行时决策日志（241 行；与训练口径一致）",
    },
    "data/eval/repair_pairs_smoke.jsonl": {
        "sha256": "28d9b0386bb1ed570acd1ef019f530d04c38d8ba4bd8ec95e3738951182e9277",
        "crlf_normalize": True, "role": "面板 3 冻结 smoke 配对（60 条）",
    },
    "data/eval/ladder/L1.json": {
        "sha256": "512b529abb678101c1d677aa66ea5494861df402351219c34632024637d6a9ca",
        "crlf_normalize": True, "role": "L1 60 题（冻结探针取前 30 题）",
    },
    "data/eval/ladder/L0.json": {
        "sha256": "626f7e2ae1d16a87843c63fccedf193d363970608646de5a7b011a26ee183be9",
        "crlf_normalize": True, "role": "L0 60 题（结构门）",
    },
}
SLIM_SOURCE_SHA256 = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
SLIM_EXPECTED_FILE_SHA256 = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
SLIM_EXPECTED_STEP = 4900


# ---------------------------------------------------------------------------
# 纯逻辑（无 torch 可测）
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path, *, crlf_normalize: bool = False) -> str:
    h = hashlib.sha256()
    if not crlf_normalize:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    h.update(raw)
    return h.hexdigest()


def check_file(path: str | Path, expected_sha256: str, *, crlf_normalize: bool = False) -> Dict[str, Any]:
    p = Path(path)
    info: Dict[str, Any] = {
        "path": str(p), "exists": p.is_file(), "expected_sha256": expected_sha256,
        "crlf_normalize": bool(crlf_normalize), "actual_sha256": None,
        "size_bytes": None, "ok": False,
    }
    if not p.is_file():
        return info
    info["size_bytes"] = p.stat().st_size
    info["actual_sha256"] = sha256_file(p, crlf_normalize=crlf_normalize)
    info["ok"] = info["actual_sha256"] == expected_sha256
    return info


def check_files(data_dir: str | Path, expected: Mapping[str, Mapping[str, Any]] = EXPECTED_FILES) -> Dict[str, Any]:
    root = Path(data_dir)
    out: Dict[str, Any] = {}
    for rel, spec in expected.items():
        item = check_file(root / rel, str(spec["sha256"]),
                          crlf_normalize=bool(spec.get("crlf_normalize")))
        item["role"] = spec.get("role", "")
        if spec.get("optional_sha"):
            item["optional_sha"] = True
            item["ok"] = item["exists"]  # 可选 sha：存在即通过，sha 仅记录
        out[rel] = item
    return out


def probe_torch(torch_module: Optional[Any] = None) -> Dict[str, Any]:
    """探测 torch / CUDA；torch 缺失时如实报告，绝不伪造 CUDA。"""
    info: Dict[str, Any] = {
        "torch_imported": False, "torch_version": None, "cuda_available": False,
        "device_count": 0, "device_name": None, "device_capability": None,
        "total_memory_gib": None, "free_memory_gib": None, "torch_import_error": None,
    }
    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore
        except Exception as exc:  # noqa: BLE001
            info["torch_import_error"] = f"{type(exc).__name__}: {exc}"
            return info
    info["torch_imported"] = True
    info["torch_version"] = getattr(torch_module, "__version__", "unknown")
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None:
        return info
    try:
        avail = bool(cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        info["cuda_error"] = f"{type(exc).__name__}: {exc}"
        avail = False
    info["cuda_available"] = avail
    if avail:
        try:
            info["device_count"] = int(cuda.device_count())
            info["device_name"] = str(cuda.get_device_name(0))
            try:
                info["device_capability"] = list(cuda.get_device_capability(0))
            except Exception:  # noqa: BLE001
                info["device_capability"] = None
            props = cuda.get_device_properties(0)
            total = getattr(props, "total_memory", None)
            if total is not None:
                info["total_memory_gib"] = round(float(total) / (1024 ** 3), 2)
            try:
                free_b, total_b = cuda.mem_get_info(0)
                info["free_memory_gib"] = round(float(free_b) / (1024 ** 3), 2)
                info["total_memory_gib"] = round(float(total_b) / (1024 ** 3), 2)
            except Exception:  # noqa: BLE001
                pass
        except Exception as exc:  # noqa: BLE001
            info["device_query_error"] = f"{type(exc).__name__}: {exc}"
    return info


def check_checkpoint_meta(path: str | Path, torch_module: Optional[Any] = None) -> Dict[str, Any]:
    """校验 slim checkpoint 文件 sha 与 provenance（不改文件）。"""
    p = Path(path)
    out: Dict[str, Any] = {
        "path": str(p), "exists": p.is_file(), "file_sha256": None,
        "expected_source_sha256": SLIM_SOURCE_SHA256, "expected_step": SLIM_EXPECTED_STEP,
        "expected_slim_file_sha256": SLIM_EXPECTED_FILE_SHA256,
        "source_sha256": None, "step": None, "best_val": None, "slim": None,
        "mode": None, "provenance_ok": False, "error": None,
    }
    if not p.is_file():
        out["error"] = "checkpoint_missing"
        return out
    out["file_sha256"] = sha256_file(p)
    if out["file_sha256"] == SLIM_SOURCE_SHA256:
        out.update(mode="full", source_sha256=SLIM_SOURCE_SHA256, step=SLIM_EXPECTED_STEP,
                   slim=False, provenance_ok=True)
        return out
    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"torch_unavailable: {type(exc).__name__}: {exc}"
            return out
    try:
        blob = torch_module.load(p, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"load_failed: {type(exc).__name__}: {exc}"
        return out
    meta: Dict[str, Any] = {}
    if isinstance(blob, Mapping):
        for src in (blob, blob.get("meta") if isinstance(blob.get("meta"), Mapping) else {}):
            if isinstance(src, Mapping):
                for key in ("source_sha256", "step", "best_val", "slim"):
                    if src.get(key) is not None and meta.get(key) is None:
                        meta[key] = src.get(key)
        if isinstance(blob.get("model_config"), Mapping):
            out["model_config"] = dict(blob.get("model_config"))
    del blob
    out["source_sha256"] = meta.get("source_sha256")
    out["step"] = int(meta["step"]) if meta.get("step") is not None else None
    out["best_val"] = meta.get("best_val")
    out["slim"] = meta.get("slim")
    ok = (out["source_sha256"] == SLIM_SOURCE_SHA256 and out["step"] == SLIM_EXPECTED_STEP
          and (meta.get("slim") is None or bool(meta.get("slim"))))
    out["provenance_ok"] = bool(ok)
    out["mode"] = "slim" if ok else "unknown"
    if not ok:
        out["error"] = "provenance_mismatch"
    return out


def check_model_config(config_path: str | Path) -> Dict[str, Any]:
    p = Path(config_path)
    out: Dict[str, Any] = {"path": str(p), "exists": p.is_file(), "ok": False, "keys": []}
    if not p.is_file():
        return out
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    out["keys"] = sorted(data.keys()) if isinstance(data, Mapping) else []
    for key in ("dim", "n_layers", "n_heads", "vocab_size"):
        if isinstance(data, Mapping) and key in data:
            out[key] = data[key]
    out["ok"] = isinstance(data, Mapping) and bool(data)
    return out


def forward_smoke(ckpt_path: str | Path, *, device: str = "cuda") -> Dict[str, Any]:
    """一次极小 forward smoke（单条短序列，no_grad；不训练、不改权重）。"""
    out: Dict[str, Any] = {"ran": False, "error": None}
    try:
        import torch  # type: ignore
        from lightprism.demo.infer_demo import load_demo_generator
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"import_failed: {type(exc).__name__}: {exc}"
        return out
    try:
        dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        if dev == "cuda" and not torch.cuda.is_available():
            out["error"] = "cuda_unavailable_refused"
            return out
        t0 = time.time()
        gen = load_demo_generator(str(ckpt_path), max_new_tokens=8, device=dev)
        load_s = time.time() - t0
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        vocab = gen.vocab
        ids = vocab.encode("<TASK>打印 1 加 2 的结果。</TASK>\n")[:16]
        x = torch.tensor([ids], dtype=torch.long, device=next(gen.core.model.parameters()).device)
        t1 = time.time()
        with torch.no_grad():
            logits, _ = gen.core.model(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        fwd_s = time.time() - t1
        out.update({
            "ran": True, "device": dev, "load_s": round(load_s, 3),
            "forward_s": round(fwd_s, 4), "input_tokens": len(ids),
            "logits_shape": list(logits.shape),
            "peak_memory_mb": (round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                               if dev == "cuda" else None),
            "structure": {k: int(v) for k, v in gen.vocab.structure.items()},
        })
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def run_env_check(*, data_dir: str | Path, checkpoint: str | Path, config_path: str | Path,
                  device: str = "cuda", do_forward_smoke: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    torch_info = probe_torch()
    files = check_files(data_dir)
    ckpt = check_checkpoint_meta(checkpoint)
    cfg = check_model_config(config_path)
    smoke = forward_smoke(checkpoint, device=device) if do_forward_smoke else {"ran": False, "error": "not_requested"}
    summary = {
        "all_expected_files_ok": all(bool(v["ok"]) for v in files.values()),
        "checkpoint_provenance_ok": bool(ckpt.get("provenance_ok")),
        "torch_cuda_available": bool(torch_info.get("cuda_available")),
        "forward_smoke_ran": bool(smoke.get("ran")),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task": "T-1802",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": {
            "system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "python": sys.version.split()[0],
            "pid": os.getpid(),
        },
        "torch": torch_info,
        "files": files,
        "checkpoint": ckpt,
        "model_config": cfg,
        "forward_smoke": smoke,
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 3),
        "notes": [
            "只读自检；不加载训练器、不改任何权重/训练/评测代码。",
            "torch 缺失或 CUDA 不可用时如实记录，不伪造 cuda_available。",
            "数据文件 sha 与卡面口径一致（文本类按 CRLF→LF 归一后计算）。",
        ],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-1802 C500 环境/数据/权重只读自检")
    ap.add_argument("--data-dir", default=str(REPO),
                    help="仓库根（其下按 data/runtime/… 等相对路径查文件；默认 REPO）")
    ap.add_argument("--checkpoint", default="/workspace/lp/MIX2_best.pt")
    ap.add_argument("--config", default=str(REPO / "configs" / "300m.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--forward-smoke", action="store_true")
    ap.add_argument("--out", default="")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run_env_check(data_dir=args.data_dir, checkpoint=args.checkpoint,
                        config_path=args.config, device=args.device,
                        do_forward_smoke=bool(args.forward_smoke))
    text = json.dumps(res, ensure_ascii=False, indent=1) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(json.dumps(res["summary"], ensure_ascii=False))
    print(f"[check_c500_env] torch={res['torch'].get('torch_version')} "
          f"cuda={res['torch'].get('cuda_available')} device={res['torch'].get('device_name')} "
          f"files_ok={res['summary']['all_expected_files_ok']} "
          f"ckpt_ok={res['summary']['checkpoint_provenance_ok']} "
          f"smoke={res['summary']['forward_smoke_ran']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
