#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1887: 导出 weights-only fp16 slim checkpoint，并提供 19 MiB 分片/上传清单协议。

只保留推理/续训（新优化器）需要的字段：
    model, model_config, tokenizer_layout, step, best_val, best_step,
    source_path, source_sha256, slim=True, dtype="float16", note

不包含 optimizer / RNG / corpus cursor。输出文件 sha256 与分片清单一并写入 JSON，
便于与 C500 runner 日志互证；脚本本身不下载/上传权重。

用法：
  python scripts/export_slim_ckpt.py --ckpt exp_work/out/PAIRCAUSAL_DECW025/best.pt \\
      --out /workspace/work/PAIRCAUSAL_DECW025_best_slim.pt \\
      --chunks-dir /workspace/work/paircausal_decw/chunks --prefix best_slim \\
      --manifest /workspace/work/paircausal_decw/best_slim_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

import torch

DEFAULT_CHUNK_BYTES = 90 * 1024 * 1024
SLIM_NOTE = "weights-only fp16 checkpoint; optimizer state / RNG / corpus cursor not included"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_fp16(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point():
            return obj.detach().to(dtype=torch.float16).cpu()
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_fp16(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_fp16(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_fp16(v) for v in obj)
    return obj


def export_slim(ckpt_path: str | Path, out_path: str | Path,
                *, source_path: str | None = None) -> Dict[str, Any]:
    """把完整 checkpoint 转成 weights-only fp16 slim 并写到 out_path。"""
    ckpt_path = Path(ckpt_path)
    out_path = Path(out_path)
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(blob, Mapping) or "model" not in blob:
        raise ValueError("checkpoint missing top-level 'model' state dict")
    model = blob["model"]
    if not isinstance(model, Mapping) or not model:
        raise ValueError("checkpoint 'model' is empty or not a mapping")
    slim_model = {k: _to_fp16(v) for k, v in model.items()}
    if set(slim_model.keys()) != set(model.keys()):
        raise RuntimeError("slim model key set mismatch")
    if len(slim_model) != len(model):
        raise RuntimeError("slim model tensor count mismatch")
    for key, tensor in slim_model.items():
        orig = model[key]
        if isinstance(orig, torch.Tensor):
            if tuple(tensor.shape) != tuple(orig.shape):
                raise RuntimeError(f"shape mismatch for {key}")
            if orig.is_floating_point() and tensor.dtype != torch.float16:
                raise RuntimeError(f"dtype not fp16 for {key}: {tensor.dtype}")

    src_sha = sha256_file(ckpt_path)
    slim: Dict[str, Any] = {
        "model": slim_model,
        "model_config": blob.get("model_config"),
        "tokenizer_layout": blob.get("tokenizer_layout"),
        "step": blob.get("step"),
        "best_val": blob.get("best_val"),
        "best_step": blob.get("best_step"),
        "source_path": source_path or blob.get("source_path") or str(ckpt_path),
        "source_sha256": src_sha,
        "slim": True,
        "dtype": "float16",
        "note": SLIM_NOTE,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, str(out_path))
    reloaded = torch.load(str(out_path), map_location="cpu", weights_only=False)
    if not reloaded.get("slim") or reloaded.get("dtype") != "float16":
        raise RuntimeError("slim reload verification failed")
    if reloaded.get("source_sha256") != src_sha:
        raise RuntimeError("slim source_sha256 mismatch after reload")
    return {
        "slim_path": str(out_path),
        "slim_sha256": sha256_file(out_path),
        "slim_bytes": out_path.stat().st_size,
        "source_sha256": src_sha,
        "step": slim.get("step"),
        "tensor_count": len(slim_model),
    }


def split_chunks(slim_path: str | Path, chunks_dir: str | Path,
                 prefix: str = "u_wt", chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> Dict[str, Any]:
    """按固定字节数顺序切分 slim 文件，写入 <chunks_dir>/<prefix>_NNN（默认 90MiB ≤100MB）。"""
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    slim_path = Path(slim_path)
    chunks_dir = Path(chunks_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    with open(slim_path, "rb") as fh:
        idx = 0
        while True:
            data = fh.read(chunk_bytes)
            if not data:
                break
            p = chunks_dir / f"{prefix}_{idx:03d}"
            p.write_bytes(data)
            chunks.append({"name": p.name, "path": str(p), "bytes": len(data),
                           "sha256": hashlib.sha256(data).hexdigest()})
            idx += 1
    if not chunks:
        raise ValueError("slim file is empty")
    reassembled = b"".join((chunks_dir / c["name"]).read_bytes() for c in chunks)
    if hashlib.sha256(reassembled).hexdigest() != sha256_file(slim_path):
        raise RuntimeError("chunk reassembly sha mismatch")
    return {"chunks_dir": str(chunks_dir), "prefix": prefix, "chunk_bytes": chunk_bytes,
            "chunk_count": len(chunks), "chunks": chunks,
            "total_bytes": sum(c["bytes"] for c in chunks)}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Export weights-only fp16 slim checkpoint + chunk manifest")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks-dir", default="")
    ap.add_argument("--prefix", default="u_wt")
    ap.add_argument("--chunk-bytes", type=int, default=DEFAULT_CHUNK_BYTES)
    ap.add_argument("--manifest", default="")
    return ap


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    info = export_slim(args.ckpt, args.out)
    if args.chunks_dir:
        info.update(split_chunks(args.out, args.chunks_dir,
                                 prefix=args.prefix, chunk_bytes=args.chunk_bytes))
    if args.manifest:
        mpath = Path(args.manifest)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        info["manifest"] = str(mpath)
    print("[export_slim] " + json.dumps(info, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
