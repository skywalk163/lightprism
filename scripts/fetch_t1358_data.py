#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1358 OpenI 数据集匿名下载器（数据集已设为公开，无需 token）。

下载两样东西到 <out>/：
  1) translation_tasks.jsonl  —— 35,325 行 Stage B（25% 合成短解）  (来自 translation_tasks.jsonl.gz 解压)
  2) model_fp16_nop.pt        —— 523 MB base 权重（fp16，无优化器状态，来自 63 个分片拼接）

用法:
    python3 fetch_t1358_data.py --out ./t1358_data
    python3 fetch_t1358_data.py --check        # 只列远程文件，不下载

校验（脚本自动做）:
  - gz sha256  8f663a4c217739c949924f96b26b2fca677d5630e64d1a53188fc1efa84c2530
  - 行数       35325
  - 权重 bytes 523395516
  - 权重 sha256 c5ec3971bba8981716944e17aafaf27e688e07de125ac77c98ecff819cda055c
"""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request

DATASET = "skywalk163/lp-t1358-short25-data2"
# 本环境访问 https 会 TLSV1_ALERT_INTERNAL_ERROR，实测 http 可用；先 https，失败自动降级 http。
BASES = (
    "https://openi.pcl.ac.cn/api/v1/dataset",
    "http://openi.pcl.ac.cn/api/v1/dataset",
)
_ACTIVE_BASE = None
UA = {"User-Agent": "curl/8"}
GZ_SHA = "8f663a4c217739c949924f96b26b2fca677d5630e64d1a53188fc1efa84c2530"
PT_SHA = "c5ec3971bba8981716944e17aafaf27e688e07de125ac77c98ecff819cda055c"
PT_BYTES = 523395516
ROWS = 35325


def _open(path, timeout):
    global _ACTIVE_BASE
    order = [b for b in BASES if b == _ACTIVE_BASE] + [b for b in BASES if b != _ACTIVE_BASE]
    last = None
    for base in order:
        req = urllib.request.Request(base + path, headers=UA)
        try:
            r = urllib.request.urlopen(req, timeout=timeout)
            if _ACTIVE_BASE != base:
                print(f"[fetch] using {base}", file=sys.stderr, flush=True)
                _ACTIVE_BASE = base
            return r
        except urllib.error.URLError as exc:
            last = exc
            print(f"[fetch] {base} failed: {exc}", file=sys.stderr, flush=True)
    raise last


def list_files(parent=""):
    q = urllib.parse.urlencode({"dataset_name": DATASET, "parent_dir": parent, "page_size": 100})
    with _open(f"/files?{q}", timeout=60) as r:
        d = json.load(r)
    if d.get("code") != 0:
        raise RuntimeError(f"list failed: {d}")
    return d["data"]["file_list"]


def download(name, parent, dst):
    q = urllib.parse.urlencode({"dataset_name": DATASET, "file_name": name, "parent_dir": parent})
    tmp = dst + ".part"
    n = 0
    with _open(f"/file?{q}", timeout=600) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(8 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            n += len(chunk)
            print(f"  {name}: {n/1e6:.1f} MB", end="\r", flush=True)
    os.replace(tmp, dst)
    print(f"  {name}: done {n} bytes")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./t1358_data")
    ap.add_argument("--check", action="store_true", help="只列远程文件")
    args = ap.parse_args()

    top = [x["file_name"] for x in list_files("")]
    print("top-level:", top)
    if args.check:
        sub = list_files("model_fp16_nop_small")
        print("model_fp16_nop_small count:", len(sub), [x["file_name"] for x in sub[:3]], "...")
        print("translation_tasks.jsonl.gz present:", "translation_tasks.jsonl.gz" in top)
        return 0

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    # 1) 数据：translation_tasks.jsonl.gz -> translation_tasks.jsonl
    gz = os.path.join(out, "translation_tasks.jsonl.gz")
    jsonl = os.path.join(out, "translation_tasks.jsonl")
    if not (os.path.isfile(jsonl) and sum(1 for _ in open(jsonl, encoding="utf-8")) == ROWS):
        if not os.path.isfile(gz):
            print("download translation_tasks.jsonl.gz ...")
            download("translation_tasks.jsonl.gz", "", gz)
        if sha256(gz) != GZ_SHA:
            raise SystemExit("gz sha256 mismatch!")
        print("gunzip ->", jsonl)
        with gzip.open(gz, "rb") as src, open(jsonl, "wb") as dst:
            shutil.copyfileobj(src, dst)
    n = sum(1 for _ in open(jsonl, encoding="utf-8"))
    if n != ROWS:
        raise SystemExit(f"rows {n} != {ROWS}")
    print("OK data rows:", n, jsonsize := os.path.getsize(jsonl))

    # 2) 权重：63 个分片 -> model_fp16_nop.pt
    pt = os.path.join(out, "model_fp16_nop.pt")
    if not (os.path.isfile(pt) and os.path.getsize(pt) == PT_BYTES and sha256(pt) == PT_SHA):
        parts_dir = os.path.join(out, "model_fp16_nop_small")
        os.makedirs(parts_dir, exist_ok=True)
        meta = [x for x in list_files("model_fp16_nop_small") if not x["is_dir"]]
        meta.sort(key=lambda x: x["file_name"])
        names = [x["file_name"] for x in meta]
        size_of = {x["file_name"]: x["size"] for x in meta}
        print("parts:", len(names))
        for nm in names:
            p = os.path.join(parts_dir, nm)
            if not os.path.isfile(p) or os.path.getsize(p) != size_of[nm]:
                download(nm, "model_fp16_nop_small", p)
        with open(pt, "wb") as dst:
            for nm in names:
                with open(os.path.join(parts_dir, nm), "rb") as src:
                    shutil.copyfileobj(src, dst)
        if os.path.getsize(pt) != PT_BYTES:
            raise SystemExit(f"model size {os.path.getsize(pt)} != {PT_BYTES}")
        if sha256(pt) != PT_SHA:
            raise SystemExit("model sha256 mismatch!")
    print("OK model:", pt, os.path.getsize(pt))
    print("ALL_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
