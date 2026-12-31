#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build mixed copy-curriculum + C3 train set with 32 held-out validation rows at file tail."""
import hashlib, json, os, random, shutil, sys
from pathlib import Path
REPO = Path("/home/lightprism")
out_dir = REPO / "exp_data/mix3"
out_dir.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261233)

def read_rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

c3 = read_rows(REPO / "c3data_work/data/c3data/translation_tasks.jsonl")
cc = read_rows(REPO / "exp_data/copy_curriculum/translation_tasks.jsonl")
rep = read_rows(REPO / "exp_data/repair_copy/translation_tasks.jsonl") + read_rows(REPO / "exp_data/repair_copy2/translation_tasks.jsonl") + read_rows(REPO / "exp_data/repair_copy3/translation_tasks.jsonl")
targets = ["列表求和与最大差", "评级分档条件函数", "列表倒序求和加总和", "区间累加与校验函数"]

# validation: 2 unique C3 sample_ids per target family (remove all duplicate rows of those samples)
val = []
val_sids = set()
for fam in targets:
    seen = []
    for r in c3:
        if r.get("family") == fam and r.get("sample_id") not in val_sids and r.get("sample_id") not in seen:
            seen.append(r.get("sample_id"))
            if len(seen) == 2:
                break
    val_sids.update(seen)
    for sid in seen:
        for r in c3:
            if r.get("sample_id") == sid:
                val.append(r)
                break
# copy curriculum: 4 each of list/scalar/triple (first rows per category), remove from train
cc_train = []
val_cc_ids = set()
for kind, n_take in (("copy_curriculum_list", 4), ("copy_curriculum_scalar", 4), ("copy_curriculum_triple", 4)):
    picked = 0
    for r in cc:
        if r.get("family") == kind and r.get("sample_id") not in val_cc_ids and picked < n_take:
            val_cc_ids.add(r.get("sample_id")); val.append(r); picked += 1
# train copy curriculum: 12,000 stratified (4,000 each), excluding val ids
cc_sel = []
for kind in ("copy_curriculum_list", "copy_curriculum_scalar", "copy_curriculum_triple"):
    got = 0
    for r in cc:
        if r.get("family") == kind and r.get("sample_id") not in val_cc_ids:
            cc_sel.append(r); got += 1
            if got == 4000:
                break
# repair: 6 reverse + 6 triple validation, remaining 19,988 training
val_rep_ids = set()
for kind, n_take in (("repair_copy_reverse", 6), ("repair_copy_triple", 6)):
    picked = 0
    for r in rep:
        if r.get("family") == kind and r.get("sample_id") not in val_rep_ids and picked < n_take:
            val_rep_ids.add(r.get("sample_id")); val.append(r); picked += 1
rep_train = [r for r in rep if r.get("sample_id") not in val_rep_ids]
c3_train = [r for r in c3 if r.get("sample_id") not in val_sids]
train = c3_train + cc_sel + rep_train
assert len(val) == 32, len(val)
assert len(train) == len(c3_train) + 12000 + len(rep_train)
# shuffle training order for packing; validation stays last 32
rng.shuffle(train)
rows = train + val
out = out_dir / "translation_tasks.jsonl"
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8", newline="\n")
# no decisions.jsonl: validation fallback = last 32 translation rows
for f in ("decisions.jsonl",):
    p = out_dir / f
    if p.exists():
        p.unlink()
h = hashlib.sha256(out.read_bytes()).hexdigest()
print("MIX3 rows", len(rows), "train", len(train), "val", len(val), "sha", h,
      "c3_train", len(c3_train), "cc_sel", len(cc_sel), "rep_train", len(rep_train))
