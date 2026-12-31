#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Boundary-focused copy repair set v3: small-digit lists + near-threshold scores."""
import hashlib, json, random, shutil, sys
from pathlib import Path
REPO = Path("/home/lightprism")
sys.path.insert(0, str(REPO / "src"))
from lightprism.demo.eval_ladder import InProcChecker, _norm_stdout
from lightprism.demo.train_demo import render_translation_sequence

rng = random.Random(20261235)
checker = InProcChecker(Path("/tmp/code/_light_root"))
assert checker.available()
out_dir = REPO / "exp_data/repair_copy3"
out_dir.mkdir(parents=True, exist_ok=True)
rows = []

# pools emphasizing single digits, 10, 60/90 boundaries
SMALL = list(range(0, 13))
MID = list(range(13, 60))
HIGH = list(range(60, 101))
BOUND = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
         85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]

def pick_val():
    u = rng.random()
    if u < 0.45:
        return rng.choice(SMALL)
    if u < 0.70:
        return rng.choice(MID)
    if u < 0.88:
        return rng.choice(BOUND)
    return rng.randint(0, 100)

def add(kind, task, code, expected):
    res = checker.check(code)
    assert res.get("check_pass") and _norm_stdout(res.get("stdout")) == _norm_stdout(expected), (kind, task, code, res)
    r = {"kind": "light_only", "category": "repair_copy3_" + kind, "note": task, "task": task,
         "light": code, "light_check": {"ok": True, "mode": "inproc_checker", "backend": "inproc_checker"},
         "source": "repair_copy3", "family": "repair_copy3_" + kind,
         "sample_id": f"REPAIR3-{kind}-{len(rows)+1:05d}",
         "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(), "expected_stdout": expected}
    r["sequence_marked"] = render_translation_sequence(r, prompt_style="task")
    rows.append(r)

for i in range(10000):
    nums = [pick_val() for _ in range(rng.randint(4, 6))]
    arr = "[" + ", ".join(str(x) for x in nums) + "]"
    t = i % 3
    if t == 0:
        task = f"给定列表 {arr}，把它存入变量并逐行打印每个元素"
    elif t == 1:
        task = f"对列表 {arr} 依次逐行输出全部元素"
    else:
        task = f"请将列表 {arr} 中的数字按原顺序逐行打印"
    code = f"设 样本 为 {arr}\n遍历 项 在 样本：\n  打印 项\n"
    expected = "\n".join(str(x) for x in nums) + "\n"
    add("list", task, code, expected)

for i in range(10000):
    scores = [pick_val() for _ in range(3)]
    arr = "[" + ", ".join(str(x) for x in scores) + "]"
    t = i % 3
    if t == 0:
        task = f"给定三个分数 {scores[0]}、{scores[1]}、{scores[2]}，存入分数表后按顺序逐行输出"
    elif t == 1:
        task = f"把分数 {scores[0]}、{scores[1]}、{scores[2]} 依次写入列表并逐行打印每个分值"
    else:
        task = f"对三个数 {scores[0]}、{scores[1]}、{scores[2]} 按给定顺序逐行打印"
    code = f"设 分数表 为 {arr}\n遍历 分值 在 分数表：\n  打印 分值\n"
    expected = "\n".join(str(x) for x in scores) + "\n"
    add("triple", task, code, expected)

out = out_dir / "translation_tasks.jsonl"
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8", newline="\n")
h = hashlib.sha256(out.read_bytes()).hexdigest()
print("WROTE", len(rows), h, flush=True)
