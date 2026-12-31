#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repair copy set: reverse-list printing + triple copy, to fix L1-09 extra-length element."""
import hashlib, json, random, shutil, sys
from pathlib import Path
REPO = Path("/home/lightprism")
sys.path.insert(0, str(REPO / "src"))
from lightprism.demo.eval_ladder import InProcChecker, _norm_stdout
from lightprism.demo.train_demo import render_translation_sequence

rng = random.Random(20261234)
checker = InProcChecker(Path("/tmp/code/_light_root"))
assert checker.available()
out_dir = REPO / "exp_data/repair_copy2"
out_dir.mkdir(parents=True, exist_ok=True)
rows = []

def add(kind, task, code, expected):
    res = checker.check(code)
    assert res.get("check_pass") and _norm_stdout(res.get("stdout")) == _norm_stdout(expected), (kind, task, code, res)
    r = {"kind": "light_only", "category": "repair_copy2_" + kind, "note": task, "task": task,
         "light": code, "light_check": {"ok": True, "mode": "inproc_checker", "backend": "inproc_checker"},
         "source": "repair_copy2", "family": "repair_copy2_" + kind,
         "sample_id": f"REPAIR2-{kind}-{len(rows)+1:05d}",
         "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(), "expected_stdout": expected}
    r["sequence_marked"] = render_translation_sequence(r, prompt_style="task")
    rows.append(r)

for i in range(6000):
    nums = [rng.randint(2, 80) for _ in range(rng.randint(4, 7))]
    arr = "[" + ", ".join(str(x) for x in nums) + "]"
    n = len(nums)
    t = i % 3
    if t == 0:
        task = f"把列表 {arr} 倒序逐行输出"
    elif t == 1:
        task = f"对列表 {arr} 按逆序依次打印每个元素"
    else:
        task = f"给定列表 {arr}，从最后一个元素开始逐行打印到第一个元素"
    code = f"设 序列 为 {arr}\n设 下标 为 {n - 1}\n当 下标 大于等于 0：\n  打印 序列[下标]\n  下标 为 下标 减 1\n"
    expected = "\n".join(str(x) for x in reversed(nums)) + "\n"
    add("reverse", task, code, expected)

for i in range(6000):
    a, b, c = rng.randint(0, 100), rng.randint(0, 100), rng.randint(0, 100)
    t = i % 3
    if t == 0:
        task = f"给定三个分数 {a}、{b}、{c}，存入分数表后按顺序逐行输出"
    elif t == 1:
        task = f"把分数 {a}、{b}、{c} 依次写入列表并逐行打印每个分值"
    else:
        task = f"对三个数 {a}、{b}、{c} 按给定顺序逐行打印"
    code = f"设 分数表 为 [{a}, {b}, {c}]\n遍历 分值 在 分数表：\n  打印 分值\n"
    expected = f"{a}\n{b}\n{c}\n"
    add("triple", task, code, expected)

out = out_dir / "translation_tasks.jsonl"
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8", newline="\n")
shutil.copy2(REPO / "c3data_work/data/c3data/decisions.jsonl", out_dir / "decisions.jsonl")
print("WROTE", len(rows), hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)
