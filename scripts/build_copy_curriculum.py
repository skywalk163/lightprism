#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build simple copy-curriculum dataset to install prompt->operand copying."""
import hashlib, json, os, random, shutil, sys
from pathlib import Path
REPO = Path("/home/lightprism")
sys.path.insert(0, str(REPO / "src"))
from lightprism.demo.eval_ladder import InProcChecker, _norm_stdout
from lightprism.demo.train_demo import render_translation_sequence

rng = random.Random(20261231)
checker = InProcChecker(Path("/tmp/code/_light_root"))
assert checker.available(), "checker unavailable"
out_dir = REPO / "exp_data/copy_curriculum"
out_dir.mkdir(parents=True, exist_ok=True)
rows = []
counts = {"list": 13000, "scalar": 13000, "triple": 13000}

def add_row(kind, task, code, expected):
    res = checker.check(code)
    assert res.get("check_pass") and _norm_stdout(res.get("stdout")) == _norm_stdout(expected), (kind, task, code, res)
    r = {"kind": "light_only", "category": "copy_curriculum_" + kind, "note": task, "task": task,
         "light": code, "light_check": {"ok": True, "mode": "inproc_checker", "backend": "inproc_checker"},
         "source": "copy_curriculum", "family": "copy_curriculum_" + kind,
         "sample_id": f"COPY-{kind}-{len(rows)+1:05d}",
         "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
         "expected_stdout": expected}
    r["sequence_marked"] = render_translation_sequence(r, prompt_style="task")
    rows.append(r)

# list copy
for i in range(counts["list"]):
    nums = [rng.randint(2, 80) for _ in range(rng.randint(4, 7))]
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
    add_row("list", task, code, expected)

# scalar copy
for i in range(counts["scalar"]):
    n = rng.randint(2, 120)
    t = i % 3
    if t == 0:
        task = f"给定整数 {n}，把它同时存入变量和计数并分别逐行输出"
    elif t == 1:
        task = f"把数字 {n} 分别赋值给总和与次数两个变量并打印它们"
    else:
        task = f"读取整数 {n}，将值原样输出两次（每次一行）"
    code = f"设 累加和 为 {n}\n设 次数 为 {n}\n打印 累加和\n打印 次数\n"
    expected = f"{n}\n{n}\n"
    add_row("scalar", task, code, expected)

# triple copy
for i in range(counts["triple"]):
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
    add_row("triple", task, code, expected)

out = out_dir / "translation_tasks.jsonl"
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8", newline="\n")
shutil.copy2(REPO / "c3data_work/data/c3data/decisions.jsonl", out_dir / "decisions.jsonl")
h = hashlib.sha256(out.read_bytes()).hexdigest()
print("WROTE", len(rows), h, flush=True)
