#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick copy probe for a checkpoint."""
import sys, time, json, re
sys.path.insert(0, "/home/lightprism/src")
from lightprism.demo.eval_ladder import InProcChecker, _norm_stdout
from lightprism.demo.eval_unconstrained import extract_code
from lightprism.demo.infer_demo import load_demo_generator

ckpt = sys.argv[1]
gen = load_demo_generator(ckpt, max_new_tokens=160, constrain_structure=True, max_same_token_run=0)
checker = InProcChecker("/tmp/code/_light_root")
cases = [
    ("list", "给定列表 [7, 23, 41, 12, 9]，把它存入变量并逐行打印每个元素", [7,23,41,12,9]),
    ("list", "对列表 [55, 3, 18, 70, 2] 依次逐行输出全部元素", [55,3,18,70,2]),
    ("list", "请将列表 [31, 44, 8, 19, 62, 5] 中的数字按原顺序逐行打印", [31,44,19,62,5]),
    ("scalar", "给定整数 37，把它同时存入变量和计数并分别逐行输出", [37]),
    ("scalar", "把数字 84 分别赋值给总和与次数两个变量并打印它们", [84]),
    ("triple", "给定三个分数 72、35、88，存入分数表后按顺序逐行输出", [72,35,88]),
    ("triple", "把分数 61、19、94 依次写入列表并逐行打印每个分值", [61,19,94]),
]
for kind, prompt, nums in cases:
    out = gen.generate(prompt, max_new_tokens=160)
    text = out.get("text") or ""
    code = extract_code(text)
    res = checker.check(code) if code.strip() else {"check_pass": False, "stdout": ""}
    stdout = res.get("stdout") or ""
    want = "\n".join(str(x) for x in nums) + "\n"
    ok = bool(res.get("check_pass")) and _norm_stdout(stdout) == _norm_stdout(want)
    print(json.dumps({"kind": kind, "ok": ok, "prompt": prompt, "code": code[:220], "stdout": stdout[:120], "want": want, "err": res.get("error", "")}, ensure_ascii=False))
