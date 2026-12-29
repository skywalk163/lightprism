# -*- coding: utf-8 -*-
"""T-1488: LightPrism 多步短解池合成与审计（12 族 × 330 = 3,960 唯一，零训练）。

依据 `reports/下一单变量训练预注册_2026-12.md` §3：为下一张单变量训练卡 SYN25-C
合成 12 个 L1 同构多步短解族（每族 330 条唯一），每条必须经过真 `InProcChecker`
验证且 `_norm_stdout(stdout)==_norm_stdout(expected_stdout)`，并对 ladder 220 题
做 AST/5-gram 零污染与 L1 60 题题面零完全相同审计。

用法：
    python scripts/build_compositional_short_pool.py --build --light-root G:/dswork/duan-light-merge/light-merge
    python scripts/build_compositional_short_pool.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LIGHT_ROOT = Path(r"G:\dswork\duan-light-merge\light-merge")
VOCAB_REL = "data/unified/vocab_4096.json"
FINGERPRINTS_REL = "data/eval/ladder/fingerprints.json"
L1_REL = "data/eval/ladder/L1.json"
OUT_SUMMARY = REPO / "reports" / "compositional_short_solutions_summary_2026-12.json"
DEFAULT_SEED = 20261112
PER_FAMILY = 330
TARGET_TOTAL = 3960
MAX_TOKENS = 480

FAMILIES = [
    "列表求和与最大差",
    "列表最小与最大",
    "列表最大与首次下标",
    "列表倒序求和加总和",
    "函数两参数相加再乘2",
    "函数多参数算术复用",
    "评级分档条件函数",
    "倒数累计双倍序列",
    "字符串循环累加与加倍",
    "字符串函数重复连接",
    "区间累加与校验函数",
    "平行列表姓名年龄",
]

# 独立于 L1 的变量/函数/字符串池，避免复制题面与参考解
WORDS = [
    "光束", "明代", "码农", "星图", "语料", "程序", "日志", "云朵", "风向", "月色",
    "清风", "青松", "白石", "红叶", "碧水", "金秋", "冬雪", "春芽", "夏雨", "晚霞",
    "书页", "灯塔", "航标", "地图", "笔记", "印章", "票根", "车票", "邮戳", "信封",
    "纸船", "风筝", "琴弦", "鼓点", "画笔", "颜料", "陶罐", "木勺", "竹篮", "布匹",
    "齿轮", "扳手", "螺丝", "钢板", "铜线", "磁铁", "电池", "电表", "水表", "气表",
    "稻穗", "麦浪", "菜园", "果园", "花园", "桥梁", "石阶", "小径", "码头", "港口",
]
PREFIXES = ["余下", "倒数", "还剩", "待数", "轮次", "计数"]
NAMES = [
    "小陈", "林晓", "周明", "吴桐", "高宇", "罗兰", "宋佳", "唐宁", "郑工", "孙悦",
    "马工", "何工", "梁工", "谢工", "许工", "邓超", "王工", "张三", "李四", "赵老师",
    "阿宁", "阿青", "阿白", "阿枫", "阿岚", "阿舟", "阿禾", "阿木", "阿川", "阿原",
]


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def normalized_code(code: str) -> str:
    return re.sub(r"\s+", " ", str(code or "")).strip()


def ast_hash_of(code: str) -> str:
    return hashlib.sha1(normalized_code(code).encode("utf-8")).hexdigest()[:16]


def ngrams5_of(code: str) -> set:
    flat = _norm_ws(normalized_code(code))
    if len(flat) < 5:
        return {flat} if flat else set()
    return {flat[i:i + 5] for i in range(len(flat) - 4)}


def normalize_prompt(text: str) -> str:
    return _norm_ws(str(text or ""))


def _lst(nums: List[int]) -> str:
    return "[" + ", ".join(str(x) for x in nums) + "]"


def _uniq_nums(rng: random.Random, k: int, lo: int, hi: int) -> List[int]:
    return rng.sample(range(lo, hi + 1), k)


# ---------------------------------------------------------------------------
# 12 个 L1 同构多步族：每个返回 (task, code, expected_stdout)
# ---------------------------------------------------------------------------
def _gen_f1(rng: random.Random) -> Tuple[str, str, str]:
    nums = [rng.randint(1, 90) for _ in range(rng.randint(4, 6))]
    arr = _lst(nums)
    s, m = sum(nums), max(nums)
    task = (f"给定数字序列 {arr}，用一个遍历循环算出累计和与峰值，"
            f"再依次输出累计和、峰值、累计和减峰值")
    code = (
        f"设 样列 为 {arr}\n"
        "设 总 为 0\n"
        "设 顶 为 样列[0]\n"
        "遍历 元 在 样列：\n"
        "  总 为 总 加 元\n"
        "  如果 元 大于 顶 那么：\n"
        "    顶 为 元\n"
        "打印 总\n"
        "打印 顶\n"
        "打印 总 减 顶\n"
    )
    return task, code, f"{s}\n{m}\n{s - m}\n"


def _gen_f2(rng: random.Random) -> Tuple[str, str, str]:
    nums = [rng.randint(2, 88) for _ in range(rng.randint(4, 6))]
    arr = _lst(nums)
    lo, hi = min(nums), max(nums)
    task = (f"对数列 {arr} 用一次遍历同时找出低值与高值，"
            f"随后输出低值、高值、高值减低值、高值乘低值")
    code = (
        f"设 样本 为 {arr}\n"
        "设 底 为 样本[0]\n"
        "设 顶 为 样本[0]\n"
        "遍历 元 在 样本：\n"
        "  如果 元 小于 底 那么：\n"
        "    底 为 元\n"
        "  如果 元 大于 顶 那么：\n"
        "    顶 为 元\n"
        "打印 底\n"
        "打印 顶\n"
        "打印 顶 减 底\n"
        "打印 顶 乘 底\n"
    )
    return task, code, f"{lo}\n{hi}\n{hi - lo}\n{hi * lo}\n"


def _gen_f3(rng: random.Random) -> Tuple[str, str, str]:
    nums = [rng.randint(3, 80) for _ in range(rng.randint(5, 7))]
    arr = _lst(nums)
    mx = max(nums)
    pos = nums.index(mx)
    cnt = sum(1 for x in nums if x > mx - 1)
    task = (f"在列表 {arr} 中找出峰值与它第一次出现的位置，"
            f"再统计有多少项大于峰值减 1，并输出峰值加位置")
    code = (
        f"设 数列 为 {arr}\n"
        "设 最值 为 数列[0]\n"
        "设 位置 为 0\n"
        "设 索引 为 0\n"
        "遍历 元素 在 数列：\n"
        "  如果 元素 大于 最值 那么：\n"
        "    最值 为 元素\n"
        "    位置 为 索引\n"
        "  索引 为 索引 加 1\n"
        "打印 最值\n"
        "打印 位置\n"
        "设 界 为 最值 减 1\n"
        "设 个数 为 0\n"
        "遍历 元素 在 数列：\n"
        "  如果 元素 大于 界 那么：\n"
        "    个数 为 个数 加 1\n"
        "打印 个数\n"
        "打印 最值 加 位置\n"
    )
    return task, code, f"{mx}\n{pos}\n{cnt}\n{mx + pos}\n"


def _gen_f4(rng: random.Random) -> Tuple[str, str, str]:
    nums = [rng.randint(2, 70) for _ in range(rng.randint(4, 6))]
    arr = _lst(nums)
    n = len(nums)
    s = sum(nums)
    out = [str(s)]
    out += [str(x) for x in reversed(nums)]
    out += [str(x + s) for x in nums]
    out += [str(nums[0])]
    task = (f"对列表 {arr} 先用遍历算总和，再把列表倒序逐行打印，"
            f"然后把每项加总和逐行打印，最后输出首项")
    code = (
        f"设 清单 为 {arr}\n"
        "设 总和 为 0\n"
        "遍历 数值 在 清单：\n"
        "  总和 为 总和 加 数值\n"
        "打印 总和\n"
        f"设 指针 为 {n - 1}\n"
        "当 指针 大于等于 0：\n"
        "  打印 清单[指针]\n"
        "  指针 为 指针 减 1\n"
        "设 步数 为 0\n"
        f"当 步数 小于 {n}：\n"
        "  打印 清单[步数] 加 总和\n"
        "  步数 为 步数 加 1\n"
        "打印 清单[0]\n"
    )
    return task, code, "\n".join(out) + "\n"


def _gen_f5(rng: random.Random) -> Tuple[str, str, str]:
    a, b = _uniq_nums(rng, 2, 5, 70)
    one = (a + b) * 2
    two = (b + a) * 2
    diff = one - two
    big = "前者大" if one > two else "后者大"
    s = one + two
    call2 = (one + two) * 2
    task = (f"写一个把两参数相加再乘 2 的函数，用 {a}、{b} 正反调用并输出两个结果，"
            f"再输出差、比较大小、两者之和以及用两结果再次调用的值")
    code = (
        "段落 折算(前, 后)：\n"
        "  设 和 为 前 加 后\n"
        "  返回 和 乘 2\n"
        f"设 一 为 折算({a}, {b})\n"
        f"设 二 为 折算({b}, {a})\n"
        "打印 一\n"
        "打印 二\n"
        "设 差 为 一 减 二\n"
        "打印 差\n"
        "如果 一 大于 二 那么：\n"
        "  打印 \"前者大\"\n"
        "否则：\n"
        "  打印 \"后者大\"\n"
        "打印 一 加 二\n"
        "打印 折算(一, 二)\n"
    )
    return task, code, f"{one}\n{two}\n{diff}\n{big}\n{s}\n{call2}\n"


def _gen_f6(rng: random.Random) -> Tuple[str, str, str]:
    a, b, c = _uniq_nums(rng, 3, 3, 45)
    one = a * b - c
    two = b * c - a
    task = (f"定义函数把前两参数相乘再减第三参数，用 ({a}, {b}, {c}) 与 ({b}, {c}, {a}) 调用，"
            f"依次输出两次结果、两者之和与两者之差")
    code = (
        "段落 混算(甲, 乙, 丙)：\n"
        "  设 积 为 甲 乘 乙\n"
        "  返回 积 减 丙\n"
        f"设 一 为 混算({a}, {b}, {c})\n"
        f"设 二 为 混算({b}, {c}, {a})\n"
        "打印 一\n"
        "打印 二\n"
        "打印 一 加 二\n"
        "打印 一 减 二\n"
    )
    return task, code, f"{one}\n{two}\n{one + two}\n{one - two}\n"


def _def_rating(score: int) -> str:
    if score >= 90:
        return "甲档"
    if score >= 60:
        return "乙档"
    return "丙档"


def _gen_f7(rng: random.Random) -> Tuple[str, str, str]:
    scores = [rng.randint(0, 100) for _ in range(3)]
    passed = sum(1 for s in scores if s >= 60)
    task = (f"写一个分档函数（90 分及以上为甲档、60 分及以上为乙档、其余为丙档），"
            f"对分数 {scores[0]}、{scores[1]}、{scores[2]} 逐项分档输出，并统计达标（≥60）人数")
    code = (
        "段落 评档(分)：\n"
        "  设 档 为 \"丙档\"\n"
        "  如果 分 大于等于 90 那么：\n"
        "    档 为 \"甲档\"\n"
        "  否则：\n"
        "    如果 分 大于等于 60 那么：\n"
        "      档 为 \"乙档\"\n"
        "  返回 档\n"
        f"设 分表 为 {_lst(scores)}\n"
        "设 合格 为 0\n"
        "遍历 分 在 分表：\n"
        "  打印 评档(分)\n"
        "  如果 分 大于等于 60 那么：\n"
        "    合格 为 合格 加 1\n"
        "打印 合格\n"
    )
    out = [_def_rating(s) for s in scores] + [str(passed)]
    return task, code, "\n".join(out) + "\n"


def _gen_f8(rng: random.Random) -> Tuple[str, str, str]:
    n = rng.randint(5, 18)
    pref = rng.choice(PREFIXES)
    step = rng.randint(1, 2)
    mult = rng.randint(2, 4)
    total = 0
    cur = n
    lines: List[str] = []
    while cur > 0:
        lines.append(pref)
        lines.append(str(cur))
        total += cur
        cur -= step
    lines.append(str(total))
    for v in range(1, n + 1):
        lines.append(str(v * mult))
    lines.append(str(total * mult))
    lines.append("完成")
    task = (f"从 {n} 起每次减 {step} 直到 0，每轮先输出「{pref}」再输出当前数，"
            f"累计后输出总和，再输出 1 到 {n} 的 {mult} 倍数，最后输出总和的 {mult} 倍与「完成」")
    code = (
        f"设 起 为 {n}\n"
        "设 计 为 起\n"
        "设 合计 为 0\n"
        "当 计 大于 0：\n"
        f"  打印 \"{pref}\"\n"
        "  打印 计\n"
        "  合计 为 合计 加 计\n"
        f"  计 为 计 减 {step}\n"
        "打印 合计\n"
        "设 序 为 1\n"
        "当 序 小于 起 加 1：\n"
        f"  打印 序 乘 {mult}\n"
        "  序 为 序 加 1\n"
        f"打印 合计 乘 {mult}\n"
        "打印 \"完成\"\n"
    )
    return task, code, "\n".join(lines) + "\n"


def _gen_f9(rng: random.Random) -> Tuple[str, str, str]:
    word = rng.choice(WORDS)
    rounds = rng.randint(3, 10)
    task = (f"用循环把「{word}」逐次拼到结果串并每轮输出一行，共 {rounds} 轮；"
            f"最后输出整串、整串加倍、以及整串再接一次「{word}」两次")
    lines: List[str] = []
    acc = ""
    for _ in range(rounds):
        acc += word
        lines.append(acc)
    lines.append(acc)
    lines.append(acc + acc)
    lines.append(acc + word)
    lines.append(acc + word)
    code = (
        f"设 词 为 \"{word}\"\n"
        "设 串 为 \"\"\n"
        "设 计 为 0\n"
        f"当 计 小于 {rounds}：\n"
        "  串 为 串 加 词\n"
        "  打印 串\n"
        "  计 为 计 加 1\n"
        "打印 串\n"
        "设 双串 为 串 加 串\n"
        "打印 双串\n"
        "打印 串 加 词\n"
        "打印 串 加 词\n"
    )
    return task, code, "\n".join(lines) + "\n"


def _gen_f10(rng: random.Random) -> Tuple[str, str, str]:
    word = rng.choice(WORDS)
    times = rng.randint(2, 8)
    rep = word * times
    task = (f"定义字符串连接函数；用它在主循环里把「{word}」重复拼接 {times} 遍，"
            f"依次输出重复结果、双联结果、以及两次双联的结果")
    code = (
        "段落 接词(甲, 乙)：\n"
        "  返回 甲 加 乙\n"
        f"设 底 为 \"{word}\"\n"
        "设 拼 为 \"\"\n"
        "设 序 为 0\n"
        f"当 序 小于 {times}：\n"
        "  拼 为 接词(拼, 底)\n"
        "  序 为 序 加 1\n"
        "打印 拼\n"
        "打印 接词(底, 底)\n"
        "打印 接词(接词(底, 底), 接词(底, 底))\n"
    )
    return task, code, f"{rep}\n{word * 2}\n{word * 4}\n"


def _gen_f11(rng: random.Random) -> Tuple[str, str, str]:
    start = rng.randint(1, 9)
    end = rng.randint(start + 4, 20)
    offset = rng.randint(0, 5)
    rng_list = list(range(start, end + 1))
    total = sum(rng_list)
    cnt = len(rng_list)
    chk = 1 if total == cnt * cnt + cnt + offset else 0
    task = (f"把从 {start} 到 {end} 的整数逐个累加，输出总和与个数，"
            f"再用函数核对「总和 = 个数乘个数加个数加 {offset}」并输出核对值，最后输出总和与个数的两倍")
    code = (
        "设 合计 为 0\n"
        "设 遍数 为 0\n"
        f"遍历 号 在 {_lst(rng_list)}：\n"
        "  合计 为 合计 加 号\n"
        "  遍数 为 遍数 加 1\n"
        "打印 合计\n"
        "打印 遍数\n"
        "段落 核对(值, 数, 差)：\n"
        "  设 期 为 数 乘 数 加 数 加 差\n"
        "  如果 值 等于 期 那么：\n"
        "    返回 1\n"
        "  返回 0\n"
        f"打印 核对(合计, 遍数, {offset})\n"
        "打印 合计 乘 2\n"
        "打印 遍数 乘 2\n"
    )
    return task, code, f"{total}\n{cnt}\n{chk}\n{total * 2}\n{cnt * 2}\n"


def _gen_f12(rng: random.Random) -> Tuple[str, str, str]:
    picks = rng.sample(NAMES, 3)
    ages = [rng.randint(20, 60) for _ in range(3)]
    names_lit = "[" + ", ".join(f'"{n}"' for n in picks) + "]"
    ages_lit = _lst(ages)
    total = sum(ages)
    lines: List[str] = []
    for n, age in zip(picks, ages):
        lines.append(n)
        lines.append(str(age * 2))
    lines.append(str(total))
    task = (f"姓名表 {picks} 与年龄表 {ages} 平行：定义折算函数把年龄乘 2，"
            f"用当循环逐人输出姓名一行、折算年龄一行，最后输出年龄合计")
    code = (
        "段落 折算(岁)：\n"
        "  返回 岁 乘 2\n"
        f"设 名册 为 {names_lit}\n"
        f"设 岁册 为 {ages_lit}\n"
        "设 序 为 0\n"
        "设 合计 为 0\n"
        "当 序 小于 3：\n"
        "  打印 名册[序]\n"
        "  打印 折算(岁册[序])\n"
        "  合计 为 合计 加 岁册[序]\n"
        "  序 为 序 加 1\n"
        "打印 合计\n"
    )
    return task, code, "\n".join(lines) + "\n"


GENERATORS = [_gen_f1, _gen_f2, _gen_f3, _gen_f4, _gen_f5, _gen_f6,
              _gen_f7, _gen_f8, _gen_f9, _gen_f10, _gen_f11, _gen_f12]


def generate_samples(seed: int = DEFAULT_SEED,
                     eval_index: Optional[Dict[str, Any]] = None,
                     l1_prompts_norm: Optional[set] = None,
                     per_family: int = PER_FAMILY) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """纯合成（不跑检查器）：返回 (candidates, stats)。候选去重 + 指纹过滤。"""
    rng = random.Random(int(seed))
    accepted: List[Dict[str, Any]] = []
    seen_codes: set = set()
    seen_tasks: set = set()
    seen_ast: set = set()
    rejected = Counter()
    attempted = 0
    stats_family: Dict[str, Dict[str, Any]] = {}
    for fidx, (fam, gen) in enumerate(zip(FAMILIES, GENERATORS)):
        got: List[Dict[str, Any]] = []
        fam_attempts = 0
        fam_rej = Counter()
        max_attempts = per_family * 80
        while len(got) < per_family and fam_attempts < max_attempts:
            fam_attempts += 1
            attempted += 1
            task, code, expected = gen(rng)
            if not expected.strip():
                fam_rej["empty_expected"] += 1
                continue
            if "\n\n" in expected or expected.count("\n") < 2:
                fam_rej["expected_shape"] += 1
                continue
            norm_task = normalize_prompt(task)
            if not re.search(r"[0-9]", task):
                fam_rej["no_operand"] += 1
                continue
            if norm_task in seen_tasks:
                fam_rej["dup_task"] += 1
                continue
            if l1_prompts_norm and norm_task in l1_prompts_norm:
                fam_rej["l1_prompt_exact"] += 1
                continue
            if code in seen_codes:
                fam_rej["dup_code"] += 1
                continue
            ah = ast_hash_of(code)
            if ah in seen_ast:
                fam_rej["dup_ast"] += 1
                continue
            if eval_index:
                if ah in eval_index["all_ast_hashes"]:
                    fam_rej["ast_hit"] += 1
                    continue
                grams = ngrams5_of(code)
                if grams & eval_index["all_grams"]:
                    fam_rej["5gram_hit"] += 1
                    continue
            rec = {
                "sample_id": f"T1488-{fidx + 1:02d}-{len(got) + 1:03d}",
                "family": fam,
                "task": task,
                "code": code,
                "expected_stdout": expected,
                "ast_hash": ah,
                "ngrams5": sorted(ngrams5_of(code)),
                "max_eval_overlap": 0.0,
            }
            got.append(rec)
            seen_codes.add(code)
            seen_tasks.add(norm_task)
            seen_ast.add(ah)
        if len(got) < per_family:
            stats_family[fam] = {"requested": per_family, "got": len(got),
                                 "attempts": fam_attempts, "rejected": dict(fam_rej),
                                 "ERROR": "insufficient_unique"}
        else:
            stats_family[fam] = {"requested": per_family, "got": len(got),
                                 "attempts": fam_attempts, "rejected": dict(fam_rej)}
        for c, v in fam_rej.items():
            rejected[c] += v
        accepted.extend(got)
    return accepted, {"attempted": attempted, "rejected": dict(rejected),
                      "family_stats": stats_family}


def _load_fingerprint_index(path: Path) -> Dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    items = list(doc.get("items") or [])
    grams_by_item = [set(x.get("ngrams5") or []) for x in items]
    inverted: Dict[str, List[int]] = defaultdict(list)
    for idx, grams in enumerate(grams_by_item):
        for g in grams:
            inverted[g].append(idx)
    return {
        "all_ast_hashes": {str(x.get("ast_hash") or "") for x in items},
        "all_grams": set().union(*grams_by_item) if grams_by_item else set(),
        "grams_by_item": grams_by_item,
        "inverted": inverted,
        "count": len(items),
    }


def _best_overlap(code: str, idx: Dict[str, Any]) -> float:
    grams = ngrams5_of(code)
    if not grams:
        return 0.0
    counts: Dict[int, int] = {}
    for g in grams:
        for i in index_list(idx, g):
            counts[i] = counts.get(i, 0) + 1
    if not counts:
        return 0.0
    i, hit = max(counts.items(), key=lambda kv: kv[1])
    denom = len(idx["grams_by_item"][i]) or 1
    return hit / denom


def index_list(idx: Dict[str, Any], g: str) -> List[int]:
    return list(idx["inverted"].get(g, ()))


def _load_l1_prompts_norm(repo: Path) -> set:
    p = repo / L1_REL
    if not p.is_file():
        return set()
    tasks = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(tasks, dict):
        tasks = tasks.get("tasks") or tasks.get("items") or []
    return {normalize_prompt(t.get("prompt", "")) for t in tasks if t.get("prompt")}


def _pct(sorted_vals: List[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * q))))
    return int(sorted_vals[idx])


def run_build(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(REPO / "src"))
    from lightprism.demo.eval_ladder import InProcChecker, _norm_stdout
    from lightprism.demo.train_demo import code_skeleton, load_demo_vocab

    t0 = time.time()
    light_root = Path(args.light_root)
    checker = InProcChecker(light_root)
    if not checker.available():
        print(f"ERROR light checker unavailable at {light_root}: {getattr(checker, '_error', '')}", file=sys.stderr)
        return 2
    print(f"[t1488] checker available at {light_root}", flush=True)
    vocab = load_demo_vocab(REPO / VOCAB_REL)
    idx = _load_fingerprint_index(REPO / FINGERPRINTS_REL)
    l1_prompts = _load_l1_prompts_norm(REPO)
    candidates, synth_stats = generate_samples(args.seed, idx, l1_prompts)
    print(f"[t1488] candidates={len(candidates)} attempted={synth_stats['attempted']} "
          f"rejected={synth_stats['rejected']}", flush=True)
    samples: List[Dict[str, Any]] = []
    verify_attempted = 0
    rejected_verify = 0
    for rec in candidates:
        verify_attempted += 1
        res = checker.check(rec["code"])
        stdout = res.get("stdout")
        ok = bool(res.get("check_pass")) and _norm_stdout(stdout) == _norm_stdout(rec["expected_stdout"])
        if not ok:
            rejected_verify += 1
            fam = rec["family"]
            fs = synth_stats["family_stats"].get(fam)
            if fs is not None:
                fs.setdefault("verify_failed", 0)
                fs["verify_failed"] += 1
            if rejected_verify <= 20:
                print(f"[t1488] VERIFY_FAIL {rec['sample_id']} {fam}: {res.get('error', 'stdout mismatch')} code={rec['code'][:120]!r}", flush=True)
            continue
        code = rec["code"]
        toks = len(vocab.encode(code))
        if toks > MAX_TOKENS:
            rejected_verify += 1
            continue
        sample = dict(rec)
        sample["code_tokens"] = toks
        sample["skeleton"] = code_skeleton(code)
        sample["evidence"] = {
            "ok": True,
            "backend": "inproc_checker",
            "check_pass": True,
            "stdout_match": True,
            "stdout_sha256": hashlib.sha256(str(stdout).encode("utf-8")).hexdigest(),
        }
        samples.append(sample)
        if len(samples) % 300 == 0:
            print(f"[t1488] verified {len(samples)}/{TARGET_TOTAL} elapsed {time.time()-t0:.1f}s", flush=True)
    print(f"[t1488] verified={len(samples)} verify_attempted={verify_attempted} rejected_verify={rejected_verify} elapsed {time.time()-t0:.1f}s", flush=True)

    # 组统计与闸门
    family_details: Dict[str, Dict[str, Any]] = {}
    fam_counts = Counter(s["family"] for s in samples)
    all_toks = sorted(int(s["code_tokens"]) for s in samples)
    for fam in FAMILIES:
        xs = [s for s in samples if s["family"] == fam]
        toks = sorted(int(s["code_tokens"]) for s in xs)
        family_details[fam] = {
            "n": len(xs),
            "contains": {
                kw: sum(1 for s in xs if kw in s["code"])
                for kw in ("段落", "遍历", "当 ", "如果", "打印")
            },
            "token_min": min(toks) if toks else 0,
            "token_p50": _pct(toks, 0.5),
            "token_max": max(toks) if toks else 0,
            "skeletons": len({s["skeleton"] for s in xs}),
        }
    para_fams = sum(1 for f in FAMILIES if family_details[f]["contains"]["段落"] > 0)
    trav_fams = sum(1 for f in FAMILIES if family_details[f]["contains"]["遍历"] > 0)
    samples_tok = {kw: sum(1 for s in samples if kw in s["code"])
                   for kw in ("段落", "遍历", "当 ", "如果", "打印")}
    ast_hits = sum(1 for s in samples if s["ast_hash"] in idx["all_ast_hashes"])
    gram_hits = sum(1 for s in samples if ngrams5_of(s["code"]) & idx["all_grams"])
    max_overlap = max((round(_best_overlap(s["code"], idx), 4) for s in samples), default=0.0)
    prompt_overlap = sum(1 for s in samples if normalize_prompt(s["task"]) in l1_prompts)
    unique_codes = len({s["code"] for s in samples})
    unique_ast = len({s["ast_hash"] for s in samples})
    # canonical sha of samples only
    canon = hashlib.sha256()
    for s in sorted(samples, key=lambda x: x["sample_id"]):
        canon.update((s["sample_id"] + "\0" + s["family"] + "\0" + s["task"] + "\0" +
                      s["code"] + "\0" + s["expected_stdout"]).encode("utf-8"))
    gates = {
        "total_unique": {"target": TARGET_TOTAL, "actual": len(samples), "pass": len(samples) == TARGET_TOTAL and unique_codes == TARGET_TOTAL},
        "per_family_330": {"target": PER_FAMILY, "min_actual": min(fam_counts.values()) if fam_counts else 0,
                           "max_actual": max(fam_counts.values()) if fam_counts else 0,
                           "pass": all(fam_counts.get(f) == PER_FAMILY for f in FAMILIES)},
        "verify_pass_rate": {"target": 1.0, "actual": round(len(samples) / verify_attempted, 4) if verify_attempted else 0.0,
                             "pass": verify_attempted > 0 and len(samples) == verify_attempted and all(s["evidence"]["ok"] for s in samples)},
        "paragraph_families_ge_6": {"target": 6, "actual": para_fams, "pass": para_fams >= 6},
        "traversal_families_ge_6": {"target": 6, "actual": trav_fams, "pass": trav_fams >= 6},
        "token_max_le_480": {"target": MAX_TOKENS, "actual": max(all_toks) if all_toks else 0,
                              "pass": bool(all_toks) and max(all_toks) <= MAX_TOKENS},
        "token_max_le_240": {"target": 240, "actual": max(all_toks) if all_toks else 0,
                              "pass": bool(all_toks) and max(all_toks) <= 240},
        "ast_hit_zero": {"target": 0, "actual": ast_hits, "pass": ast_hits == 0},
        "5gram_hit_zero": {"target": 0, "actual": gram_hits, "pass": gram_hits == 0},
        "max_eval_overlap_zero": {"target": 0.0, "actual": max_overlap, "pass": max_overlap == 0.0},
        "l1_prompt_exact_zero": {"target": 0, "actual": prompt_overlap, "pass": prompt_overlap == 0},
    }
    # 目标项（非阻塞）：p50≤120 是给 480 预算留余量的目标值；未达如实记录偏差，不伪造 pass
    targets = {
        "token_p50_le_120": {"target": 120, "actual": _pct(all_toks, 0.5),
                              "met": bool(all_toks) and _pct(all_toks, 0.5) <= 120,
                              "note": "目标值；未达不阻断数据闸门，但必须在审计报告如实写明"},
    }
    skel_counts = Counter(s["skeleton"] for s in samples)
    skeleton_groups = len(skel_counts)
    single_skeleton_share = round(max(skel_counts.values()) / len(samples), 4) if samples else 1.0
    verdict = "pass" if all(g["pass"] for g in gates.values()) else "fail"
    summary = {
        "schema_version": 1,
        "task": "T-1488",
        "title": "LightPrism 多步短解池合成与审计（12 族 × 330，零训练）",
        "generated_at": "2026-12-29",
        "seed": int(args.seed),
        "verdict": verdict,
        "target_total": TARGET_TOTAL,
        "per_family": PER_FAMILY,
        "unique": unique_codes,
        "unique_ast": unique_ast,
        "verify_attempted": verify_attempted,
        "verify_ok": len(samples),
        "verify_pass_rate": round(len(samples) / verify_attempted, 4) if verify_attempted else 0.0,
        "rejected_verify": rejected_verify,
        "families": FAMILIES,
        "family_details": family_details,
        "constructs": {
            "paragraph_families": para_fams,
            "traversal_families": trav_fams,
            "samples_with": samples_tok,
        },
        "token_len": {
            "min": min(all_toks) if all_toks else 0,
            "p50": _pct(all_toks, 0.5),
            "p90": _pct(all_toks, 0.9),
            "max": max(all_toks) if all_toks else 0,
        },
        "fingerprint": {
            "eval_items": idx["count"],
            "ast_hit_samples": ast_hits,
            "literal_5gram_hit_samples": gram_hits,
            "max_eval_overlap": max_overlap,
            "l1_prompt_exact_overlap": prompt_overlap,
        },
        "gates": gates,
        "targets": targets,
        "skeleton_groups": skeleton_groups,
        "single_skeleton_share": single_skeleton_share,
        "build_sha256": canon.hexdigest(),
        "attempted": synth_stats["attempted"],
        "rejected_synth": synth_stats["rejected"],
        "family_attempts": {f: synth_stats["family_stats"][f]["attempts"] for f in FAMILIES},
        "samples": samples,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, ensure_ascii=False, indent=1) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"[t1488] wrote {out} bytes={len(text.encode('utf-8'))} verdict={verdict} "
          f"n={len(samples)} token_p50={_pct(all_toks,0.5)} max={max(all_toks) if all_toks else 0} "
          f"para_fams={para_fams} trav_fams={trav_fams} ast_hit={ast_hits} gram_hit={gram_hits} "
          f"elapsed={time.time()-t0:.1f}s flush", flush=True)
    return 0 if verdict == "pass" else 1


def validate_summary(doc: Dict[str, Any], repo: Path = REPO) -> Dict[str, Any]:
    assert doc.get("task") == "T-1488", f"task != T-1488: {doc.get('task')}"
    assert doc.get("seed") == DEFAULT_SEED
    assert doc.get("verdict") == "pass", f"verdict != pass: {doc.get('verdict')}"
    samples = doc.get("samples") or []
    assert len(samples) == TARGET_TOTAL == 3960, f"samples={len(samples)}"
    fams = doc.get("families") or []
    assert fams == FAMILIES and len(fams) == 12, "families 与预注册 12 族不一致"
    assert len({s.get("sample_id") for s in samples}) == 3960
    assert len({s.get("code") for s in samples}) == 3960
    assert len({s.get("ast_hash") for s in samples}) == 3960
    counts = Counter(s.get("family") for s in samples)
    assert all(counts.get(f) == 330 for f in FAMILIES), f"family counts not 330: {dict(counts)}"
    required = ("sample_id", "family", "task", "code", "expected_stdout", "code_tokens",
                "ast_hash", "skeleton", "ngrams5", "max_eval_overlap", "evidence")
    for s in samples:
        for k in required:
            assert k in s, f"{s.get('sample_id')} 缺字段 {k}"
        assert re.search(r"[0-9]", s["task"]), f"{s.get('sample_id')} task 无操作数"
        assert len(s["expected_stdout"].strip().splitlines()) >= 3, f"{s.get('sample_id')} 输出行数过少"
        assert 1 <= int(s["code_tokens"]) <= MAX_TOKENS, f"{s.get('sample_id')} tokens={s['code_tokens']}"
        assert s["ast_hash"] == ast_hash_of(s["code"]), f"{s.get('sample_id')} ast_hash 不一致"
        assert set(s["ngrams5"]) == ngrams5_of(s["code"]), f"{s.get('sample_id')} ngrams5 不一致"
        assert s["max_eval_overlap"] == 0.0
        ev = s["evidence"]
        assert ev.get("ok") is True and ev.get("backend") == "inproc_checker"
        assert ev.get("check_pass") is True and ev.get("stdout_match") is True
        assert ev.get("stdout_sha256") == hashlib.sha256(s["expected_stdout"].encode("utf-8")).hexdigest()

    idx = _load_fingerprint_index(repo / FINGERPRINTS_REL)
    ast_hits = sum(1 for s in samples if s["ast_hash"] in idx["all_ast_hashes"])
    gram_hits = sum(1 for s in samples if ngrams5_of(s["code"]) & idx["all_grams"])
    max_overlap = max((round(_best_overlap(s["code"], idx), 4) for s in samples), default=0.0)
    assert ast_hits == 0 and gram_hits == 0 and max_overlap == 0.0
    l1_prompts = _load_l1_prompts_norm(repo)
    prompt_overlap = sum(1 for s in samples if normalize_prompt(s["task"]) in l1_prompts)
    assert prompt_overlap == 0
    fp = doc.get("fingerprint") or {}
    assert fp.get("ast_hit_samples") == 0 and fp.get("literal_5gram_hit_samples") == 0
    assert fp.get("max_eval_overlap") == 0.0 and fp.get("l1_prompt_exact_overlap") == 0

    fam_detail = doc.get("family_details") or {}
    para_fams = sum(1 for f in FAMILIES if (fam_detail.get(f, {}).get("contains") or {}).get("段落", 0) > 0)
    trav_fams = sum(1 for f in FAMILIES if (fam_detail.get(f, {}).get("contains") or {}).get("遍历", 0) > 0)
    assert para_fams >= 6 and trav_fams >= 6, f"para_fams={para_fams} trav_fams={trav_fams}"
    assert doc["constructs"]["paragraph_families"] == para_fams
    assert doc["constructs"]["traversal_families"] == trav_fams
    toks = sorted(int(s["code_tokens"]) for s in samples)
    p50 = _pct(toks, 0.5)
    assert toks[-1] <= 240, f"tokens max={toks[-1]} 超过 240"
    assert doc["token_len"]["p50"] == p50 and doc["token_len"]["max"] == toks[-1]
    gates = doc.get("gates") or {}
    assert gates and all(g.get("pass") is True for g in gates.values()), "gates 未全过"
    targets = doc.get("targets") or {}
    tgt_p50 = targets.get("token_p50_le_120") or {}
    assert tgt_p50.get("actual") == p50, "targets.token_p50_le_120.actual 与 token_len.p50 不一致"
    assert tgt_p50.get("met") == (p50 <= 120), "targets.token_p50_le_120.met 与实测不一致"
    skels = Counter(s["skeleton"] for s in samples)
    assert doc.get("skeleton_groups") == len(skels)
    assert abs(float(doc.get("single_skeleton_share")) - max(skels.values()) / len(samples)) <= 1e-4
    # canonical build sha
    canon = hashlib.sha256()
    for s in sorted(samples, key=lambda x: x["sample_id"]):
        canon.update((s["sample_id"] + "\0" + s["family"] + "\0" + s["task"] + "\0" +
                      s["code"] + "\0" + s["expected_stdout"]).encode("utf-8"))
    assert doc["build_sha256"] == canon.hexdigest()
    return {"n": len(samples), "para_fams": para_fams, "trav_fams": trav_fams,
            "p50": p50, "max": toks[-1], "ast_hit": ast_hits, "gram_hit": gram_hits,
            "prompt_overlap": prompt_overlap}


def selftest(repo: Path = REPO) -> None:
    out = repo / "reports" / "compositional_short_solutions_summary_2026-12.json"
    assert out.is_file(), f"缺少 {out}"
    doc = json.loads(out.read_text(encoding="utf-8"))
    res = validate_summary(doc, repo)
    # 生成器确定性小样例（不跑 checker）
    idx = _load_fingerprint_index(repo / FINGERPRINTS_REL)
    l1p = _load_l1_prompts_norm(repo)
    a, _ = generate_samples(DEFAULT_SEED, idx, l1p, per_family=3)
    b, _ = generate_samples(DEFAULT_SEED, idx, l1p, per_family=3)
    assert [(x["family"], x["task"], x["code"], x["expected_stdout"]) for x in a] == \
           [(x["family"], x["task"], x["code"], x["expected_stdout"]) for x in b]
    assert len(a) == 36
    print(f"SELFTEST OK T-1488: n={res['n']} families=12 paragraph_families={res['para_fams']} "
          f"traversal_families={res['trav_fams']} token_p50={res['p50']} token_max={res['max']} "
          f"ast_hit=0 5gram_hit=0 max_eval_overlap=0.0 l1_prompt_exact=0")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1488 多步短解池合成与审计")
    ap.add_argument("--selftest", action="store_true", help="纯 CPU 校验冻结 summary（默认）")
    ap.add_argument("--build", action="store_true", help="真构建（需要 light 编译器根目录）")
    ap.add_argument("--light-root", default=str(DEFAULT_LIGHT_ROOT))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default=str(OUT_SUMMARY))
    args = ap.parse_args(argv)
    if args.build:
        return run_build(args)
    selftest(REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())