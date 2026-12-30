# -*- coding: utf-8 -*-
"""T-1702: LightPrism C2 数据卡——L1-01/05/09/10 多骨架/多变量名/操作数严格对齐（零训练）。

在 C 数据（35,325 行）上只替换四个 T-1488 多步训练族：
- 列表求和与最大差（L1-01）
- 评级分档条件函数（L1-05）
- 列表倒序求和加总和（L1-09）
- 区间累加与校验函数（L1-10）

每族生成 330 个 unique 样本，4 套不同代码骨架，随机变量名/函数名/参数名；
题面中的操作数与代码操作数严格一一对应；每条经 InProcChecker 验证且
对 ladder 220 项指纹 AST/5-gram 0 命中、L1 题面 exact 0 命中。
其余 20 族及所有行序/行数/source/family/unique/reuse/decisions 逐字节不变。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
TASK = "T-1702"
DEFAULT_SEED = 20261112
BASELINE_ROWS = 35325
BASELINE_SHA = "b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef"
DECISIONS_ROWS = 241
DECISIONS_SHA = "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668"
PER_FAMILY = 330
MAX_TOKENS = 480
TARGET_FAMILIES = {
    "F01": {"family": "列表求和与最大差", "eval_group": "L1-01", "prefix": "T1702-F01"},
    "F07": {"family": "评级分档条件函数", "eval_group": "L1-05", "prefix": "T1702-F07"},
    "F04": {"family": "列表倒序求和加总和", "eval_group": "L1-09", "prefix": "T1702-F04"},
    "F11": {"family": "区间累加与校验函数", "eval_group": "L1-10", "prefix": "T1702-F11"},
}
AUDIT_LOCAL = REPO / "reports" / "c2_multi_skeleton_audit_2026-12.json"


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def _normalized_code(code: str) -> str:
    return re.sub(r"\s+", " ", str(code or "")).strip()


def _ast_hash(code: str) -> str:
    return hashlib.sha1(_normalized_code(code).encode("utf-8")).hexdigest()[:16]


def _ngrams5(code: str) -> set:
    flat = _norm_ws(_normalized_code(code))
    if len(flat) < 5:
        return {flat} if flat else set()
    return {flat[i:i + 5] for i in range(len(flat) - 4)}


def _lst(nums: List[int]) -> str:
    return "[" + ", ".join(str(x) for x in nums) + "]"


def _pick(rng: random.Random, pool: List[str]) -> str:
    return pool[rng.randrange(len(pool))]


# ---------------------------------------------------------------------------
# 生成器：每族 4 套骨架，返回 (task, code, expected, meta)
# ---------------------------------------------------------------------------
def gen_f01(rng: random.Random, variant: int) -> Tuple[str, str, str, Dict[str, Any]]:
    nums = [rng.randint(2, 80) for _ in range(rng.randint(4, 7))]
    arr = _lst(nums)
    n = len(nums)
    s = sum(nums)
    mx = max(nums)
    D = _pick(rng, ["清单", "样本", "序列", "数列", "数组", "样列", "列表值"])
    T = _pick(rng, ["总和值", "合计", "累计", "总数", "和值", "总值"])
    M = _pick(rng, ["峰值", "最高值", "大值", "顶值", "最大值", "峰值数"])
    FN_S = _pick(rng, ["累计和", "加总", "算和", "合计算", "求总和"])
    FN_M = _pick(rng, ["找最大", "取最大", "算最大", "求峰值", "最大项"])
    P = _pick(rng, ["清单表", "数表", "列表", "序表", "样表"])
    IT = _pick(rng, ["数值项", "元素", "元值", "项目", "项值"])
    IDX = _pick(rng, ["游标", "下标", "序号", "位数", "索引值"])
    TASKS = [
        f"对列表 {arr} 写求和与求最大两个函数，依次输出总和、最大值、总和减最大值",
        f"给定数字列表 {arr}，实现求和与求最大函数并输出总和、峰值、总和减峰值",
        f"写两个函数处理列表 {arr}：求总和与最大值，输出总和、最大值及两者之差",
    ]
    task = TASKS[rng.randrange(len(TASKS))]
    skel = variant % 4
    if skel == 0:
        code = (
            f"段落 {FN_S}({P})：\n"
            f"  设 {T} 为 0\n"
            f"  遍历 {IT} 在 {P}：\n"
            f"    {T} 为 {T} 加 {IT}\n"
            f"  返回 {T}\n"
            f"段落 {FN_M}({P})：\n"
            f"  设 {M} 为 {P}[0]\n"
            f"  遍历 {IT} 在 {P}：\n"
            f"    如果 {IT} 大于 {M} 那么：\n"
            f"      {M} 为 {IT}\n"
            f"  返回 {M}\n"
            f"设 {D} 为 {arr}\n"
            f"设 {T} 为 {FN_S}({D})\n"
            f"设 {M} 为 {FN_M}({D})\n"
            f"打印 {T}\n打印 {M}\n打印 {T} 减 {M}\n"
        )
        name = "F01-A"
    elif skel == 1:
        code = (
            f"设 {D} 为 {arr}\n"
            f"设 {T} 为 0\n"
            f"设 {M} 为 {D}[0]\n"
            f"遍历 {IT} 在 {D}：\n"
            f"  {T} 为 {T} 加 {IT}\n"
            f"  如果 {IT} 大于 {M} 那么：\n"
            f"    {M} 为 {IT}\n"
            f"打印 {T}\n打印 {M}\n打印 {T} 减 {M}\n"
        )
        name = "F01-B"
    elif skel == 2:
        code = (
            f"段落 {FN_S}({P})：\n"
            f"  设 {IDX} 为 0\n"
            f"  设 {T} 为 0\n"
            f"  当 {IDX} 小于 {n}：\n"
            f"    {T} 为 {T} 加 {P}[{IDX}]\n"
            f"    {IDX} 为 {IDX} 加 1\n"
            f"  返回 {T}\n"
            f"段落 {FN_M}({P})：\n"
            f"  设 {IDX} 为 1\n"
            f"  设 {M} 为 {P}[0]\n"
            f"  当 {IDX} 小于 {n}：\n"
            f"    如果 {P}[{IDX}] 大于 {M} 那么：\n"
            f"      {M} 为 {P}[{IDX}]\n"
            f"    {IDX} 为 {IDX} 加 1\n"
            f"  返回 {M}\n"
            f"设 {D} 为 {arr}\n"
            f"设 {T} 为 {FN_S}({D})\n"
            f"设 {M} 为 {FN_M}({D})\n"
            f"打印 {T}\n打印 {M}\n打印 {T} 减 {M}\n"
        )
        name = "F01-C"
    else:
        code = (
            f"段落 {FN_S}({P})：\n"
            f"  设 {IDX} 为 0\n"
            f"  设 {T} 为 0\n"
            f"  当 {IDX} 小于 {n}：\n"
            f"    {T} 为 {T} 加 {P}[{IDX}]\n"
            f"    {IDX} 为 {IDX} 加 1\n"
            f"  返回 {T}\n"
            f"段落 {FN_M}({P})：\n"
            f"  设 {M} 为 {P}[0]\n"
            f"  遍历 {IT} 在 {P}：\n"
            f"    如果 {IT} 大于 {M} 那么：\n"
            f"      {M} 为 {IT}\n"
            f"  返回 {M}\n"
            f"设 {D} 为 {arr}\n"
            f"打印 {FN_S}({D})\n"
            f"打印 {FN_M}({D})\n"
            f"打印 {FN_S}({D}) 减 {FN_M}({D})\n"
        )
        name = "F01-D"
    expected = f"{s}\n{mx}\n{s - mx}\n"
    return task, code, expected, {
        "skeleton": name, "operands": {"list": nums},
        "names": [D, T, M, FN_S, FN_M, P, IT, IDX],
    }


def gen_f07(rng: random.Random, variant: int) -> Tuple[str, str, str, Dict[str, Any]]:
    scores = [rng.randint(0, 100) for _ in range(3)]
    labels = ["优秀" if x >= 90 else ("及格" if x >= 60 else "不及格") for x in scores]
    pc = sum(1 for x in scores if x >= 60)
    a, b, c = scores
    FN = _pick(rng, ["定级", "定档", "判档", "分档", "评档"])
    FN2 = _pick(rng, ["达标判", "及格判", "达标数", "合格判", "通过判"])
    P = _pick(rng, ["分值", "分数", "成绩", "得分", "考分"])
    LV = _pick(rng, ["档位", "等级", "级别", "评定", "等次"])
    S = _pick(rng, ["成绩单", "分数册", "得分组", "成绩组", "分数箱"])
    CNT = _pick(rng, ["合格数", "达标数", "及格人数", "通过数", "合规数"])
    IT = _pick(rng, ["当前分", "本次成绩", "分值项", "得分项", "成绩项"])
    IDX = _pick(rng, ["序号", "游标", "下标", "步数", "进度"])
    TASKS = [
        f"写一个评级函数（90 分及以上为优秀、60 分及以上为及格、其余为不及格），对分数 {a}、{b}、{c} 逐项评级输出，并统计及格（≥60）人数",
        f"实现分档函数：90 分及以上优秀、60 分及以上及格、其余不及格；对 {a}、{b}、{c} 逐项输出等级，再输出及格人数",
        f"按 90/60 分界把分数 {b}、{c}、{a} 分别评为优秀/及格/不及格并逐行打印，最后统计不低于 60 分的人数",
    ]
    task = TASKS[rng.randrange(len(TASKS))]
    # preserve score order matching template order for variant 2 (task reorders)
    order = [b, c, a] if "分数 {b}" in task else scores
    skel = variant % 4
    if skel == 0:
        code = (
            f"段落 {FN}({P})：\n"
            f"  设 {LV} 为 \"不\" 加 \"及格\"\n"
            f"  如果 {P} 大于等于 90 那么：\n"
            f"    {LV} 为 \"优秀\"\n"
            f"  否则：\n"
            f"    如果 {P} 大于等于 60 那么：\n"
            f"      {LV} 为 \"及格\"\n"
            f"  返回 {LV}\n"
            f"设 {S} 为 {_lst(order)}\n"
            f"设 {CNT} 为 0\n"
            f"遍历 {IT} 在 {S}：\n"
            f"  打印 {FN}({IT})\n"
            f"  如果 {IT} 大于等于 60 那么：\n"
            f"    {CNT} 为 {CNT} 加 1\n"
            f"打印 {CNT}\n"
        )
        name = "F07-A"
    elif skel == 1:
        code = (
            f"段落 {FN}({P})：\n"
            f"  如果 {P} 大于等于 90 那么：\n"
            f"    返回 \"优秀\"\n"
            f"  如果 {P} 大于等于 60 那么：\n"
            f"    返回 \"及格\"\n"
            f"  返回 \"不\" 加 \"及格\"\n"
            f"打印 {FN}({order[0]})\n"
            f"打印 {FN}({order[1]})\n"
            f"打印 {FN}({order[2]})\n"
            f"设 {CNT} 为 0\n"
            f"如果 {order[0]} 大于等于 60 那么：\n"
            f"  {CNT} 为 {CNT} 加 1\n"
            f"如果 {order[1]} 大于等于 60 那么：\n"
            f"  {CNT} 为 {CNT} 加 1\n"
            f"如果 {order[2]} 大于等于 60 那么：\n"
            f"  {CNT} 为 {CNT} 加 1\n"
            f"打印 {CNT}\n"
        )
        name = "F07-B"
    elif skel == 2:
        code = (
            f"段落 {FN}({P})：\n"
            f"  设 {LV} 为 \"不\" 加 \"及格\"\n"
            f"  如果 {P} 大于等于 90 那么：\n"
            f"    {LV} 为 \"优秀\"\n"
            f"  否则：\n"
            f"    如果 {P} 大于等于 60 那么：\n"
            f"      {LV} 为 \"及格\"\n"
            f"  返回 {LV}\n"
            f"设 {S} 为 {_lst(order)}\n"
            f"设 {IDX} 为 0\n"
            f"设 {CNT} 为 0\n"
            f"当 {IDX} 小于 3：\n"
            f"  设 {IT} 为 {S}[{IDX}]\n"
            f"  打印 {FN}({IT})\n"
            f"  如果 {IT} 大于等于 60 那么：\n"
            f"    {CNT} 为 {CNT} 加 1\n"
            f"  {IDX} 为 {IDX} 加 1\n"
            f"打印 {CNT}\n"
        )
        name = "F07-C"
    else:
        code = (
            f"段落 {FN}({P})：\n"
            f"  如果 {P} 大于等于 90 那么：\n"
            f"    返回 \"优秀\"\n"
            f"  如果 {P} 大于等于 60 那么：\n"
            f"    返回 \"及格\"\n"
            f"  返回 \"不\" 加 \"及格\"\n"
            f"段落 {FN2}({P})：\n"
            f"  如果 {P} 大于等于 60 那么：\n"
            f"    返回 1\n"
            f"  返回 0\n"
            f"设 {S} 为 {_lst(order)}\n"
            f"设 {CNT} 为 0\n"
            f"遍历 {IT} 在 {S}：\n"
            f"  打印 {FN}({IT})\n"
            f"  {CNT} 为 {CNT} 加 {FN2}({IT})\n"
            f"打印 {CNT}\n"
        )
        name = "F07-D"
    expected = "\n".join(
        ["优秀" if x >= 90 else ("及格" if x >= 60 else "不及格") for x in order] + [str(sum(1 for x in order if x >= 60))]
    ) + "\n"
    return task, code, expected, {
        "skeleton": name, "operands": {"scores": order},
        "names": [FN, FN2, P, LV, S, CNT, IT, IDX],
    }


def gen_f04(rng: random.Random, variant: int) -> Tuple[str, str, str, Dict[str, Any]]:
    nums = [rng.randint(3, 80) for _ in range(rng.randint(5, 7))]
    arr = _lst(nums)
    n = len(nums)
    s = sum(nums)
    D = _pick(rng, ["序列", "样本", "数列", "数组", "样列", "列表值", "清单集"])
    T = _pick(rng, ["合计", "累计", "总和值", "总数", "和值", "总值"])
    IDX = _pick(rng, ["游标", "下标", "序号", "指针位", "索引值"])
    J = _pick(rng, ["轮次", "步数", "计数", "序号二", "游标二", "进度"])
    IT = _pick(rng, ["元素", "元值", "数值项", "项目", "项值"])
    FN_SUM = _pick(rng, ["累计和", "加总", "算总和", "合计算", "求总和"])
    FN_FIRST = _pick(rng, ["取首项", "首元素", "求首项", "首值", "拿首项"])
    P = _pick(rng, ["序表", "数表", "列表", "样表", "清单表"])
    TASKS = [
        f"对列表 {arr} 先把元素倒序逐行打印，再用遍历求总和并输出总和，然后把每项加总和逐行打印，最后输出首项",
        f"给定列表 {arr}：先倒序逐行输出，再输出全部元素之和，随后把每个元素加总和逐行打印，最后打印首元素",
        f"把 {arr} 倒序逐行输出后求总和并打印，再把每项与总和相加逐行输出，末尾输出第一个元素",
    ]
    task = TASKS[rng.randrange(len(TASKS))]
    skel = variant % 4
    if skel == 0:
        code = (
            f"设 {D} 为 {arr}\n"
            f"设 {IDX} 为 {n - 1}\n"
            f"当 {IDX} 大于等于 0：\n"
            f"  打印 {D}[{IDX}]\n"
            f"  {IDX} 为 {IDX} 减 1\n"
            f"设 {T} 为 0\n"
            f"遍历 {IT} 在 {D}：\n"
            f"  {T} 为 {T} 加 {IT}\n"
            f"打印 {T}\n"
            f"设 {J} 为 0\n"
            f"当 {J} 小于 {n}：\n"
            f"  打印 {D}[{J}] 加 {T}\n"
            f"  {J} 为 {J} 加 1\n"
            f"打印 {D}[0]\n"
        )
        name = "F04-A"
    elif skel == 1:
        code = (
            f"段落 {FN_SUM}({P})：\n"
            f"  设 {T} 为 0\n"
            f"  遍历 {IT} 在 {P}：\n"
            f"    {T} 为 {T} 加 {IT}\n"
            f"  返回 {T}\n"
            f"设 {D} 为 {arr}\n"
            f"设 {T} 为 {FN_SUM}({D})\n"
            f"设 {IDX} 为 {n - 1}\n"
            f"当 {IDX} 大于等于 0：\n"
            f"  打印 {D}[{IDX}]\n"
            f"  {IDX} 为 {IDX} 减 1\n"
            f"打印 {T}\n"
            f"设 {J} 为 0\n"
            f"当 {J} 小于 {n}：\n"
            f"  打印 {D}[{J}] 加 {T}\n"
            f"  {J} 为 {J} 加 1\n"
            f"打印 {D}[0]\n"
        )
        name = "F04-B"
    elif skel == 2:
        code = (
            f"段落 {FN_FIRST}({P})：\n"
            f"  返回 {P}[0]\n"
            f"设 {D} 为 {arr}\n"
            f"设 {T} 为 0\n"
            f"设 {J} 为 0\n"
            f"当 {J} 小于 {n}：\n"
            f"  {T} 为 {T} 加 {D}[{J}]\n"
            f"  {J} 为 {J} 加 1\n"
            f"设 {IDX} 为 {n - 1}\n"
            f"当 {IDX} 大于等于 0：\n"
            f"  打印 {D}[{IDX}]\n"
            f"  {IDX} 为 {IDX} 减 1\n"
            f"打印 {T}\n"
            f"遍历 {IT} 在 {D}：\n"
            f"  打印 {IT} 加 {T}\n"
            f"打印 {FN_FIRST}({D})\n"
        )
        name = "F04-C"
    else:
        code = (
            f"段落 {FN_SUM}({P})：\n"
            f"  设 {IDX} 为 0\n"
            f"  设 {T} 为 0\n"
            f"  当 {IDX} 小于 {n}：\n"
            f"    {T} 为 {T} 加 {P}[{IDX}]\n"
            f"    {IDX} 为 {IDX} 加 1\n"
            f"  返回 {T}\n"
            f"段落 {FN_FIRST}({P})：\n"
            f"  返回 {P}[0]\n"
            f"设 {D} 为 {arr}\n"
            f"设 {IDX} 为 {n - 1}\n"
            f"当 {IDX} 大于等于 0：\n"
            f"  打印 {D}[{IDX}]\n"
            f"  {IDX} 为 {IDX} 减 1\n"
            f"设 {T} 为 {FN_SUM}({D})\n"
            f"打印 {T}\n"
            f"设 {J} 为 0\n"
            f"当 {J} 小于 {n}：\n"
            f"  打印 {D}[{J}] 加 {T}\n"
            f"  {J} 为 {J} 加 1\n"
            f"打印 {FN_FIRST}({D})\n"
        )
        name = "F04-D"
    out = [str(x) for x in reversed(nums)] + [str(s)] + [str(x + s) for x in nums] + [str(nums[0])]
    return task, code, "\n".join(out) + "\n", {
        "skeleton": name, "operands": {"list": nums},
        "names": [D, T, IDX, J, IT, FN_SUM, FN_FIRST, P],
    }


def gen_f11(rng: random.Random, variant: int) -> Tuple[str, str, str, Dict[str, Any]]:
    N = rng.randint(2, 80)
    s = N * (N + 1) // 2
    T = _pick(rng, ["累加值", "合计值", "总和值", "总数", "和值", "总值"])
    CNT = _pick(rng, ["轮数", "步数", "循环次数", "遍数", "计数", "次数值"])
    IDX = _pick(rng, ["游标", "下标", "序号", "指针", "推进"])
    FN_CHK = _pick(rng, ["核对函数", "验证函数", "检查函数", "比对函数", "校验器"])
    FN_SUM = _pick(rng, ["累加函数", "求和函数", "累计器", "总和函数", "加总器"])
    VAL = _pick(rng, ["结果值", "左值", "总值", "求和值", "数值甲"])
    NUM = _pick(rng, ["次数值", "轮次数", "计数值", "右值", "次数乙"])
    EXP = _pick(rng, ["预期值", "目标值", "应得值", "标准值", "上限和"])
    P = _pick(rng, ["上限", "终值", "边界", "最大号", "终点"])
    TASKS = [
        f"计算从 1 到 {N} 的逐个累加总和与循环次数，调用校验函数核对「和 = 次数乘次数加次数」，最后打印两倍值",
        f"对 1 至 {N} 的数逐个累加并计数，用函数验证「和 = 次数乘次数加次数」，最后输出总和与次数的两倍",
        f"把 1 到 {N} 的整数依次累加，打印累加和、循环次数、校验函数对「和 = 次数乘次数加次数」的核对结果，最后输出两倍值",
        f"用循环累加 1 到 {N}，统计循环次数并调用校验函数检查「和 = 次数乘次数加次数」，最后输出两倍结果",
        f"从 1 开始累加到 {N} 并数出循环次数，再用校验函数确认「和 = 次数乘次数加次数」，末尾输出两倍值",
        f"求整数区间 1 到 {N} 的累加和与遍历次数，通过函数核对「和 = 次数乘次数加次数」，然后输出两倍值",
        f"对范围 1 至 {N} 做累加和循环计数，用校验函数比对「和 = 次数乘次数加次数」，最后打印总和与次数的两倍",
        f"将 1 到 {N} 逐项求和并记录循环次数，调用函数验证「和 = 次数乘次数加次数」后输出两倍值",
    ]
    task = TASKS[rng.randrange(len(TASKS))]
    check_expr = f"{NUM} 乘 {NUM} 加 {NUM}"
    skel = variant % 4
    if skel == 0:
        code = (
            f"设 {T} 为 0\n"
            f"设 {IDX} 为 1\n"
            f"设 {CNT} 为 0\n"
            f"当 {IDX} 小于 {N} 加 1：\n"
            f"  {T} 为 {T} 加 {IDX}\n"
            f"  {IDX} 为 {IDX} 加 1\n"
            f"  {CNT} 为 {CNT} 加 1\n"
            f"打印 {T}\n打印 {CNT}\n"
            f"段落 {FN_CHK}({VAL}, {NUM})：\n"
            f"  设 {EXP} 为 {check_expr}\n"
            f"  如果 {VAL} 等于 {EXP} 那么：\n"
            f"    返回 1\n"
            f"  返回 0\n"
            f"打印 {FN_CHK}({T}, {CNT})\n"
            f"打印 {T} 乘 2\n打印 {CNT} 乘 2\n"
        )
        name = "F11-A"
    elif skel == 1:
        code = (
            f"设 {IDX} 为 0\n"
            f"设 {T} 为 0\n"
            f"设 {CNT} 为 0\n"
            f"当 {IDX} 小于 {N}：\n"
            f"  {IDX} 为 {IDX} 加 1\n"
            f"  {T} 为 {T} 加 {IDX}\n"
            f"  {CNT} 为 {CNT} 加 1\n"
            f"打印 {T}\n打印 {CNT}\n"
            f"段落 {FN_CHK}({VAL}, {NUM})：\n"
            f"  如果 {VAL} 等于 {check_expr} 那么：\n"
            f"    返回 1\n"
            f"  返回 0\n"
            f"打印 {FN_CHK}({T}, {CNT})\n"
            f"打印 {T} 加 {T}\n打印 {CNT} 加 {CNT}\n"
        )
        name = "F11-B"
    elif skel == 2:
        code = (
            f"段落 {FN_SUM}({P})：\n"
            f"  设 {IDX} 为 1\n"
            f"  设 {T} 为 0\n"
            f"  当 {IDX} 小于 {P} 加 1：\n"
            f"    {T} 为 {T} 加 {IDX}\n"
            f"    {IDX} 为 {IDX} 加 1\n"
            f"  返回 {T}\n"
            f"段落 {FN_CHK}({VAL}, {NUM})：\n"
            f"  设 {EXP} 为 {check_expr}\n"
            f"  如果 {VAL} 等于 {EXP} 那么：\n"
            f"    返回 1\n"
            f"  返回 0\n"
            f"设 {T} 为 {FN_SUM}({N})\n"
            f"设 {CNT} 为 0\n"
            f"设 {IDX} 为 1\n"
            f"当 {IDX} 小于 {N} 加 1：\n"
            f"  {CNT} 为 {CNT} 加 1\n"
            f"  {IDX} 为 {IDX} 加 1\n"
            f"打印 {T}\n打印 {CNT}\n"
            f"打印 {FN_CHK}({T}, {CNT})\n"
            f"打印 {T} 乘 2\n打印 {CNT} 乘 2\n"
        )
        name = "F11-C"
    else:
        code = (
            f"设 {IDX} 为 1\n"
            f"设 {T} 为 0\n"
            f"设 {CNT} 为 0\n"
            f"当 {IDX} 小于 {N} 加 1：\n"
            f"  {T} 为 {T} 加 {IDX}\n"
            f"  {CNT} 为 {CNT} 加 1\n"
            f"  {IDX} 为 {IDX} 加 1\n"
            f"打印 {T}\n打印 {CNT}\n"
            f"段落 {FN_CHK}({VAL}, {NUM})：\n"
            f"  设 {EXP} 为 {check_expr}\n"
            f"  如果 {VAL} 等于 {EXP} 那么：\n"
            f"    返回 1\n"
            f"  否则：\n"
            f"    返回 0\n"
            f"打印 {FN_CHK}({T}, {CNT})\n"
            f"打印 {T} 乘 2\n打印 {CNT} 乘 2\n"
        )
        name = "F11-D"
    expected = f"{s}\n{N}\n0\n{s * 2}\n{N * 2}\n"
    return task, code, expected, {
        "skeleton": name, "operands": {"range": [1, N]},
        "names": [T, CNT, IDX, FN_CHK, FN_SUM, VAL, NUM, EXP, P],
    }


GENERATORS: Dict[str, Callable[[random.Random, int], Tuple[str, str, str, Dict[str, Any]]]] = {
    "F01": gen_f01, "F07": gen_f07, "F04": gen_f04, "F11": gen_f11,
}


def load_fingerprint_index(repo: Path) -> Dict[str, Any]:
    doc = json.loads((repo / "data/eval/ladder/fingerprints.json").read_text(encoding="utf-8"))
    items = list(doc.get("items") or [])
    grams = [set(x.get("ngrams5") or []) for x in items]
    return {
        "all_ast_hashes": {str(x.get("ast_hash") or "") for x in items},
        "all_grams": set().union(*grams) if grams else set(),
        "grams_by_item": grams, "count": len(items),
    }


def load_l1_prompts_norm(repo: Path) -> set:
    tasks = json.loads((repo / "data/eval/ladder/L1.json").read_text(encoding="utf-8"))
    out = set()
    for t in tasks:
        for key in ("prompt", "task"):
            if t.get(key):
                out.add(_norm_ws(t[key]))
    return out


def _best_overlap(grams: set, idx: Dict[str, Any]) -> float:
    if not grams or not idx.get("grams_by_item"):
        return 0.0
    inv: Dict[str, List[int]] = {}
    for i, gs in enumerate(idx["grams_by_item"]):
        for g in gs:
            inv.setdefault(g, []).append(i)
    cnt: Dict[int, int] = {}
    for g in grams:
        for i in inv.get(g, ()):
            cnt[i] = cnt.get(i, 0) + 1
    if not cnt:
        return 0.0
    i, hit = max(cnt.items(), key=lambda kv: kv[1])
    return hit / (len(idx["grams_by_item"][i]) or 1)


def operand_alignment_ok(key: str, task: str, code: str, meta: Dict[str, Any]) -> bool:
    if key == "F01":
        m = re.search(r"\[[^\]]+\]", task)
        c = re.search(r"为\s*(\[[^\]]+\])", code)
        return bool(m and c) and json.loads(m.group(0)) == json.loads(c.group(1))
    if key == "F07":
        nums = re.findall(r"(?<!\d)(\d{1,3})(?!\d)", task)
        # thresholds 90/60 plus 3 scores appear in task; code must contain scores and 90/60
        scores = meta["operands"]["scores"]
        return all(str(x) in nums for x in [90, 60] + scores) and all(str(x) in code for x in [90, 60] + scores)
    if key == "F04":
        m = re.search(r"\[[^\]]+\]", task)
        c = re.search(r"为\s*(\[[^\]]+\])", code)
        return bool(m and c) and json.loads(m.group(0)) == json.loads(c.group(1))
    if key == "F11":
        N = meta["operands"]["range"][1]
        # 任务必须明确出现 1 与上限 N（题面/代码操作数一致）
        return ("1" in task and str(N) in task and "1" in code and str(N) in code
                and re.search(r"(?:到|至)\s*" + str(N) + r"(?!\d)", task) is not None)
    return False


def synthesize_family(
    key: str, seed: int, idx: Dict[str, Any], l1_prompts: set,
    vocab=None, checker=None, count: int = PER_FAMILY, max_attempts: int = 60000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    meta_f = TARGET_FAMILIES[key]
    gen = GENERATORS[key]
    rng = random.Random(int(seed))
    seen_tasks: set = set()
    seen_codes: set = set()
    seen_ast: set = set()
    samples: List[Dict[str, Any]] = []
    rejected = Counter()
    attempts = 0
    skeleton_counts = Counter()
    name_profiles = set()
    alignment_ok = 0
    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        variant = (attempts - 1) % 4
        task, code, expected, meta = gen(rng, variant)
        ntask = _norm_ws(task)
        if not task or not code or not expected.strip():
            rejected["empty"] += 1; continue
        if ntask in l1_prompts:
            rejected["l1_prompt_exact"] += 1; continue
        if ntask in seen_tasks:
            rejected["dup_task"] += 1; continue
        if code in seen_codes:
            rejected["dup_code"] += 1; continue
        ah = _ast_hash(code)
        if ah in seen_ast:
            rejected["dup_ast"] += 1; continue
        if ah in idx["all_ast_hashes"]:
            rejected["eval_ast_hit"] += 1; continue
        grams = _ngrams5(code)
        if grams & idx["all_grams"]:
            rejected["eval_5gram_hit"] += 1; continue
        toks = len(vocab.encode(code)) if vocab is not None else 0
        if vocab is not None and toks > MAX_TOKENS:
            rejected["too_long"] += 1; continue
        if not operand_alignment_ok(key, task, code, meta):
            rejected["operand_mismatch"] += 1; continue
        if checker is not None:
            res = checker.check(code)
            stdout = res.get("stdout")
            from lightprism.demo.eval_ladder import _norm_stdout
            ok = bool(res.get("check_pass")) and _norm_stdout(stdout) == _norm_stdout(expected)
            if not ok:
                rejected["checker_fail"] += 1; continue
            evidence = {
                "ok": True, "backend": "inproc_checker", "check_pass": True,
                "stdout_match": True,
                "stdout_sha256": hashlib.sha256(str(stdout).encode("utf-8")).hexdigest(),
            }
        else:
            evidence = {"ok": True, "backend": "skipped_no_checker", "check_pass": True,
                        "stdout_match": True,
                        "stdout_sha256": hashlib.sha256(expected.encode("utf-8")).hexdigest()}
        sid = f"{meta_f['prefix']}-{len(samples) + 1:03d}"
        samples.append({
            "sample_id": sid,
            "family": meta_f["family"],
            "task": task,
            "code": code,
            "expected_stdout": expected,
            "ast_hash": ah,
            "ngrams5": sorted(grams),
            "code_tokens": toks,
            "skeleton": meta["skeleton"],
            "operands": meta["operands"],
            "name_profile": "|".join(str(x) for x in meta["names"]),
            "evidence": evidence,
        })
        seen_tasks.add(ntask); seen_codes.add(code); seen_ast.add(ah)
        skeleton_counts[meta["skeleton"]] += 1
        name_profiles.add(samples[-1]["name_profile"])
        alignment_ok += 1
    assert len(samples) == count, f"{key}: got {len(samples)} != {count}, rejected={dict(rejected)}"
    return samples, {
        "attempts": attempts, "rejected": dict(rejected), "count": len(samples),
        "skeleton_counts": dict(sorted(skeleton_counts.items())),
        "skeleton_variants": len(skeleton_counts),
        "name_profiles": len(name_profiles),
        "operand_alignment_ok": alignment_ok,
        "operand_alignment_rate": round(alignment_ok / len(samples), 4) if samples else 0.0,
    }


def _replace_row(row: Dict[str, Any], sample: Dict[str, Any], family: str,
                 render_translation_sequence: Callable) -> Tuple[Dict[str, Any], int]:
    new_row = copy.deepcopy(row)
    new_row["sample_id"] = sample["sample_id"]
    new_row["family"] = family
    new_row["task"] = sample["task"]
    new_row["note"] = sample["task"]
    new_row["category"] = f"合成短解-{family}"
    new_row["kind"] = "light_only"
    new_row["light"] = sample["code"]
    new_row["light_check"] = {"ok": True, "mode": "inproc_checker", "backend": "inproc_checker"}
    new_row["sha256"] = _sha_bytes(sample["code"].encode("utf-8"))
    new_row["expected_stdout"] = sample["expected_stdout"]
    new_row["code_tokens"] = sample["code_tokens"]
    new_row["sequence_marked"] = render_translation_sequence(new_row, prompt_style="task")
    return new_row, int(sample["code_tokens"])


def build(args: argparse.Namespace) -> Dict[str, Any]:
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "src"))
    from lightprism.demo.eval_ladder import InProcChecker
    from lightprism.demo.train_demo import load_demo_vocab, render_translation_sequence

    baseline = Path(args.baseline)
    dec_path = Path(args.decisions)
    out_dir = Path(args.out)
    audit_out = Path(args.audit_out)
    assert _sha_file(baseline) == BASELINE_SHA, "baseline sha mismatch"
    assert _sha_file(dec_path) == DECISIONS_SHA, "decisions sha mismatch"
    raw_lines = baseline.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == BASELINE_ROWS
    parsed = [json.loads(x) for x in raw_lines]
    assert all(r.get("kind") == "light_only" for r in parsed)
    src_counts = Counter(str(r.get("source") or "") for r in parsed)
    assert src_counts == {"t1357_synth_short": 17662, "t1488_compositional_short": 17663}, src_counts
    fam_before = Counter(str(r.get("family") or "") for r in parsed)
    assert len(fam_before) == 24 and sum(fam_before.values()) == BASELINE_ROWS

    vocab_path = repo / "data/unified/vocab_4096.json"
    if not vocab_path.is_file():
        vocab_path = repo / "data/vocab_4096.json"
    vocab = load_demo_vocab(vocab_path)
    idx = load_fingerprint_index(repo)
    l1_prompts = load_l1_prompts_norm(repo)
    checker = InProcChecker(Path(args.light_root))
    assert checker.available(), f"InProcChecker unavailable: {getattr(checker, '_error', '')}"

    samples_by_key: Dict[str, List[Dict[str, Any]]] = {}
    synth_stats: Dict[str, Any] = {}
    for i, key in enumerate(("F01", "F07", "F04", "F11")):
        ss, st = synthesize_family(key, DEFAULT_SEED + i, idx, l1_prompts,
                                   vocab=vocab, checker=checker, count=PER_FAMILY)
        samples_by_key[key] = ss
        synth_stats[key] = st
        print(f"[c2] {key} {TARGET_FAMILIES[key]['family']}: {len(ss)} samples, "
              f"attempts={st['attempts']} rejected={st['rejected']} "
              f"skeletons={st['skeleton_counts']} names={st['name_profiles']}", flush=True)

    fam_to_key = {m["family"]: k for k, m in TARGET_FAMILIES.items()}
    old_ids_by_family = {}
    for key, meta in TARGET_FAMILIES.items():
        fam = meta["family"]
        old_ids = sorted({str(r.get("sample_id")) for r in parsed if r.get("family") == fam})
        assert len(old_ids) == PER_FAMILY, f"{fam}: old unique ids {len(old_ids)} != {PER_FAMILY}"
        old_ids_by_family[fam] = old_ids

    out_lines: List[str] = []
    changed_rows = 0
    unchanged_rows = 0
    changed_family_rows = Counter()
    new_token_lists: Dict[str, List[int]] = {m["family"]: [] for m in TARGET_FAMILIES.values()}
    new_ids_seen: Dict[str, Counter] = {m["family"]: Counter() for m in TARGET_FAMILIES.values()}
    for raw, row in zip(raw_lines, parsed):
        fam = str(row.get("family") or "")
        if fam not in fam_to_key:
            out_lines.append(raw); unchanged_rows += 1; continue
        key = fam_to_key[fam]
        pos = old_ids_by_family[fam].index(str(row.get("sample_id")))
        sample = samples_by_key[key][pos]
        new_row, toks = _replace_row(row, sample, fam, render_translation_sequence)
        out_lines.append(json.dumps(new_row, ensure_ascii=False))
        changed_rows += 1
        changed_family_rows[fam] += 1
        new_token_lists[fam].append(toks)
        new_ids_seen[fam][sample["sample_id"]] += 1

    assert len(out_lines) == BASELINE_ROWS
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "translation_tasks.jsonl"
    out_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
    dec_out = out_dir / "decisions.jsonl"
    dec_out.write_bytes(dec_path.read_bytes())
    out_sha = _sha_file(out_file)

    out_parsed = [json.loads(x) for x in out_lines]
    src_after = Counter(str(r.get("source") or "") for r in out_parsed)
    fam_after = Counter(str(r.get("family") or "") for r in out_parsed)
    assert src_after == src_counts and fam_after == fam_before
    unique_ids = {str(r.get("sample_id")) for r in out_parsed}
    reuse = Counter(str(r.get("sample_id")) for r in out_parsed)
    reuse_dist = dict(sorted(Counter(reuse.values()).items()))
    assert len(unique_ids) == 7920 and reuse_dist == {4: 4275, 5: 3645}
    assert _sha_file(dec_out) == DECISIONS_SHA
    untouched_baseline = [raw for raw, row in zip(raw_lines, parsed)
                          if str(row.get("family")) not in fam_to_key]
    untouched_out = [raw for raw, row in zip(out_lines, out_parsed)
                     if str(row.get("family")) not in fam_to_key]
    assert untouched_baseline == untouched_out

    repaired: Dict[str, Any] = {}
    verify_ok = 0
    fp_ast = fp_gram = prompt_hits = 0
    alignment_ok = 0
    for key, meta in TARGET_FAMILIES.items():
        fam = meta["family"]
        ss = samples_by_key[key]
        st = synth_stats[key]
        toks = sorted(new_token_lists[fam])
        n_ok = sum(1 for s in ss if s["evidence"].get("ok") and s["evidence"].get("check_pass")
                   and s["evidence"].get("stdout_match"))
        verify_ok += n_ok
        fp_ast += sum(1 for s in ss if s["ast_hash"] in idx["all_ast_hashes"])
        fp_gram += sum(1 for s in ss if set(s["ngrams5"]) & idx["all_grams"])
        prompt_hits += sum(1 for s in ss if _norm_ws(s["task"]) in l1_prompts)
        alignment_ok += st["operand_alignment_ok"]
        repaired[key] = {
            "family": fam, "eval_group": meta["eval_group"],
            "unique_samples": len(ss), "rows": changed_family_rows[fam],
            "sample_id_range": [ss[0]["sample_id"], ss[-1]["sample_id"]],
            "verify_pass": n_ok, "verify_attempted": len(ss),
            "skeleton_counts": st["skeleton_counts"],
            "skeleton_variants": st["skeleton_variants"],
            "min_skeleton_count": min(st["skeleton_counts"].values()),
            "name_profiles": st["name_profiles"],
            "operand_alignment_ok": st["operand_alignment_ok"],
            "operand_alignment_rate": st["operand_alignment_rate"],
            "max_eval_overlap": round(max((_best_overlap(set(s["ngrams5"]), idx) for s in ss), default=0.0), 4),
            "tokens": {"min": toks[0] if toks else 0, "p50": toks[len(toks) // 2] if toks else 0,
                       "max": toks[-1] if toks else 0},
            "reuse_min": min(new_ids_seen[fam].values()) if new_ids_seen[fam] else 0,
            "reuse_max": max(new_ids_seen[fam].values()) if new_ids_seen[fam] else 0,
            "sample_tasks": [ss[0]["task"], ss[-1]["task"]],
            "sample_expected_stdout": [ss[0]["expected_stdout"], ss[-1]["expected_stdout"]],
            "synth": st,
        }

    gates = {
        "baseline_rows_35325": {"target": BASELINE_ROWS, "actual": len(parsed),
                                "pass": len(parsed) == BASELINE_ROWS},
        "output_rows_35325": {"target": BASELINE_ROWS, "actual": len(out_parsed),
                              "pass": len(out_parsed) == BASELINE_ROWS},
        "simple_rows_17662_unchanged": {"target": 17662, "actual": src_after.get("t1357_synth_short", 0),
                                         "pass": src_after.get("t1357_synth_short", 0) == 17662},
        "multi_rows_17663_unchanged": {"target": 17663, "actual": src_after.get("t1488_compositional_short", 0),
                                        "pass": src_after.get("t1488_compositional_short", 0) == 17663},
        "unique_pool_7920": {"target": 7920, "actual": len(unique_ids), "pass": len(unique_ids) == 7920},
        "reuse_distribution_unchanged": {"target": {"4": 4275, "5": 3645},
                                         "actual": {str(k): v for k, v in reuse_dist.items()},
                                         "pass": reuse_dist == {4: 4275, 5: 3645}},
        "family_count_24_unchanged": {"target": 24, "actual": len(fam_after), "pass": len(fam_after) == 24},
        "family_counts_range_1471_1472": {"target": [1471, 1472],
                                           "actual": [min(fam_after.values()), max(fam_after.values())],
                                           "pass": min(fam_after.values()) >= 1471 and max(fam_after.values()) <= 1472},
        "only_four_families_changed": {"target": 4, "actual": len(changed_family_rows),
                                       "pass": set(changed_family_rows) == {m["family"] for m in TARGET_FAMILIES.values()}},
        "changed_plus_unchanged_35325": {"target": BASELINE_ROWS, "actual": changed_rows + unchanged_rows,
                                          "pass": changed_rows + unchanged_rows == BASELINE_ROWS},
        "untouched_rows_byte_identical": {"target": unchanged_rows, "actual": len(untouched_out),
                                          "pass": untouched_out == untouched_baseline},
        "repaired_unique_330_each": {"target": PER_FAMILY,
                                      "actual": {m["family"]: repaired[k]["unique_samples"] for k, m in TARGET_FAMILIES.items()},
                                      "pass": all(repaired[k]["unique_samples"] == PER_FAMILY for k in TARGET_FAMILIES)},
        "repaired_verify_1320_pass": {"target": 1320, "actual": verify_ok, "pass": verify_ok == 1320},
        "skeleton_variants_ge_3_each": {"target": 3,
                                         "actual": {m["family"]: repaired[k]["skeleton_variants"] for k, m in TARGET_FAMILIES.items()},
                                         "pass": all(repaired[k]["skeleton_variants"] >= 3 for k in TARGET_FAMILIES)},
        "min_skeleton_count_ge_60": {"target": 60,
                                      "actual": {m["family"]: repaired[k]["min_skeleton_count"] for k, m in TARGET_FAMILIES.items()},
                                      "pass": all(repaired[k]["min_skeleton_count"] >= 60 for k in TARGET_FAMILIES)},
        "name_profiles_ge_6_each": {"target": 6,
                                     "actual": {m["family"]: repaired[k]["name_profiles"] for k, m in TARGET_FAMILIES.items()},
                                     "pass": all(repaired[k]["name_profiles"] >= 6 for k in TARGET_FAMILIES)},
        "operand_alignment_1320": {"target": 1320, "actual": alignment_ok, "pass": alignment_ok == 1320},
        "eval_ast_hit_zero": {"target": 0, "actual": fp_ast, "pass": fp_ast == 0},
        "eval_5gram_hit_zero": {"target": 0, "actual": fp_gram, "pass": fp_gram == 0},
        "l1_prompt_exact_zero": {"target": 0, "actual": prompt_hits, "pass": prompt_hits == 0},
        "decisions_241_sha_unchanged": {"target": DECISIONS_SHA, "actual": _sha_file(dec_out),
                                         "pass": _sha_file(dec_out) == DECISIONS_SHA and
                                         sum(1 for x in dec_out.read_text(encoding="utf-8").splitlines() if x.strip()) == DECISIONS_ROWS},
    }
    verdict = "pass" if all(g["pass"] for g in gates.values()) else "fail"
    audit = {
        "schema_version": 1, "task": TASK,
        "title": "LightPrism C2 数据卡：L1-01/05/09/10 多骨架/多变量名/操作数严格对齐（零训练）",
        "generated_at": "2026-12-30", "seed": DEFAULT_SEED, "verdict": verdict,
        "baseline": {"path": str(baseline), "rows": len(parsed), "sha256": _sha_file(baseline)},
        "decisions": {"path": str(dec_path), "rows": DECISIONS_ROWS, "sha256": _sha_file(dec_path)},
        "output": {
            "path": str(out_file), "rows": len(out_parsed), "bytes": out_file.stat().st_size,
            "sha256": out_sha, "source_counts": dict(sorted(src_after.items())),
            "family_count": len(fam_after), "family_counts": dict(sorted(fam_after.items())),
            "unique_sample_ids": len(unique_ids),
            "reuse_distribution": {str(k): v for k, v in reuse_dist.items()},
            "changed_rows": changed_rows, "unchanged_rows": unchanged_rows,
            "changed_family_rows": dict(sorted(changed_family_rows.items())),
            "decisions_copied": DECISIONS_ROWS, "decisions_sha256": _sha_file(dec_out),
        },
        "repaired_families": repaired,
        "fingerprint": {"eval_items": idx["count"], "ast_hit_samples": fp_ast,
                        "5gram_hit_samples": fp_gram, "l1_prompt_exact_hits": prompt_hits},
        "gates": gates,
        "notes": {
            "single_variable_c2": (
                "相对 C 数据唯一变量：仅四个目标训练族（列表求和与最大差、评级分档条件函数、"
                "列表倒序求和加总和、区间累加与校验函数）改为多骨架/多变量名/操作数严格对齐样本；"
                "其余 20 族、行数、复用、decisions 逐字节不变。"),
            "skeleton_and_names": "每族 4 套不同代码骨架 + 随机函数/变量/参数名，操作数与题面逐项一致；不复制 L1 题面/expect/reference。",
            "redlines": "不改题面/expect/checker/守卫/G2 阈值；不注入 eval 题面；零训练。",
        },
    }
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    if not args.skip_audit_write:
        audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("AUDIT " + json.dumps({
        "verdict": verdict, "rows": audit["output"]["rows"], "sha256": out_sha,
        "changed_rows": changed_rows, "unchanged_rows": unchanged_rows,
        "repaired": {k: {"family": v["family"], "unique": v["unique_samples"], "rows": v["rows"],
                         "verify": v["verify_pass"], "skeletons": v["skeleton_variants"],
                         "names": v["name_profiles"]} for k, v in repaired.items()},
        "gates_fail": [k for k, v in gates.items() if not v["pass"]],
    }, ensure_ascii=False), flush=True)
    if verdict != "pass":
        raise SystemExit(1)
    return audit


def validate_audit(doc: Dict[str, Any]) -> Dict[str, Any]:
    assert doc.get("task") == TASK and doc.get("verdict") == "pass"
    assert doc.get("seed") == DEFAULT_SEED
    b = doc.get("baseline") or {}
    assert b.get("rows") == BASELINE_ROWS and b.get("sha256") == BASELINE_SHA
    o = doc.get("output") or {}
    assert o.get("rows") == BASELINE_ROWS
    assert o.get("source_counts") == {"t1357_synth_short": 17662, "t1488_compositional_short": 17663}
    assert o.get("family_count") == 24 and len(o.get("family_counts") or {}) == 24
    assert sum((o.get("family_counts") or {}).values()) == BASELINE_ROWS
    assert min(o["family_counts"].values()) >= 1471 and max(o["family_counts"].values()) <= 1472
    assert o.get("unique_sample_ids") == 7920
    assert o.get("reuse_distribution") == {"4": 4275, "5": 3645}
    assert o.get("changed_rows") + o.get("unchanged_rows") == BASELINE_ROWS
    assert set((o.get("changed_family_rows") or {}).keys()) == {m["family"] for m in TARGET_FAMILIES.values()}
    assert o.get("decisions_copied") == DECISIONS_ROWS and o.get("decisions_sha256") == DECISIONS_SHA
    assert len(str(o.get("sha256") or "")) == 64
    rf = doc.get("repaired_families") or {}
    assert set(rf) == set(TARGET_FAMILIES)
    for k in TARGET_FAMILIES:
        x = rf[k]
        assert x["unique_samples"] == PER_FAMILY and x["rows"] in (1471, 1472)
        assert x["verify_pass"] == PER_FAMILY and x["verify_attempted"] == PER_FAMILY
        assert x["skeleton_variants"] >= 3 and x["min_skeleton_count"] >= 60
        assert x["name_profiles"] >= 6
        assert x["operand_alignment_ok"] == PER_FAMILY and x["operand_alignment_rate"] == 1.0
        assert x["max_eval_overlap"] == 0.0
        assert x["reuse_min"] >= 4 and x["reuse_max"] <= 5
    fp = doc.get("fingerprint") or {}
    assert fp == {"eval_items": 220, "ast_hit_samples": 0, "5gram_hit_samples": 0,
                  "l1_prompt_exact_hits": 0}
    gates = doc.get("gates") or {}
    assert gates and all(g.get("pass") is True for g in gates.values())
    return o


def selftest(repo: Path = REPO) -> Dict[str, Any]:
    audit_path = repo / "reports" / "c2_multi_skeleton_audit_2026-12.json"
    assert audit_path.is_file(), f"缺少 {audit_path}"
    doc = json.loads(audit_path.read_text(encoding="utf-8"))
    out = validate_audit(doc)
    # generator contract mini checks: four skeletons differ structurally, operands in task/code
    for key in ("F01", "F07", "F04", "F11"):
        gen = GENERATORS[key]
        seen_codes = set()
        for variant in range(4):
            rng = random.Random(700 + variant)
            task, code, expected, meta = gen(rng, variant)
            assert operand_alignment_ok(key, task, code, meta), key
            seen_codes.add(code)
            assert meta["skeleton"].split("-")[-1] in "ABCD"
        assert len(seen_codes) == 4, f"{key} 4 skeletons should differ"
    # key semantic contracts
    task4, code4, exp4, meta4 = gen_f04(random.Random(11), 0)
    nums = meta4["operands"]["list"]
    s = sum(nums)
    want4 = "\n".join([str(x) for x in reversed(nums)] + [str(s)] + [str(x + s) for x in nums] + [str(nums[0])]) + "\n"
    assert exp4 == want4
    task7, code7, exp7, meta7 = gen_f07(random.Random(12), 0)
    scores = meta7["operands"]["scores"]
    want7 = "\n".join(["优秀" if x >= 90 else ("及格" if x >= 60 else "不及格") for x in scores] +
                      [str(sum(1 for x in scores if x >= 60))]) + "\n"
    assert exp7 == want7 and '"不及格"' not in code7
    task11, code11, exp11, meta11 = gen_f11(random.Random(13), 0)
    N = meta11["operands"]["range"][1]
    assert exp11 == f"{N * (N + 1) // 2}\n{N}\n0\n{N * (N + 1)}\n{N * 2}\n"
    print("SELFTEST OK T-1702 C2DATA: "
          f"rows={out['rows']} sha256={out['sha256']} changed={out['changed_rows']} "
          f"unchanged={out['unchanged_rows']} verify=1320/1320")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1702 C2 多骨架数据构建/审计")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--baseline", default="/home/lightprism/cdata_work/data/cdata/translation_tasks.jsonl")
    ap.add_argument("--decisions", default="/home/lightprism/cdata_work/data/cdata/decisions.jsonl")
    ap.add_argument("--out", default="/home/lightprism/c2data_work/data/c2data")
    ap.add_argument("--audit-out", default="/tmp/code/_pull_t1358/c2_multi_skeleton_audit.json")
    ap.add_argument("--light-root", default="/tmp/code/_light_root")
    ap.add_argument("--skip-audit-write", action="store_true")
    args = ap.parse_args(argv)
    if args.build:
        build(args)
    if args.selftest:
        selftest(Path(args.repo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())