#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1771：LightPrism 配对 pre/post 修复数据协议生成器（零训练）。

产物（每条配对样本经真实 ``InProcChecker`` 检查，禁止手写/默认 ``<V:PASS>``）：

* 5 族 × ``--per-family``（默认 60）= 300 条候选；
* 每族按确定性等距挑 ``--smoke-per-family``（默认 12）= 60 条冻结 smoke 评测，
  写 ``data/eval/repair_pairs_smoke.jsonl``（split=``smoke_frozen``）；其余候选
  split=``candidate``，只留在工作目录（不入库，供 T-1772 参考）；
* 每条记录含 ``pre_code``/``gold_post_code``/证据/验证码/决策 token/``sequence_marked``，
  写作 ``<TASK>/<D:…>/<CODE>/<V:…>`` 序列（多 ``<CODE>/<V>``，不改 TokenSpace schema）。

验证码映射（真实 ``InProcChecker`` 结果 → 3 个可观测验证码之一，确定性）：

* ``check_pass=true`` 且 ``_norm_stdout(stdout) == _norm_stdout(expect)`` → ``PASS``；
* ``check_pass=false`` 且异常类型属于运行期白名单（IndexError/KeyError/ZeroDivisionError/
  TypeError/ValueError/RuntimeError/RecursionError） → ``ERR=RUNTIME``；
* 其余（``check_pass=false`` 的其它异常，或 ``check_pass=true`` 但 stdout 与 expect
  不一致的语义失败）→ ``ERR=CHECKER_FAIL``。

用法::

    python scripts/build_repair_pairs.py --build --light-root <light 仓根> \
        --smoke-out data/eval/repair_pairs_smoke.jsonl \
        --candidates-out <工作目录>/repair_pairs_candidates.jsonl
    python scripts/build_repair_pairs.py --selftest --light-root <light 仓根>
    python scripts/build_repair_pairs.py --validate data/eval/repair_pairs_smoke.jsonl \
        --light-root <light 仓根> --recheck
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from lightprism.sequence import parse_sequence  # noqa: E402
from lightprism.tokens import TokenSpace  # noqa: E402

__all__ = [
    "TASK_ID",
    "DEFAULT_SEED",
    "FAMILIES",
    "RUNTIME_EXCEPTIONS",
    "norm_stdout",
    "source_sha256",
    "validation_from_inproc",
    "validation_from_evidence",
    "render_pair_sequence",
    "validate_pair_record",
    "build_dataset",
    "write_jsonl",
    "file_sha256",
    "main",
]

TASK_ID = "T-1771"
DEFAULT_SEED = 20261231

#: 最小运行期异常集合：命中 → ERR=RUNTIME；其余失败 → ERR=CHECKER_FAIL（不冒充具体类型）。
RUNTIME_EXCEPTIONS: Tuple[str, ...] = (
    "IndexError", "KeyError", "ZeroDivisionError", "TypeError",
    "ValueError", "RuntimeError", "RecursionError",
)

FAMILIES: Tuple[Tuple[str, str], ...] = (
    ("L1-01", "列表求和与最大差"),
    ("L1-05", "评级分档"),
    ("L1-09", "列表倒序求和加总和"),
    ("L1-10", "区间累加与校验"),
    ("RUNTIME-INDEX", "运行时索引越界（通用）"),
)

PRE_DECISIONS: Tuple[Tuple[str, str], ...] = (("EDIT", "PATCH"), ("RETRY", "YES"))
ON_FAIL_DECISIONS: Tuple[Tuple[str, str], ...] = (("NEXT", "EDIT"), ("EDIT", "PATCH"))
_TOKEN_SPACE = TokenSpace()

REQUIRED_FIELDS: Tuple[str, ...] = (
    "sample_id", "family", "family_name", "task", "bug", "template_family", "split",
    "pre_code", "pre_expected_stdout", "pre_validation", "pre_evidence",
    "gold_post_code", "post_expected_stdout", "post_validation", "post_evidence",
    "decisions", "sequence_marked",
)


# ===========================================================================
# 基础工具
# ===========================================================================
def norm_stdout(text: Any) -> str:
    """与 ``eval_ladder._norm_stdout`` 同口径：逐行压缩空白、去空行、LF。"""
    import re

    if text is None:
        return ""
    lines = [re.sub(r"\s+", " ", ln).strip()
             for ln in str(text).replace("\r\n", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln)


def source_sha256(code: Any) -> str:
    return hashlib.sha256(str(code).replace("\r\n", "\n").encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_source(code: str) -> str:
    """记录里保存的源码统一用 LF、去掉末尾空行但保留单个换行结尾。"""
    text = str(code).replace("\r\n", "\n").replace("\r", "\n")
    return text.rstrip("\n") + "\n"


def validation_from_inproc(result: Mapping[str, Any], expect: Any) -> str:
    """InProcChecker 结果 → PASS / ERR=RUNTIME / ERR=CHECKER_FAIL（确定性）。"""
    ok = bool(result.get("check_pass"))
    stdout = result.get("stdout")
    if ok and norm_stdout(stdout) == norm_stdout(expect):
        return "PASS"
    if not ok:
        err = str(result.get("error") or "")
        if any(err.startswith(prefix) for prefix in RUNTIME_EXCEPTIONS):
            return "ERR=RUNTIME"
    return "ERR=CHECKER_FAIL"


def validation_from_evidence(ev: Mapping[str, Any]) -> str:
    """从记录里的 evidence 字段**重算**验证码（供反证/防伪造校验复用）。"""
    if not isinstance(ev, Mapping):
        return "ERR=CHECKER_FAIL"
    ok = bool(ev.get("check_pass"))
    stdout_match = bool(ev.get("stdout_match"))
    if ok and stdout_match:
        return "PASS"
    if not ok:
        err = str(ev.get("error") or "")
        if any(err.startswith(prefix) for prefix in RUNTIME_EXCEPTIONS):
            return "ERR=RUNTIME"
    return "ERR=CHECKER_FAIL"


def _diagnostic_for(validation: str, result: Mapping[str, Any], stdout_match: bool) -> Tuple[str, str]:
    if validation == "PASS":
        return "", ""
    if validation == "ERR=RUNTIME":
        err = str(result.get("error") or "")
        return "INPROC:" + err.split(":", 1)[0].strip(), err
    if not result.get("check_pass"):
        err = str(result.get("error") or "unknown_error")
        return "INPROC:" + err.split(":", 1)[0].strip(), err
    return "VERIFY:STDOUT_MISMATCH", "check_pass=true 但 stdout 与 expect 不一致"


# ===========================================================================
# 五族生成器：返回 {task, pre_code, gold_post_code, expect, bug, template_idx}
# ===========================================================================
_TASKS_L1_01 = (
    "对列表 {arr} 写求和、求最大两个函数，再依次输出总和、最大值、总和减最大值",
    "给定整数列表 {arr}，计算所有元素之和与最大值，逐行打印总和、最大值、两者之差",
    "请对列表 {arr} 求总和与最大元素，并输出总和、最大值及总和减去最大值的结果",
)

_TASKS_L1_05 = (
    "写一个分数评级函数（90 分及以上为优秀，60 分及以上为及格，其余为不及格），"
    "对 {a}、{b}、{c} 分别评级，再输出及格人数",
    "定义评级规则：不低于 90 记优秀，不低于 60 记及格，否则不及格；"
    "依次给出 {a}、{b}、{c} 的等级，并统计达到及格线的人数",
    "对三个分数 {a}、{b}、{c} 调用评级函数（>=90 优秀、>=60 及格、其余不及格），"
    "逐行打印三个等级，最后打印及格人数",
)

_TASKS_L1_09 = (
    "把列表 {arr} 倒序逐行输出，再求总和，然后把每个元素加总和逐行输出，最后输出首元素",
    "给定列表 {arr}：先按逆序依次打印各元素，再打印总和，接着逐行打印每个元素加总和的结果，最后打印首元素",
    "对列表 {arr} 依次输出：逆序元素逐行、总和、各元素与总和之和逐行、首项",
)

_TASKS_L1_10 = (
    "把 {start} 到 {last} 的整数逐个累加，记录加数次数；再写校验函数（值等于次数的平方加次数时返回 1，"
    "否则返回 0），输出累加和、次数、校验值、和的 2 倍、次数的 2 倍",
    "计算 {start} 到 {last} 的连加和以及参与累加的个数，调用校验函数检查两者是否满足"
    "「和 = 个数×个数+个数」，最后逐行输出和、个数、校验值、和×2、个数×2",
    "从 {start} 累加到 {last}（含）并统计步数，写一个校验(值, 数)函数判断 值 是否等于 数 乘 数 加 数，"
    "依次打印累加和、步数、校验结果、两倍和、两倍步数",
)

_TASKS_RUNTIME_INDEX = (
    "给定列表 {arr}，打印它的最后一个元素",
    "对列表 {arr} 取末尾一项并输出到屏幕",
    "请读取列表 {arr} 的最后一个数并打印出来",
)


def _lst(nums: Sequence[int]) -> str:
    return "[" + ", ".join(str(x) for x in nums) + "]"


def _gen_l1_01(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = i % 3
        n = rng.randint(4, 6)
        if v == 0:
            # 初始最大值错：全负列表 + 大初值 0 → 求大返回 0（真最大值 < 0）
            nums = [-rng.randint(1, 60) for _ in range(n)]
        else:
            nums = [rng.randint(2, 60) for _ in range(n)]
        arr = _lst(nums)
        total, high = sum(nums), max(nums)
        expect = f"{total}\n{high}\n{total - high}\n"
        task = _TASKS_L1_01[v].format(arr=arr)
        gold = (
            f"设 数据 为 {arr}\n"
            "段落 求和(表)：\n"
            "  设 和 为 0\n"
            "  遍历 项 在 表：\n"
            "    和 为 和 加 项\n"
            "  返回 和\n"
            "段落 求大(表)：\n"
            "  设 大 为 表[0]\n"
            "  遍历 项 在 表：\n"
            "    如果 项 大于 大 那么：\n"
            "      大 为 项\n"
            "  返回 大\n"
            "设 总 为 求和(数据)\n"
            "设 高 为 求大(数据)\n"
            "打印 总\n"
            "打印 高\n"
            "打印 总 减 高\n"
        )
        if v == 0:
            pre = gold.replace("  设 大 为 表[0]\n", "  设 大 为 0\n", 1)
            bug = "初始最大值错误：大初值写成 0（全负列表时返回 0）"
        elif v == 1:
            pre = gold.replace(
                "  设 和 为 0\n  遍历 项 在 表：\n    和 为 和 加 项\n  返回 和\n",
                "  设 和 为 0\n  设 指 为 0\n"
                f"  当 指 小于 {n - 1}：\n"
                "    和 为 和 加 表[指]\n"
                "    指 为 指 加 1\n"
                "  返回 和\n", 1)
            bug = "遍历边界错误：求和循环漏掉最后一项"
        else:
            pre = gold.replace("  设 和 为 0\n", "  设 和 为 1\n", 1)
            bug = "累加错误：求和初值从 0 变成 1"
        out.append({"task": task, "pre_code": pre, "gold_post_code": gold,
                    "expect": expect, "bug": bug, "template_idx": v})
    return out


def _gen_l1_05(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = i % 3
        scores = [rng.randint(0, 100) for _ in range(3)]
        if v == 0:
            scores[rng.randrange(3)] = 90
        elif v == 1:
            scores[rng.randrange(3)] = 60
        else:
            scores[rng.randrange(3)] = rng.randint(60, 89)
        a, b, c = scores
        labels = ["优秀" if s >= 90 else ("及格" if s >= 60 else "不及格") for s in scores]
        passed = sum(1 for s in scores if s >= 60)
        expect = "\n".join(labels + [str(passed)]) + "\n"
        task = _TASKS_L1_05[v].format(a=a, b=b, c=c)
        gold = (
            "段落 评级(分)：\n"
            '  设 级 为 "不及格"\n'
            "  如果 分 大于等于 90 那么：\n"
            '    级 为 "优秀"\n'
            "  否则：\n"
            "    如果 分 大于等于 60 那么：\n"
            '      级 为 "及格"\n'
            "  返回 级\n"
            f"设 甲 为 {a}\n"
            f"设 乙 为 {b}\n"
            f"设 丙 为 {c}\n"
            "打印 评级(甲)\n"
            "打印 评级(乙)\n"
            "打印 评级(丙)\n"
            "设 数 为 0\n"
            "如果 甲 大于等于 60 那么：\n"
            "  数 为 数 加 1\n"
            "如果 乙 大于等于 60 那么：\n"
            "  数 为 数 加 1\n"
            "如果 丙 大于等于 60 那么：\n"
            "  数 为 数 加 1\n"
            "打印 数\n"
        )
        if v == 0:
            pre = gold.replace("  如果 分 大于等于 90 那么：\n", "  如果 分 大于 90 那么：\n", 1)
            bug = "90 阈值边界：大于等于 写成 大于"
        elif v == 1:
            pre = gold.replace("    如果 分 大于等于 60 那么：\n", "    如果 分 大于 60 那么：\n", 1)
            bug = "60 阈值边界：大于等于 写成 大于"
        else:
            pre = gold.replace('      级 为 "及格"\n', '      级 为 "不及格"\n', 1)
            bug = "标签错误：及格档写成不及格"
        out.append({"task": task, "pre_code": pre, "gold_post_code": gold,
                    "expect": expect, "bug": bug, "template_idx": v})
    return out


def _gen_l1_09(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = i % 3
        n = rng.randint(4, 6)
        nums = [rng.randint(1, 50) for _ in range(n)]
        arr = _lst(nums)
        total = sum(nums)
        lines = [str(x) for x in reversed(nums)]
        lines.append(str(total))
        lines += [str(x + total) for x in nums]
        lines.append(str(nums[0]))
        expect = "\n".join(lines) + "\n"
        task = _TASKS_L1_09[v].format(arr=arr)
        gold = (
            f"设 表 为 {arr}\n"
            f"设 计 为 {n - 1}\n"
            "当 计 大于等于 0：\n"
            "  打印 表[计]\n"
            "  计 为 计 减 1\n"
            "设 和 为 0\n"
            "遍历 项 在 表：\n"
            "  和 为 和 加 项\n"
            "打印 和\n"
            "设 计二 为 0\n"
            f"当 计二 小于 {n}：\n"
            "  打印 表[计二] 加 和\n"
            "  计二 为 计二 加 1\n"
            "段落 首项(表)：\n"
            "  返回 表[0]\n"
            "打印 首项(表)\n"
        )
        if v == 0:
            pre = gold.replace(f"设 计 为 {n - 1}\n", f"设 计 为 {n - 2}\n", 1)
            bug = "倒序下标 off-by-one：起始指针少 1"
        elif v == 1:
            pre = gold.replace(f"设 计 为 {n - 1}\n当 计 大于等于 0：\n",
                               f"打印 表[0]\n设 计 为 {n - 1}\n当 计 大于等于 0：\n", 1)
            bug = "首项重复：倒序输出前多打印一次首项"
        else:
            pre = gold.replace("设 和 为 0\n", "设 和 为 1\n", 1)
            bug = "求和初值错误：0 写成 1"
        out.append({"task": task, "pre_code": pre, "gold_post_code": gold,
                    "expect": expect, "bug": bug, "template_idx": v})
    return out


def _gen_l1_10(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = i % 3
        start = rng.randint(0, 4)
        end = rng.randint(14, 30)       # 循环 计=start..end-1，last=end-1
        last = end - 1
        total = sum(range(start, end))
        steps = end - start
        # 该参数区间内 total 永不等于 steps*steps+steps，校验值恒为 0（真跑确认）
        expect = f"{total}\n{steps}\n0\n{total * 2}\n{steps * 2}\n"
        task = _TASKS_L1_10[v].format(start=start, last=last)
        gold = (
            "设 和 为 0\n"
            f"设 计 为 {start}\n"
            "设 次 为 0\n"
            f"当 计 小于 {end}：\n"
            "  和 为 和 加 计\n"
            "  计 为 计 加 1\n"
            "  次 为 次 加 1\n"
            "打印 和\n"
            "打印 次\n"
            "段落 校验(值, 数)：\n"
            "  设 期 为 数 乘 数 加 数\n"
            "  如果 值 等于 期 那么：\n"
            "    返回 1\n"
            "  返回 0\n"
            "打印 校验(和, 次)\n"
            "打印 和 乘 2\n"
            "打印 次 乘 2\n"
        )
        if v == 0:
            pre = gold.replace("设 和 为 0\n", "设 和 为 1\n", 1)
            bug = "累加器初始化错误：和从 1 开始"
        elif v == 1:
            pre = gold.replace(f"当 计 小于 {end}：\n", f"当 计 小于 {end - 1}：\n", 1)
            bug = "循环边界错误：少累加最后一项"
        else:
            pre = gold.replace(
                "  如果 值 等于 期 那么：\n    返回 1\n  返回 0\n",
                "  返回 1\n", 1)
            bug = "校验返回错误：无条件返回 1"
        out.append({"task": task, "pre_code": pre, "gold_post_code": gold,
                    "expect": expect, "bug": bug, "template_idx": v})
    return out


def _gen_runtime_index(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = i % 3
        n = rng.randint(4, 7)
        nums = [rng.randint(1, 99) for _ in range(n)]
        arr = _lst(nums)
        expect = f"{nums[-1]}\n"
        task = _TASKS_RUNTIME_INDEX[v].format(arr=arr)
        gold = f"设 数据 为 {arr}\n打印 数据[{n - 1}]\n"
        bad_index = n if v != 2 else n + 1   # 越界（合法下标 0..n-1）
        pre = f"设 数据 为 {arr}\n打印 数据[{bad_index}]\n"
        out.append({"task": task, "pre_code": pre, "gold_post_code": gold,
                    "expect": expect, "bug": f"运行时索引越界：访问 数据[{bad_index}]（列表长度 {n}）",
                    "template_idx": v})
    return out


_GENERATORS: Dict[str, Callable[[random.Random, int], List[Dict[str, Any]]]] = {
    "L1-01": _gen_l1_01,
    "L1-05": _gen_l1_05,
    "L1-09": _gen_l1_09,
    "L1-10": _gen_l1_10,
    "RUNTIME-INDEX": _gen_runtime_index,
}


# ===========================================================================
# InProcChecker 证据与记录构建
# ===========================================================================
def _get_checker(light_root: str | os.PathLike, timeout: float = 20.0):
    from lightprism.demo.eval_ladder import InProcChecker

    return InProcChecker(Path(light_root), timeout=timeout)


def _check_and_evidence(checker: Any, code: str, expect: Any,
                        light_root_label: str = "") -> Tuple[Dict[str, Any], str]:
    res = checker.check(code) or {}
    check_pass = bool(res.get("check_pass"))
    stdout = res.get("stdout")
    error = str(res.get("error") or "")
    stdout_norm = norm_stdout(stdout)
    expect_norm = norm_stdout(expect)
    stdout_match = check_pass and stdout_norm == expect_norm
    validation = validation_from_inproc(res, expect)
    diag_code, diag_msg = _diagnostic_for(validation, res, stdout_match)
    diag_list: List[Dict[str, Any]] = []
    if diag_code:
        diag_list.append({"code": diag_code, "message": diag_msg[:300]})
    ev = {
        "checker": "InProcChecker",
        "checker_cmd": ["InProcChecker(LightParser->PythonCodeGenerator->exec)"],
        "rc": 0 if check_pass else 1,
        "check_pass": check_pass,
        "diagnostic_code": diag_code,
        "diagnostics": diag_list,
        "stdout": "" if stdout is None else str(stdout),
        "stdout_normalized": stdout_norm,
        "expect_normalized": expect_norm,
        "stdout_match": bool(stdout_match),
        "error": error[:300],
        "source_sha256": source_sha256(code),
        "backend": "InProcChecker(light src)",
    }
    return ev, validation


def render_pair_sequence(rec: Mapping[str, Any]) -> str:
    """渲染配对序列：``<TASK>`` → 前置决策 → ``<CODE>pre</CODE><V:err>`` → 修复决策 → ``<CODE>post</CODE><V:PASS>``。"""
    lines: List[str] = [f"<TASK>{rec['task']}</TASK>"]
    lines += [f"<D:{point}={option}>" for point, option in PRE_DECISIONS]
    lines += ["<CODE>", str(rec["pre_code"]).rstrip("\n"), "</CODE>",
              f"<V:{rec['pre_validation']}>"]
    lines += [f"<D:{point}={option}>" for point, option in ON_FAIL_DECISIONS]
    lines += ["<CODE>", str(rec["gold_post_code"]).rstrip("\n"), "</CODE>",
              f"<V:{rec['post_validation']}>"]
    return "\n".join(lines) + "\n"


def _decisions_dict() -> Dict[str, Dict[str, str]]:
    return {
        "pre": {p: o for p, o in PRE_DECISIONS},
        "on_fail": {p: o for p, o in ON_FAIL_DECISIONS},
    }


def _build_record(*, sample_id: str, family: str, family_name: str, item: Mapping[str, Any],
                  split: str, checker: Any, light_root_label: str) -> Dict[str, Any]:
    pre_code = _normalize_source(item["pre_code"])
    gold_post = _normalize_source(item["gold_post_code"])
    expect = item["expect"]
    pre_ev, pre_val = _check_and_evidence(checker, pre_code, expect, light_root_label)
    post_ev, post_val = _check_and_evidence(checker, gold_post, expect, light_root_label)
    if pre_val == "PASS":
        raise RuntimeError(f"{sample_id}: pre_code 居然通过了（设计失败）: {item.get('bug')}")
    if post_val != "PASS":
        raise RuntimeError(
            f"{sample_id}: gold_post_code 未通过 InProcChecker: val={post_val} "
            f"ev={ {k: post_ev[k] for k in ('check_pass', 'stdout', 'error', 'stdout_match')} }")
    rec: Dict[str, Any] = {
        "sample_id": sample_id,
        "family": family,
        "family_name": family_name,
        "task": item["task"],
        "bug": item["bug"],
        "template_family": f"{family}_t{item['template_idx']}",
        "split": split,
        "pre_code": pre_code,
        "pre_expected_stdout": "",
        "pre_validation": pre_val,
        "pre_evidence": pre_ev,
        "gold_post_code": gold_post,
        "post_expected_stdout": expect,
        "post_validation": post_val,
        "post_evidence": post_ev,
        "decisions": _decisions_dict(),
    }
    rec["sequence_marked"] = render_pair_sequence(rec)
    rec["post_evidence"]["expected_stdout_sha256"] = hashlib.sha256(
        norm_stdout(expect).encode("utf-8")).hexdigest()
    return rec


# ===========================================================================
# 记录校验（schema + parse_sequence/TokenSpace + 证据一致 + 反证）
# ===========================================================================
def validate_pair_record(rec: Mapping[str, Any], *,
                         checker: Optional[Any] = None) -> List[str]:
    """返回问题列表（空 = 合法）。``checker`` 给定时额外真跑复核。"""
    issues: List[str] = []
    if not isinstance(rec, Mapping):
        return ["记录不是 JSON 对象"]
    for key in REQUIRED_FIELDS:
        if key not in rec:
            issues.append(f"缺字段 {key}")
    if issues:
        return issues

    for key in ("pre_code", "gold_post_code", "task"):
        if not isinstance(rec[key], str) or not rec[key].strip():
            issues.append(f"{key} 为空或不是字符串")

    pre_val, post_val = str(rec["pre_validation"]), str(rec["post_validation"])
    if pre_val == "PASS":
        issues.append("pre_validation 不得为 PASS（pre 必须真实失败）")
    if post_val != "PASS":
        issues.append(f"post_validation 必须为 PASS，实得 {post_val!r}")

    pre_ev, post_ev = rec.get("pre_evidence"), rec.get("post_evidence")
    for tag, ev, code, val in (("pre", pre_ev, rec["pre_code"], pre_val),
                               ("post", post_ev, rec["gold_post_code"], post_val)):
        if not isinstance(ev, Mapping):
            issues.append(f"{tag}_evidence 不是对象")
            continue
        for key in ("checker", "checker_cmd", "rc", "check_pass", "diagnostic_code",
                    "diagnostics", "stdout", "stdout_match", "error", "source_sha256"):
            if key not in ev:
                issues.append(f"{tag}_evidence 缺字段 {key}")
        if ev.get("source_sha256") != source_sha256(code):
            issues.append(f"{tag}_evidence.source_sha256 与源码不一致")
        recomputed = validation_from_evidence(ev)
        if recomputed != val:
            issues.append(
                f"{tag}_validation={val!r} 与证据重算 {recomputed!r} 不一致（疑似伪造/错映射）")
        if not isinstance(ev.get("diagnostics"), list):
            issues.append(f"{tag}_evidence.diagnostics 不是列表")

    # post：必须 check_pass=true 且 stdout 归一后等于 expect
    if isinstance(post_ev, Mapping):
        if not post_ev.get("check_pass"):
            issues.append("post_evidence.check_pass 不是 true")
        if not post_ev.get("stdout_match"):
            issues.append("post_evidence.stdout_match 不是 true")
        if post_ev.get("stdout_normalized") != norm_stdout(rec.get("post_expected_stdout")):
            issues.append("post_evidence.stdout_normalized 与 post_expected_stdout 不一致")
    # pre：必须真实失败（语义失败或运行期异常）
    if isinstance(pre_ev, Mapping):
        if pre_ev.get("check_pass") and pre_ev.get("stdout_match"):
            issues.append("pre_evidence 显示 pre 通过（与 pre 失败矛盾）")
        if pre_ev.get("stdout_match"):
            issues.append("pre_evidence.stdout_match 不应为 true")

    # 决策 token：TokenSpace 合法（parse_sequence 也会校验）
    decisions = rec.get("decisions")
    if not isinstance(decisions, Mapping):
        issues.append("decisions 不是对象")
    else:
        for step, mapping in decisions.items():
            if not isinstance(mapping, Mapping):
                issues.append(f"decisions.{step} 不是对象")
                continue
            for point, option in mapping.items():
                try:
                    _TOKEN_SPACE.decision(str(point), str(option))
                except Exception as exc:  # ParseError
                    issues.append(f"非法决策 {point}={option}: {exc}")

    # sequence_marked：parse + validate + 与字段对齐
    try:
        parsed = parse_sequence(str(rec["sequence_marked"]))
    except Exception as exc:  # ParseError
        issues.append(f"sequence_marked 解析失败: {exc}")
    else:
        for prob in parsed.validate(require_task=True):
            issues.append(f"sequence_marked 校验失败: {prob}")
        exp_dec = [f"<D:{p}={o}>" for p, o in PRE_DECISIONS] + \
                  [f"<D:{p}={o}>" for p, o in ON_FAIL_DECISIONS]
        got_dec = [d.text for d in parsed.decisions]
        if got_dec != exp_dec:
            issues.append(f"sequence 决策 token 不符: {got_dec} != {exp_dec}")
        got_val = [f"<V:{v.code}>" for v in parsed.validations]
        if got_val != [f"<V:{pre_val}>", "<V:PASS>"]:
            issues.append(f"sequence 验证 token 不符: {got_val}")
        got_codes = [c.text for c in parsed.codes]
        if got_codes != [str(rec["pre_code"]).rstrip("\n"),
                         str(rec["gold_post_code"]).rstrip("\n")]:
            issues.append("sequence 内 CODE 段与 pre_code/gold_post_code 不一致")
        if parsed.task != str(rec["task"]).strip():
            issues.append("sequence 内 TASK 段与 task 字段不一致")

    if checker is not None and not issues:
        for tag, code, val, expect in (
            ("pre", rec["pre_code"], pre_val, rec["post_expected_stdout"]),
            ("post", rec["gold_post_code"], post_val, rec["post_expected_stdout"]),
        ):
            res = checker.check(code) or {}
            got = validation_from_inproc(res, expect)
            if got != val:
                issues.append(f"{tag} 真跑复核 {got!r} != 记录 {val!r}")
            if tag == "post" and not (res.get("check_pass") and
                                      norm_stdout(res.get("stdout")) == norm_stdout(expect)):
                issues.append("post 真跑复核未通过 stdout 匹配")
    return issues


# ===========================================================================
# 数据集构建 / 写出 / 读入
# ===========================================================================
def _pick_smoke_indices(per_family: int, smoke_per_family: int) -> List[int]:
    if smoke_per_family <= 0:
        return []
    if per_family <= 0 or smoke_per_family > per_family:
        raise ValueError("smoke_per_family 必须在 [1, per_family] 内")
    if per_family % smoke_per_family == 0:
        step = per_family // smoke_per_family
        return [i * step for i in range(smoke_per_family)]
    # 一般情形：等距取整并去重；不足则顺延补齐
    picks: List[int] = []
    for k in range(smoke_per_family):
        idx = min(per_family - 1, int(round(k * per_family / smoke_per_family)))
        if idx not in picks:
            picks.append(idx)
    nxt = 0
    while len(picks) < smoke_per_family:
        if nxt not in picks:
            picks.append(nxt)
        nxt += 1
    return sorted(picks[:smoke_per_family])


def build_dataset(checker: Any, *, light_root_label: str = "",
                  per_family: int = 60, smoke_per_family: int = 12,
                  seed: int = DEFAULT_SEED) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """生成全部候选与冻结 smoke；每条都真跑 InProcChecker 并内部校验。"""
    all_records: List[Dict[str, Any]] = []
    smoke_records: List[Dict[str, Any]] = []
    for fam_idx, (family, family_name) in enumerate(FAMILIES):
        rng = random.Random(int(seed) * 100 + fam_idx)
        # 去重生成：同族内 (task, pre_code, gold_post_code) 必须唯一
        items: List[Dict[str, Any]] = []
        seen_keys = set()
        batch = int(per_family)
        for _ in range(50):
            if len(items) >= per_family:
                break
            for cand in _GENERATORS[family](rng, batch):
                key = (cand["task"], cand["pre_code"], cand["gold_post_code"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                items.append(cand)
                if len(items) >= per_family:
                    break
            batch = max(16, int(per_family))
        if len(items) != per_family:
            raise RuntimeError(f"{family} 去重后只得到 {len(items)} 条（需要 {per_family}）")
        smoke_idx = set(_pick_smoke_indices(per_family, smoke_per_family))
        for i, item in enumerate(items):
            is_smoke = i in smoke_idx
            sample_id = f"RP-{fam_idx + 1:02d}-{i + 1:03d}"
            rec = _build_record(
                sample_id=sample_id, family=family, family_name=family_name, item=item,
                split="smoke_frozen" if is_smoke else "candidate",
                checker=checker, light_root_label=light_root_label,
            )
            problems = validate_pair_record(rec)
            if problems:
                raise RuntimeError(f"{sample_id} 内部校验失败: {problems[:3]}")
            all_records.append(rec)
            if is_smoke:
                smoke_records.append(rec)
    # 唯一性
    ids = [r["sample_id"] for r in all_records]
    if len(set(ids)) != len(ids):
        raise RuntimeError("sample_id 不唯一")
    keys = [(r["task"], r["pre_code"], r["gold_post_code"]) for r in all_records]
    if len(set(keys)) != len(keys):
        raise RuntimeError("存在重复 (task, pre_code, gold_post_code)")
    return all_records, smoke_records


def write_jsonl(path: str | Path, records: Sequence[Mapping[str, Any]]) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    p.write_bytes(text.encode("utf-8"))
    return file_sha256(p)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    out: List[Dict[str, Any]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{lineno} 不是合法 JSON: {exc}") from None
        if not isinstance(obj, dict):
            raise ValueError(f"{p}:{lineno} 不是 JSON 对象")
        out.append(obj)
    return out


def _resolve_light_root(explicit: str = "") -> Optional[Path]:
    """找 light 仓根（含 cli/light.py 与 src/light_parser_v3.py 更好）。"""
    cands: List[str] = []
    if explicit:
        cands.append(explicit)
    for key in ("LIGHT_ROOT", "LIGHT_CLI_ROOT"):
        if os.environ.get(key):
            cands.append(os.environ[key])
    cands += [
        str(REPO.parent / "light-merge"),
        str(REPO.parent / "light"),
        r"G:\dswork\duan-light-merge\light-merge",
        r"C:\dswork\light",
        "/tmp/code/_light_root",
        "/home/lightprism/light",
        "/home/skywalk/dswork/light",
        "/home/workbuddy/dswork/light",
    ]
    for raw in cands:
        try:
            p = Path(raw).expanduser()
        except (OSError, ValueError):
            continue
        if (p / "cli" / "light.py").is_file() and (p / "src" / "light_parser_v3.py").is_file():
            return p
    return None


def _summarize(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    fam = Counter(str(r.get("family")) for r in records)
    val = Counter(str(r.get("pre_validation")) for r in records)
    tmpl = Counter(str(r.get("template_family")) for r in records)
    return {
        "n": len(records),
        "by_family": dict(sorted(fam.items())),
        "pre_validation_counts": dict(sorted(val.items())),
        "template_family_counts": dict(sorted(tmpl.items())),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-1771 LightPrism 配对 pre/post 修复数据生成器")
    mode = ap.add_mutually_exclusive_group(required=False)
    mode.add_argument("--build", action="store_true", help="生成候选与冻结 smoke")
    mode.add_argument("--selftest", action="store_true", help="小规模自检（真跑 InProcChecker）")
    mode.add_argument("--validate", default="", metavar="JSONL", help="校验已有 JSONL 记录")
    ap.add_argument("--light-root", default="", help="light 仓根（InProcChecker 用）")
    ap.add_argument("--smoke-out", default="data/eval/repair_pairs_smoke.jsonl",
                    help="冻结 smoke 输出路径（默认 data/eval/repair_pairs_smoke.jsonl）")
    ap.add_argument("--candidates-out", default="", help="全量候选输出（可选，工作目录）")
    ap.add_argument("--manifest-out", default="", help="可选：manifest JSON 输出路径")
    ap.add_argument("--per-family", type=int, default=60)
    ap.add_argument("--smoke-per-family", type=int, default=12)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--recheck", action="store_true", help="--validate 时用 InProcChecker 真跑复核")
    args = ap.parse_args(argv)

    if args.validate:
        records = read_jsonl(args.validate)
        checker = None
        if args.recheck:
            root = _resolve_light_root(args.light_root)
            if root is None:
                print("[错误] 找不到 light 仓根，无法 --recheck；请用 --light-root 指定", file=sys.stderr)
                return 2
            checker = _get_checker(root)
            if not checker.available():
                print(f"[错误] InProcChecker 不可用: {getattr(checker, '_error', '')}", file=sys.stderr)
                return 2
        problems = 0
        for i, rec in enumerate(records):
            issues = validate_pair_record(rec, checker=checker)
            if issues:
                problems += 1
                if problems <= 10:
                    print(f"[FAIL] {rec.get('sample_id', i)}: {issues[:3]}")
        print(json.dumps({"validated": len(records), "bad": problems,
                          "summary": _summarize(records)}, ensure_ascii=False))
        return 1 if problems else 0

    root = _resolve_light_root(args.light_root)
    if root is None:
        print("[错误] 找不到 light 仓根（需要 cli/light.py + src/light_parser_v3.py）；"
              "请用 --light-root 指定，或在有 light 源码的 C500 环境运行", file=sys.stderr)
        return 2
    checker = _get_checker(root)
    if not checker.available():
        print(f"[错误] InProcChecker 不可用: {getattr(checker, '_error', '')}", file=sys.stderr)
        return 2
    root_label = str(root)

    if args.selftest:
        all_recs, smoke = build_dataset(
            checker, light_root_label=root_label, per_family=6, smoke_per_family=2,
            seed=DEFAULT_SEED)
        # 真跑复核全部 smoke（10 条）
        for rec in smoke:
            issues = validate_pair_record(rec, checker=checker)
            if issues:
                print(f"[SELFTEST FAIL] {rec['sample_id']}: {issues[:3]}")
                return 1
        print("SELFTEST OK " + json.dumps({
            "candidates": len(all_recs), "smoke": len(smoke),
            "smoke_summary": _summarize(smoke), "light_root": root_label,
        }, ensure_ascii=False))
        return 0

    # --build（无模式时默认按 build 处理）
    all_recs, smoke = build_dataset(
        checker, light_root_label=root_label, per_family=args.per_family,
        smoke_per_family=args.smoke_per_family, seed=args.seed)
    smoke_sha = write_jsonl(args.smoke_out, smoke)
    manifest: Dict[str, Any] = {
        "task": TASK_ID,
        "seed": args.seed,
        "per_family": args.per_family,
        "smoke_per_family": args.smoke_per_family,
        "light_root": root_label,
        "smoke_out": str(args.smoke_out),
        "smoke_sha256": smoke_sha,
        "smoke_summary": _summarize(smoke),
        "candidates_summary": _summarize(all_recs),
    }
    if args.candidates_out:
        manifest["candidates_out"] = str(args.candidates_out)
        manifest["candidates_sha256"] = write_jsonl(args.candidates_out, all_recs)
    if args.manifest_out:
        Path(args.manifest_out).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("BUILD OK " + json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
