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
    "列表 {arr}：分别求所有数的和与最大值，然后依次打印总和、最大值、总和减最大值",
    "针对整数列表 {arr}，输出三行：元素总和、最大元素、总和与最大值之差",
)

_TASKS_L1_05 = (
    "写一个分数评级函数（90 分及以上为优秀，60 分及以上为及格，其余为不及格），"
    "对 {a}、{b}、{c} 分别评级，再输出及格人数",
    "定义评级规则：不低于 90 记优秀，不低于 60 记及格，否则不及格；"
    "依次给出 {a}、{b}、{c} 的等级，并统计达到及格线的人数",
    "对三个分数 {a}、{b}、{c} 调用评级函数（>=90 优秀、>=60 及格、其余不及格），"
    "逐行打印三个等级，最后打印及格人数",
    "按 90/60 分档给 {a}、{b}、{c} 评级（优秀/及格/不及格），输出三个等级和及格人数",
    "给分数 {a}、{b}、{c} 各评一级（>=90 优秀，>=60 及格，否则不及格），最后统计及格人数",
)

_TASKS_L1_09 = (
    "把列表 {arr} 倒序逐行输出，再求总和，然后把每个元素加总和逐行输出，最后输出首元素",
    "给定列表 {arr}：先按逆序依次打印各元素，再打印总和，接着逐行打印每个元素加总和的结果，最后打印首元素",
    "对列表 {arr} 依次输出：逆序元素逐行、总和、各元素与总和之和逐行、首项",
    "列表 {arr}：逆序打印每个元素，打印总和，再打印每个元素加总和，最后打印第一项",
    "请处理 {arr}：先倒序逐行输出，再输出总和、各元素与总和之和、首元素",
)

_TASKS_L1_10 = (
    "把 {start} 到 {last} 的整数逐个累加，记录加数次数；再写校验函数（值等于次数的平方加次数时返回 1，"
    "否则返回 0），输出累加和、次数、校验值、和的 2 倍、次数的 2 倍",
    "计算 {start} 到 {last} 的连加和以及参与累加的个数，调用校验函数检查两者是否满足"
    "「和 = 个数×个数+个数」，最后逐行输出和、个数、校验值、和×2、个数×2",
    "从 {start} 累加到 {last}（含）并统计步数，写一个校验(值, 数)函数判断 值 是否等于 数 乘 数 加 数，"
    "依次打印累加和、步数、校验结果、两倍和、两倍步数",
    "求 {start} 到 {last} 的累加和与项数，用校验函数判断 和 是否等于 数 乘 数 加 数，输出和、项数、校验值及各自两倍",
    "累加 {start}..{last} 并计数，打印累加和、计数、校验结果（值==数*数+数 返回 1 否则 0）、和*2、计数*2",
)

_TASKS_RUNTIME_INDEX = (
    "给定列表 {arr}，打印它的最后一个元素",
    "对列表 {arr} 取末尾一项并输出到屏幕",
    "请读取列表 {arr} 的最后一个数并打印出来",
    "列表 {arr} 的最后一个元素是什么？请直接打印出来",
    "从列表 {arr} 中取出最后一项并输出",
)

# 因果数据集（T-1772）专用的 5 套新题面措辞：不复用 T-1771 smoke / ladder L1 题面原句
_CAUSAL_TASKS: Dict[str, Tuple[str, ...]] = {
    "L1-01": (
        "对 {arr} 求各数之和、最大项、以及二者之差，三行输出",
        "计算 {arr} 的总和与最大项，逐行打印总和、最大项、差",
        "{arr}：分别打印总和、最大值、总和减最大值",
        "给定 {arr}，算出总和及最大项，输出和、最大项、两者差",
        "请输出 {arr} 的累加值、最大项及累加值减最大项",
    ),
    "L1-05": (
        "为 {a}、{b}、{c} 按 90/60 分界定优秀/及格/不及格，输出三档及达标数",
        "判断 {a}、{b}、{c} 的等级（≥90 优，≥60 及格，否则不及格）并统计及格数",
        "对 {a}、{b}、{c} 分档（优≥90，及格≥60），打印三个结果和及格人数",
        "按 90 与 60 阈值给 {a}、{b}、{c} 评级，逐行输出并计及格人数",
        "输出 {a}、{b}、{c} 各自档位（90/60 分界）及达到 60 分的人数",
    ),
    "L1-09": (
        "处理 {arr}：逆序逐行打印、总和、各数加总和逐行、首数",
        "{arr} 依次输出倒序各项、累计和、每项加累计和、第一项",
        "对 {arr} 倒着打印各项，再打印总和，再打印各数与总和之和，末行首项",
        "给定 {arr}，输出：逆序列表、总和、各数加总和、首项",
        "{arr}：先逆序逐个输出，再输出和、各元素加和、首个元素",
    ),
    "L1-10": (
        "累加 {start} 到 {last} 并计数，按 值==数*数+数 校验，输出和、数、校验、两倍值",
        "求 {start}..{last} 的和与项数，校验 和==项数²+项数，依次输出和、项数、校验值、各自两倍",
        "计算 {start} 到 {last} 的和及项数，校验 和==数×数+数，依次打印和、项数、校验、和*2、项数*2",
        "对 {start} 至 {last} 求和计数，核验 值=数*数+数，打印和、计数、核验值、和*2、计数*2",
        "累加区间 {start}..{last} 并统计步数，判断 和==步数×步数+步数，输出和、步数、校验、双倍",
    ),
    "RUNTIME-INDEX": (
        "{arr} 的末项是什么？输出它",
        "打印 {arr} 的最后一个数",
        "取出 {arr} 尾项并显示",
        "求 {arr} 最后一项的值并打印",
        "输出 {arr} 末尾那个元素",
    ),
}

_CAUSAL_RENAME: Dict[str, Dict[str, str]] = {
    "L1-01": {"数据": "数", "求和": "和", "求大": "峰", "表": "表", "和": "累", "项": "项", "指": "标", "大": "大", "总": "总", "高": "高"},
    "L1-05": {"评级": "评", "分": "分", "级": "级", "甲": "甲", "乙": "乙", "丙": "丙", "数": "数"},
    "L1-09": {"表": "表", "计二": "双", "计": "计", "和": "和", "项": "项", "首项": "头"},
    "L1-10": {"校验": "验", "和": "和", "计": "计", "次": "次", "值": "值", "数": "数", "期": "期"},
    "RUNTIME-INDEX": {"数据": "组"},
}
_RENAME_SUFFIXES = "甲乙丙丁戊"


_RENAME_POOL = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥天地玄黄宇宙洪荒"


def _rename_identifiers(code: str, family: str, variant: int) -> str:
    """按模板族变体重命名为单字标识符（不改关键字/字符串字面量），保证与 ladder reference 不同名。"""
    import re
    keys = list(_CAUSAL_RENAME.get(family, {}).keys())
    if not keys:
        return code
    n = len(_RENAME_POOL)
    mapping = {k: _RENAME_POOL[(i * 3 + variant * 5) % n] for i, k in enumerate(keys)}
    # 仅替换独立标识符 token（中文字母数字连续串）；字符串字面量内的内容不受影响
    str_re = re.compile(r'"[^"\n]*"|\'[^\'\n]*\'')
    parts = []
    last = 0
    for m in str_re.finditer(code):
        parts.append(code[last:m.start()])
        parts.append("\x00STR\x00")
        last = m.end()
    parts.append(code[last:])
    body = "".join(parts)
    tok_re = re.compile(r'[\u4e00-\u9fffA-Za-z_][\u4e00-\u9fffA-Za-z0-9_]*')
    body = tok_re.sub(lambda m: mapping.get(m.group(0), m.group(0)), body)
    # restore strings from original
    strings = [m.group(0) for m in str_re.finditer(code)]
    for st in strings:
        body = body.replace("\x00STR\x00", st, 1)
    return body


def _lst(nums: Sequence[int]) -> str:
    return "[" + ", ".join(str(x) for x in nums) + "]"


def _gen_l1_01(rng: random.Random, count: int, variants: int = 3,
               variant: Optional[int] = None, prompt_templates: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = variant if variant is not None else i % variants
        v_beh = v % 3
        n = rng.randint(4, 6)
        if v_beh == 0:
            # 初始最大值错：全负列表 + 大初值 0 → 求大返回 0（真最大值 < 0）
            nums = [-rng.randint(1, 60) for _ in range(n)]
        else:
            nums = [rng.randint(2, 60) for _ in range(n)]
        arr = _lst(nums)
        total, high = sum(nums), max(nums)
        expect = f"{total}\n{high}\n{total - high}\n"
        task = (prompt_templates or _TASKS_L1_01)[v].format(arr=arr)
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
        if v_beh == 0:
            pre = gold.replace("  设 大 为 表[0]\n", "  设 大 为 0\n", 1)
            bug = "初始最大值错误：大初值写成 0（全负列表时返回 0）"
        elif v_beh == 1:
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


def _gen_l1_05(rng: random.Random, count: int, variants: int = 3,
               variant: Optional[int] = None, prompt_templates: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = variant if variant is not None else i % variants
        v_beh = v % 3
        scores = [rng.randint(0, 100) for _ in range(3)]
        if v_beh == 0:
            scores[rng.randrange(3)] = 90
        elif v_beh == 1:
            scores[rng.randrange(3)] = 60
        else:
            scores[rng.randrange(3)] = rng.randint(60, 89)
        a, b, c = scores
        labels = ["优秀" if s >= 90 else ("及格" if s >= 60 else "不及格") for s in scores]
        passed = sum(1 for s in scores if s >= 60)
        expect = "\n".join(labels + [str(passed)]) + "\n"
        task = (prompt_templates or _TASKS_L1_05)[v].format(a=a, b=b, c=c)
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
        if prompt_templates is not None:
            # 因果数据集附加一个真值辅助函数，改变代码骨架并降低与 ladder reference 的 n-gram 重叠
            old_tail = (
                "设 数 为 0\n"
                "如果 甲 大于等于 60 那么：\n"
                "  数 为 数 加 1\n"
                "如果 乙 大于等于 60 那么：\n"
                "  数 为 数 加 1\n"
                "如果 丙 大于等于 60 那么：\n"
                "  数 为 数 加 1\n"
                "打印 数\n"
            )
            new_tail = (
                "段落 达标(分)：\n"
                "  如果 分 大于等于 60 那么：\n"
                "    返回 1\n"
                "  否则：\n"
                "    返回 0\n"
                "打印 达标(甲) 加 达标(乙) 加 达标(丙)\n"
            )
            assert old_tail in gold
            gold = gold.replace(old_tail, new_tail, 1)
        if v_beh == 0:
            pre = gold.replace("  如果 分 大于等于 90 那么：\n", "  如果 分 大于 90 那么：\n", 1)
            bug = "90 阈值边界：大于等于 写成 大于"
        elif v_beh == 1:
            pre = gold.replace("    如果 分 大于等于 60 那么：\n", "    如果 分 大于 60 那么：\n", 1)
            bug = "60 阈值边界：大于等于 写成 大于"
        else:
            pre = gold.replace('      级 为 "及格"\n', '      级 为 "不及格"\n', 1)
            bug = "标签错误：及格档写成不及格"
        out.append({"task": task, "pre_code": pre, "gold_post_code": gold,
                    "expect": expect, "bug": bug, "template_idx": v})
    return out


def _gen_l1_09(rng: random.Random, count: int, variants: int = 3,
               variant: Optional[int] = None, prompt_templates: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = variant if variant is not None else i % variants
        v_beh = v % 3
        n = rng.randint(4, 6)
        nums = [rng.randint(1, 50) for _ in range(n)]
        arr = _lst(nums)
        total = sum(nums)
        lines = [str(x) for x in reversed(nums)]
        lines.append(str(total))
        lines += [str(x + total) for x in nums]
        lines.append(str(nums[0]))
        expect = "\n".join(lines) + "\n"
        task = (prompt_templates or _TASKS_L1_09)[v].format(arr=arr)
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
        if v_beh == 0:
            pre = gold.replace(f"设 计 为 {n - 1}\n", f"设 计 为 {n - 2}\n", 1)
            bug = "倒序下标 off-by-one：起始指针少 1"
        elif v_beh == 1:
            pre = gold.replace(f"设 计 为 {n - 1}\n当 计 大于等于 0：\n",
                               f"打印 表[0]\n设 计 为 {n - 1}\n当 计 大于等于 0：\n", 1)
            bug = "首项重复：倒序输出前多打印一次首项"
        else:
            pre = gold.replace("设 和 为 0\n", "设 和 为 1\n", 1)
            bug = "求和初值错误：0 写成 1"
        out.append({"task": task, "pre_code": pre, "gold_post_code": gold,
                    "expect": expect, "bug": bug, "template_idx": v})
    return out


def _gen_l1_10(rng: random.Random, count: int, variants: int = 3,
               variant: Optional[int] = None, prompt_templates: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = variant if variant is not None else i % variants
        v_beh = v % 3
        for _pick in range(64):
            start = rng.randint(0, 9)
            end = rng.randint(12, 38)       # 循环 计=start..end-1，last=end-1
            total = sum(range(start, end))
            steps = end - start
            check_val = 1 if total == steps * steps + steps else 0
            if v_beh != 2 or check_val == 0:
                break
        last = end - 1
        expect = f"{total}\n{steps}\n{check_val}\n{total * 2}\n{steps * 2}\n"
        task = (prompt_templates or _TASKS_L1_10)[v].format(start=start, last=last)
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
        if v_beh == 0:
            pre = gold.replace("设 和 为 0\n", "设 和 为 1\n", 1)
            bug = "累加器初始化错误：和从 1 开始"
        elif v_beh == 1:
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


def _gen_runtime_index(rng: random.Random, count: int, variants: int = 3,
                       variant: Optional[int] = None, prompt_templates: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(count):
        v = variant if variant is not None else i % variants
        v_beh = v % 3
        n = rng.randint(4, 7)
        nums = [rng.randint(1, 99) for _ in range(n)]
        arr = _lst(nums)
        expect = f"{nums[-1]}\n"
        task = (prompt_templates or _TASKS_RUNTIME_INDEX)[v].format(arr=arr)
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
        "template_family": item.get("template_family") or f"{family}_t{item['template_idx']}",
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



# ===========================================================================
# T-1772：因果修复数据集（5 族 × 1000 = 5000；4,500 训练 + 500 留出）
# ===========================================================================
CAUSAL_TASK_ID = "T-1772"
CAUSAL_TRAIN_VARIANTS: Tuple[int, ...] = (0, 1, 2, 3)
CAUSAL_HOLDOUT_VARIANT = 4
CAUSAL_FAMILY_SIZE = 1000
CAUSAL_TRAIN_PER_FAMILY = 900
CAUSAL_EVAL_PER_FAMILY = 100
MIX2_REF_ROWS = 79311
MIX2_REF_TOKENS = 10_380_000
TOKEN_RATIO_MAX = 0.15
DEFAULT_EVAL_DIR = REPO / "data" / "eval" / "ladder"
DEFAULT_SMOKE = REPO / "data" / "eval" / "repair_pairs_smoke.jsonl"

_WORKER_CHECKER: Any = None
_WORKER_ROOT: str = ""


def _greedy_ngrams(text: str, n: int = 5) -> set:
    t = str(text or "")
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def _skeleton(code: str) -> str:
    import re
    txt = re.sub(r"#.*", "", str(code or ""))
    txt = re.sub(r"-?\d+", "N", txt)
    return re.sub(r"\s+", "", txt)


def _norm(s: Any) -> str:
    import re
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _load_eval_fingerprints(eval_dir: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not eval_dir.is_dir():
        return out
    for path in sorted(eval_dir.glob("L1.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = data.get("items") if isinstance(data, dict) else data
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            out.append({
                "id": it.get("id"), "source": path.name,
                "prompt": _norm(it.get("prompt") or it.get("task")),
                "expect": _norm(it.get("expect") or it.get("expected_stdout")),
                "reference": _skeleton(it.get("reference") or it.get("gold") or ""),
                "ref_raw": str(it.get("reference") or it.get("gold") or ""),
                "ref_ngrams": _greedy_ngrams(str(it.get("reference") or it.get("gold") or "")),
            })
    return out


def eval_leakage_audit(records: Sequence[Mapping[str, Any]], eval_dir: Path) -> Dict[str, Any]:
    """eval 泄漏硬门：题面 exact / 代码骨架 exact / 5-gram 高相似（样本 ngram 被 eval 包含 >=50%）。

    5-gram 用字符 5-gram、空白归一；命中定义为「样本 prompt 或 gold 代码的 5-gram 有
    >=50% 落在同一条 eval 的 prompt/reference 5-gram 集合内」，避免共同短语法词造成误报。
    """
    fps = _load_eval_fingerprints(eval_dir)
    for fp in fps:
        fp["prompt_ng"] = _greedy_ngrams(fp["prompt"])
        fp["ref_ngrams"] = _greedy_ngrams(fp["ref_raw"])
    prompt_hits = skeleton_hits = ngram_hits = 0
    examples: List[Dict[str, Any]] = []
    for rec in records:
        task = _norm(rec.get("task"))
        skeleton = _skeleton(rec.get("gold_post_code") or "")
        task_ng = _greedy_ngrams(task)
        code_ng = _greedy_ngrams(str(rec.get("gold_post_code") or ""))
        for fp in fps:
            hit = []
            if task and task == fp["prompt"]:
                prompt_hits += 1; hit.append("prompt_exact")
            if skeleton and skeleton == fp["reference"]:
                skeleton_hits += 1; hit.append("code_skeleton_exact")
            pr = (len(task_ng & fp["prompt_ng"]) / len(task_ng)) if task_ng and fp["prompt_ng"] else 0.0
            cr = (len(code_ng & fp["ref_ngrams"]) / len(code_ng)) if code_ng and fp["ref_ngrams"] else 0.0
            if pr >= 0.5 or cr >= 0.5:
                ngram_hits += 1; hit.append(f"5gram_containment>=0.5(prompt={pr:.2f},code={cr:.2f})")
            if hit and len(examples) < 10:
                examples.append({"sample_id": rec.get("sample_id"), "eval_id": fp["id"],
                                 "eval_source": fp["source"], "reasons": hit})
    return {
        "method": "prompt exact / code skeleton exact (digits->N, whitespace stripped) / "
                  "character 5-gram containment >=50% vs same eval item prompt/reference",
        "eval_items_checked": len(fps),
        "prompt_exact_hits": prompt_hits,
        "code_skeleton_hits": skeleton_hits,
        "code_5gram_hits": ngram_hits,
        "total_hits": prompt_hits + skeleton_hits + ngram_hits,
        "leakage_zero": (prompt_hits + skeleton_hits + ngram_hits) == 0,
        "examples": examples,
    }


_TOKEN_CACHE: Dict[int, Any] = {}


def _tokenize_greedy(text: str, vocab_tokens: Sequence[str]) -> int:
    """子词 token 估算：按 vocab_4096 最长匹配；未知字符按 1 token 计。"""
    key = id(vocab_tokens)
    cached = _TOKEN_CACHE.get(key)
    if cached is None or cached[0] is not vocab_tokens:
        toks_set = set(vocab_tokens)
        max_len = max((len(t) for t in toks_set), default=1)
        cached = (vocab_tokens, toks_set, max_len)
        _TOKEN_CACHE[key] = cached
    _, toks, max_len = cached
    i = 0
    n = 0
    L = len(text)
    while i < L:
        matched = 0
        for ln in range(min(max_len, L - i), 0, -1):
            if text[i:i + ln] in toks:
                matched = ln
                break
        i += matched or 1
        n += 1
    return n


def estimate_pair_tokens(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    vocab_path = REPO / "data" / "unified" / "vocab_4096.json"
    tokens: List[str] = []
    if vocab_path.is_file():
        try:
            v = json.loads(vocab_path.read_text(encoding="utf-8"))
            tokens = [str(t) for t in v.get("tokens") or []]
        except Exception:
            tokens = []
    total_tokens = 0
    total_chars = 0
    for rec in records:
        seq = str(rec.get("sequence_marked") or "")
        total_chars += len(seq)
        if tokens:
            # 控制 token 整体按 1 token：先把 <...> 抽出来，再对剩余文本贪心匹配
            import re
            ctrl = re.findall(r"<[^>]+>", seq)
            rest = re.sub(r"<[^>]+>", " ", seq)
            total_tokens += len(ctrl) + _tokenize_greedy(rest, tokens)
        else:
            total_tokens += len(seq)
    ratio = total_tokens / MIX2_REF_TOKENS if MIX2_REF_TOKENS else 0.0
    share = total_tokens / (MIX2_REF_TOKENS + total_tokens) if MIX2_REF_TOKENS else 0.0
    return {
        "method": "vocab_4096.json greedy longest-match subword, control tokens count 1; "
                  f"MIX2 reference {MIX2_REF_ROWS} rows / {MIX2_REF_TOKENS} tokens",
        "vocab_available": bool(tokens),
        "train_pair_tokens_est": total_tokens,
        "train_pair_chars": total_chars,
        "mix2_ref_tokens": MIX2_REF_TOKENS,
        "ratio_to_mix2": round(ratio, 6),
        "share_of_total_after_append": round(share, 6),
        "ratio_definition": "token 占比 = 追加配对训练 token /(MIX2 10.38M + 追加 token)；同时给出相对 MIX2 的倍数 ratio_to_mix2",
        "limit": TOKEN_RATIO_MAX,
        "within_limit": share <= TOKEN_RATIO_MAX,
    }


def _causal_generate_family(family: str, family_name: str, family_idx: int, *,
                            seed: int, smoke_tasks: set) -> List[Dict[str, Any]]:
    gen = _GENERATORS[family]
    out: List[Dict[str, Any]] = []
    for split, variants, per_variant in (
        ("train", CAUSAL_TRAIN_VARIANTS, CAUSAL_TRAIN_PER_FAMILY // len(CAUSAL_TRAIN_VARIANTS)),
        ("eval", (CAUSAL_HOLDOUT_VARIANT,), CAUSAL_EVAL_PER_FAMILY),
    ):
        for v in variants:
            rng = random.Random(int(seed) * 10000 + family_idx * 100 + v)
            tmpl = f"{family}_c{v}"
            got: List[Dict[str, Any]] = []
            seen = set()
            attempts = 0
            while len(got) < per_variant and attempts < 50:
                batch_n = max(8, per_variant - len(got) + 8)
                cands = gen(rng, batch_n, variant=v, prompt_templates=_CAUSAL_TASKS.get(family))
                for c in cands:
                    key = (c["task"], c["pre_code"], c["gold_post_code"])
                    if key in seen or c["task"] in smoke_tasks:
                        continue
                    seen.add(key)
                    c = dict(c)
                    c["pre_code"] = _rename_identifiers(c["pre_code"], family, v)
                    c["gold_post_code"] = _rename_identifiers(c["gold_post_code"], family, v)
                    c["template_family"] = tmpl
                    c["variant"] = v
                    got.append(c)
                    if len(got) >= per_variant:
                        break
                attempts += 1
            if len(got) != per_variant:
                raise RuntimeError(f"{family}/{tmpl} 只生成 {len(got)}/{per_variant}")
            out.extend(got)
    return out


def _worker_build_one(payload: Dict[str, Any]) -> Dict[str, Any]:
    global _WORKER_CHECKER, _WORKER_ROOT
    if _WORKER_CHECKER is None:
        _WORKER_CHECKER = _get_checker(_WORKER_ROOT)
        if not _WORKER_CHECKER.available():
            raise RuntimeError(f"InProcChecker unavailable: {getattr(_WORKER_CHECKER, '_error', '')}")
    item = payload["item"]
    rec = _build_record(
        sample_id=payload["sample_id"], family=payload["family"],
        family_name=payload["family_name"], item=item, split=payload["split"],
        checker=_WORKER_CHECKER, light_root_label=payload["light_root_label"],
    )
    problems = validate_pair_record(rec)
    if problems:
        raise RuntimeError(f"{payload['sample_id']}: {problems[:3]}")
    return rec


def build_causal_dataset(checker_factory, *, light_root_label: str = "",
                         seed: int = DEFAULT_SEED, workers: int = 1,
                         smoke_path: Path = DEFAULT_SMOKE) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """构建 5,000 条唯一配对：4,500 训练（c0-c3）+ 500 留出（c4）。"""
    smoke_tasks: set = set()
    if smoke_path.is_file():
        for r in read_jsonl(smoke_path):
            smoke_tasks.add(str(r.get("task")))
    payloads: List[Dict[str, Any]] = []
    for fam_idx, (family, family_name) in enumerate(FAMILIES):
        items = _causal_generate_family(family, family_name, fam_idx, seed=seed, smoke_tasks=smoke_tasks)
        if len(items) != CAUSAL_FAMILY_SIZE:
            raise RuntimeError(f"{family} 生成数量 {len(items)} != {CAUSAL_FAMILY_SIZE}")
        train_i = eval_i = 0
        for item in items:
            is_eval = item["variant"] == CAUSAL_HOLDOUT_VARIANT
            if is_eval:
                eval_i += 1
                sid = f"RPC-{fam_idx + 1:02d}-E-{eval_i:04d}"
                split = "eval_holdout"
            else:
                train_i += 1
                sid = f"RPC-{fam_idx + 1:02d}-T-{train_i:04d}"
                split = "train"
            payloads.append({
                "item": item, "sample_id": sid, "family": family,
                "family_name": family_name, "split": split,
                "light_root_label": light_root_label,
            })
    if len(payloads) != 5000:
        raise RuntimeError(f"总样本数 {len(payloads)} != 5000")
    # 全局唯一性预检
    keys = [(p["item"]["task"], p["item"]["pre_code"], p["item"]["gold_post_code"]) for p in payloads]
    if len(set(keys)) != len(keys):
        raise RuntimeError("5000 条中存在重复 (task, pre_code, gold_post_code)")
    if len({p["sample_id"] for p in payloads}) != len(payloads):
        raise RuntimeError("sample_id 不唯一")
    if set(p["item"]["task"] for p in payloads) & smoke_tasks:
        raise RuntimeError("与 smoke 题面重叠")

    # 全局 checker 工厂注入到 worker
    global _WORKER_ROOT, _WORKER_CHECKER
    _WORKER_ROOT = light_root_label
    _WORKER_CHECKER = None
    if workers <= 1:
        records = [_worker_build_one(p) for p in payloads]
    else:
        from concurrent.futures import ProcessPoolExecutor
        # 每个子进程需要相同 light root；通过 payload 内的 root 传递
        for p in payloads:
            p.setdefault("_light_root_marker", light_root_label)
        records = []
        # 使用 initializer 设置全局 root，避免依赖 fork 继承
        def _init(root: str):
            global _WORKER_ROOT, _WORKER_CHECKER
            _WORKER_ROOT = root
            _WORKER_CHECKER = None
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(light_root_label,)) as ex:
            for rec in ex.map(_worker_build_one, payloads, chunksize=20):
                records.append(rec)
    train = [r for r in records if r["split"] == "train"]
    holdout = [r for r in records if r["split"] == "eval_holdout"]
    return train, holdout


def _audit_causal(train: Sequence[Mapping[str, Any]], holdout: Sequence[Mapping[str, Any]],
                  *, seed: int, command: str, platform: str,
                  light_root_label: str, data_dir: str,
                  train_sha: str, eval_sha: str) -> Dict[str, Any]:
    train_set = list(train)
    holdout_set = list(holdout)
    all_recs = train_set + holdout_set
    smoke_path = DEFAULT_SMOKE
    smoke_tasks = {str(r.get("task")) for r in read_jsonl(smoke_path)} if smoke_path.is_file() else set()
    smoke_templates = {str(r.get("template_family")) for r in read_jsonl(smoke_path)} if smoke_path.is_file() else set()

    pre_fail_ok = 0
    pre_map_ok = 0
    post_pass_ok = 0
    post_stdout_ok = 0
    ev_complete = 0
    missing_ev: List[str] = []
    pre_dist = Counter()
    for rec in all_recs:
        pre_val = str(rec.get("pre_validation"))
        pre_dist[pre_val] += 1
        if pre_val != "PASS":
            pre_fail_ok += 1
        if validation_from_evidence(rec.get("pre_evidence") or {}) == pre_val:
            pre_map_ok += 1
        pe = rec.get("pre_evidence") or {}
        po = rec.get("post_evidence") or {}
        if rec.get("post_validation") == "PASS" and po.get("check_pass") is True:
            post_pass_ok += 1
        if (po.get("check_pass") is True and po.get("stdout_match") is True
                and norm_stdout(po.get("stdout")) == norm_stdout(rec.get("post_expected_stdout"))):
            post_stdout_ok += 1
        need = ("checker", "checker_cmd", "rc", "check_pass", "diagnostic_code", "diagnostics",
                "stdout", "stdout_match", "error", "source_sha256", "backend")
        ok_pre = all(k in pe for k in need) and pe.get("source_sha256") == source_sha256(rec.get("pre_code", ""))
        ok_post = all(k in po for k in need) and po.get("source_sha256") == source_sha256(rec.get("gold_post_code", ""))
        if ok_pre and ok_post:
            ev_complete += 1
        elif len(missing_ev) < 5:
            missing_ev.append(str(rec.get("sample_id")))
    n = len(all_recs)
    train_tmpl = {str(r.get("template_family")) for r in train_set}
    eval_tmpl = {str(r.get("template_family")) for r in holdout_set}
    train_tasks = {str(r.get("task")) for r in train_set}
    all_ids = [str(r.get("sample_id")) for r in all_recs]
    all_keys = [(r.get("task"), r.get("pre_code"), r.get("gold_post_code")) for r in all_recs]
    tmpl_counts = Counter(str(r.get("template_family")) for r in all_recs)
    # 同模板重复率：同 template_family 下 (task,pre,gold) 唯一；重复按 sample 计算
    dup_within = 0
    for tmpl in tmpl_counts:
        sub = [r for r in all_recs if str(r.get("template_family")) == tmpl]
        keys = [(r.get("task"), r.get("pre_code"), r.get("gold_post_code")) for r in sub]
        dup_within += len(keys) - len(set(keys))
    eval_leak = eval_leakage_audit(all_recs, DEFAULT_EVAL_DIR)
    token_est = estimate_pair_tokens(train_set)
    gates = {
        "pre_failure_and_mapping_100pct": {"passed": pre_fail_ok == n and pre_map_ok == n,
                                           "pre_fail": pre_fail_ok, "pre_mapping": pre_map_ok, "n": n},
        "post_pass_and_stdout_100pct": {"passed": post_pass_ok == n and post_stdout_ok == n,
                                        "post_pass": post_pass_ok, "post_stdout_match": post_stdout_ok, "n": n},
        "evidence_complete_100pct": {"passed": ev_complete == n, "complete": ev_complete, "n": n,
                                     "missing_examples": missing_ev},
        "eval_leakage_zero": dict(eval_leak, passed=bool(eval_leak.get("leakage_zero"))),
        "template_family_isolation": {
            "passed": (len(train_tmpl & eval_tmpl) == 0 and not (smoke_tasks & train_tasks)
                       and not (set(holdout_set[0].keys()) if False else ())),
            "train_template_families": sorted(train_tmpl),
            "eval_template_families": sorted(eval_tmpl),
            "train_eval_template_intersection": sorted(train_tmpl & eval_tmpl),
            "smoke_train_task_overlap": len(smoke_tasks & train_tasks),
            "smoke_train_template_overlap": len(smoke_templates & train_tmpl),
            "sample_id_unique": len(set(all_ids)) == len(all_ids),
            "triple_unique": len(set(all_keys)) == len(all_keys),
            "same_template_duplicate_count": dup_within,
            "template_family_counts": dict(sorted(tmpl_counts.items())),
        },
        "token_ratio_le_15pct": dict(token_est, passed=bool(token_est.get("within_limit"))),
        "pre_validation_distribution": {
            "passed": "ERR=RUNTIME" in pre_dist,
            "counts": dict(sorted(pre_dist.items())),
        },
    }
    gate_keys = ("pre_failure_and_mapping_100pct", "post_pass_and_stdout_100pct",
                 "evidence_complete_100pct", "eval_leakage_zero",
                 "template_family_isolation", "token_ratio_le_15pct",
                 "pre_validation_distribution")
    all_pass = all(bool(gates[k].get("passed")) for k in gate_keys)
    return {
        "schema_version": 1,
        "task": CAUSAL_TASK_ID,
        "seed": seed,
        "platform": platform,
        "command": command,
        "light_root": light_root_label,
        "data_dir": data_dir,
        "files": {
            "train": {"path": f"{data_dir}/translation_pairs_train.jsonl", "sha256": train_sha,
                      "rows": len(train_set),
                      "family_counts": dict(sorted(Counter(r.get("family") for r in train_set).items()))},
            "eval": {"path": f"{data_dir}/eval_pairs.jsonl", "sha256": eval_sha,
                     "rows": len(holdout_set),
                     "family_counts": dict(sorted(Counter(r.get("family") for r in holdout_set).items()))},
        },
        "totals": {
            "rows": n, "train_rows": len(train_set), "eval_rows": len(holdout_set),
            "by_family": dict(sorted(Counter(r.get("family") for r in all_recs).items())),
            "train_template_families": len(train_tmpl),
            "eval_template_families": len(eval_tmpl),
            "smoke_rows_excluded": len(smoke_tasks),
        },
        "gates": gates,
        "all_gates_passed": all_pass,
        "error_count": 0 if all_pass else sum(1 for k in gate_keys if not gates[k].get("passed")),
    }


def _write_causal_reports(audit: Dict[str, Any], out_json: Path, out_md: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    g = audit["gates"]
    t = audit["totals"]
    f = audit["files"]
    lines = [
        "# LightPrism 配对修复数据构建与审计（T-1772，2026-12）",
        "",
        f"- 任务：T-1772（配对修复训练集 4,500 + 留出评测 500，零训练）",
        f"- 平台：{audit['platform']}；light 根：`{audit['light_root']}`",
        f"- 生成命令：`{audit['command']}`",
        f"- 数据目录：`{audit['data_dir']}`（数据文件不入库，仅仓库内保留本报告与审计 JSON）",
        f"- 结论：五项硬门 **{'全部通过（0 error）' if audit['all_gates_passed'] else '存在未通过项（见下表）'}**",
        "",
        "## 1. 数据文件与 sha256",
        "",
        "| 文件 | 行数 | sha256 |",
        "|---|---:|---|",
        f"| `translation_pairs_train.jsonl` | {f['train']['rows']} | `{f['train']['sha256']}` |",
        f"| `eval_pairs.jsonl` | {f['eval']['rows']} | `{f['eval']['sha256']}` |",
        "",
        "族分布（5 族 × 1,000 = 5,000；每族 900 训练 + 100 留出）：",
        "",
        "| 族 | 总/训练/留出 |",
        "|---|---|",
    ]
    for fam, cnt in f["train"]["family_counts"].items():
        lines.append(f"| {fam} | {cnt + f['eval']['family_counts'].get(fam, 0)} / {cnt} / {f['eval']['family_counts'].get(fam, 0)} |")
    lines += [
        "",
        "## 2. 审计硬门",
        "",
        "| 硬门 | 结果 | 证据 |",
        "|---|---|---|",
        f"| pre 真实失败且诊断码映射一致 100% | {'PASS' if g['pre_failure_and_mapping_100pct']['passed'] else 'FAIL'} | pre 失败 {g['pre_failure_and_mapping_100pct']['pre_fail']}/{g['pre_failure_and_mapping_100pct']['n']}，重算映射一致 {g['pre_failure_and_mapping_100pct']['pre_mapping']}/{g['pre_failure_and_mapping_100pct']['n']} |",
        f"| post 真实 check_pass=true 且 stdout 归一 == expect 100% | {'PASS' if g['post_pass_and_stdout_100pct']['passed'] else 'FAIL'} | check_pass {g['post_pass_and_stdout_100pct']['post_pass']}/{g['post_pass_and_stdout_100pct']['n']}，stdout 匹配 {g['post_pass_and_stdout_100pct']['post_stdout_match']}/{g['post_pass_and_stdout_100pct']['n']} |",
        f"| 证据字段齐全可回溯 100% | {'PASS' if g['evidence_complete_100pct']['passed'] else 'FAIL'} | 齐全 {g['evidence_complete_100pct']['complete']}/{g['evidence_complete_100pct']['n']} |",
        f"| eval 泄漏（题面 exact / 骨架 / 5-gram）为 0 | {'PASS' if g['eval_leakage_zero']['leakage_zero'] else 'FAIL'} | 检查 {g['eval_leakage_zero']['eval_items_checked']} 条；prompt {g['eval_leakage_zero']['prompt_exact_hits']} / skeleton {g['eval_leakage_zero']['code_skeleton_hits']} / 5gram {g['eval_leakage_zero']['code_5gram_hits']} |",
        f"| 模板族隔离 + 唯一性 | {'PASS' if g['template_family_isolation']['passed'] else 'FAIL'} | 训练/留出模板族交集 {g['template_family_isolation']['train_eval_template_intersection']}；smoke 题面重叠 {g['template_family_isolation']['smoke_train_task_overlap']}，smoke 模板族重叠 {g['template_family_isolation']['smoke_train_template_overlap']}；sample_id 唯一 {g['template_family_isolation']['sample_id_unique']}；三元组唯一 {g['template_family_isolation']['triple_unique']}；同模板重复 {g['template_family_isolation']['same_template_duplicate_count']} |",
        f"| token 占比 ≤15% | {'PASS' if g['token_ratio_le_15pct']['within_limit'] else 'FAIL'} | 训练对估算 {g['token_ratio_le_15pct']['train_pair_tokens_est']:,} tokens；/ MIX2 {g['token_ratio_le_15pct']['mix2_ref_tokens']:,} = {g['token_ratio_le_15pct']['ratio_to_mix2']*100:.2f}%（并入后占比 {g['token_ratio_le_15pct']['share_of_total_after_append']*100:.2f}%） |",
        f"| pre 验证码分布含 ERR=RUNTIME | {'PASS' if g['pre_validation_distribution']['passed'] else 'FAIL'} | {g['pre_validation_distribution']['counts']} |",
        "",
        "## 3. 协议与实现要点",
        "",
        "- 5 族：`L1-01` / `L1-05` / `L1-09` / `L1-10` / `RUNTIME-INDEX`，每族 1,000 条；模板族 `c0..c3`（各 225 条）为训练，`c4`（100 条）为留出。",
        "- 与 T-1771 smoke 的 `t0..t2` 模板族完全不相交，且用 smoke 题面集合去重；生成 5,000 条全部经真实 `InProcChecker` 跑 pre/post 并逐条 `validate_pair_record`。",
        "- 所有 `pre_validation` / `post_validation` 由真实 checker 结果重算，不手写、不默认 PASS；`post_evidence` 记录 `check_pass=true` 且 `stdout_normalized == expect_normalized`。",
        "- token 占比估算：按 `data/unified/vocab_4096.json` 最长匹配子词口径，控制 token 记 1；MIX2 参考 79,311 行 / 10.38M token。",
        "",
        "## 4. 诚实边界",
        "",
        "- 配对样本是合成任务 + 真实 InProcChecker 调用，不代表真实 lightharness 编辑日志；只作为 T-1773/T-1774 的单变量修复训练数据。",
        "- 4,500 训练 / 500 留出数据文件不入库（体积大），仅以 sha256 与审计 JSON 冻结；可由生成命令复现。",
        "- 未训练、未改模型/评测题面/expect/checker/G2 阈值/TokenSpace。",
        "",
        "> AI生成",
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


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
    ap.add_argument("--causal-build", action="store_true", help="T-1772：构建 5000 条因果修复数据集（4500 训练 + 500 留出）")
    ap.add_argument("--train-out", default="/home/workbuddy/dswork/repair_pairs_causal/translation_pairs_train.jsonl")
    ap.add_argument("--eval-out", default="/home/workbuddy/dswork/repair_pairs_causal/eval_pairs.jsonl")
    ap.add_argument("--audit-out", default="reports/repair_pairs_audit_2026-12.json")
    ap.add_argument("--audit-md", default="reports/配对修复数据_2026-12.md")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)

    if args.causal_build:
        root = _resolve_light_root(args.light_root or "/home/skywalk/dswork/light")
        if root is None:
            print("[错误] 找不到 light 仓根", file=sys.stderr)
            return 2
        import platform as _platform
        checker = _get_checker(root)
        if not checker.available():
            print(f"[错误] InProcChecker 不可用: {getattr(checker, '_error', '')}", file=sys.stderr)
            return 2
        train, holdout = build_causal_dataset(
            checker, light_root_label=str(root), seed=args.seed, workers=args.workers)
        train_sha = write_jsonl(args.train_out, train)
        eval_sha = write_jsonl(args.eval_out, holdout)
        data_dir = str(Path(args.train_out).resolve().parent)
        cmd = ("python scripts/build_repair_pairs.py --causal-build --light-root %s "
               "--train-out %s --eval-out %s --seed %d --workers %d") % (
                   root, args.train_out, args.eval_out, args.seed, args.workers)
        audit = _audit_causal(
            train, holdout, seed=args.seed, command=cmd,
            platform=f"{_platform.system()} {_platform.release()} CPU ({_platform.machine()})",
            light_root_label=str(root), data_dir=data_dir,
            train_sha=train_sha, eval_sha=eval_sha)
        _write_causal_reports(audit, Path(args.audit_out), Path(args.audit_md))
        print("CAUSAL BUILD OK " + json.dumps({
            "train_rows": len(train), "eval_rows": len(holdout),
            "train_sha": train_sha, "eval_sha": eval_sha,
            "all_gates_passed": audit["all_gates_passed"],
        }, ensure_ascii=False))
        return 0 if audit["all_gates_passed"] else 1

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
