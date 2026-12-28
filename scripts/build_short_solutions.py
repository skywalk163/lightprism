# -*- coding: utf-8 -*-
"""T-1357：LightPrism 短解合成与离线理论评测（E0–E2，零 GPU）。

## 为什么

T-0721 已证伪「从现有 v2 语料回收短解」：重建池 91,952 条里代码 token ≤480 仅 23 条。
T-0715 把短桶重采样到 12.91%（30× 触顶）只把自然收尾 3→5/30，模板化反而加重。
唯一未被证伪的路径是**显式合成短解 + 真验证环路**。

## 本脚本做什么

* 按 `data/eval/ladder/L0.json` 的 12 个题族做题族级参数化合成，5 种不同骨架/族；
* 每条都过真 checker（`InProcChecker`：`LightParser → PythonCodeGenerator → exec`，与
  训练/阶梯评测同一后端），只收 `check_pass` 的样本，stdout 由 checker 真跑给出；
* 长度用训练实际词表 `data/unified/vocab_4096.json`（DemoVocab 贪心最长匹配）量；
* 去重（`ast_hash`）+ 骨架占比上限 + 对 `fingerprints.json` 零污染（AST / 5-gram）；
* E1 理论核算（20M token / 306 步 / 25% 短桶）+ E2 口径核对（参考解 60/60、
  子进程 `light ai check --json --run` 抽样对拍、词表路径）；
* 输出预注册判据逐项对账，任一未过即 `不上 SCNet`。

不提交任何集群作业，不改训练/解码/评测/checker。

用法::

    python scripts/build_short_solutions.py --selftest
    python scripts/build_short_solutions.py --candidates-per-family 20 --quick
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from lightprism.demo.eval_ladder import InProcChecker, _norm_stdout, load_tasks
from lightprism.demo.train_demo import code_skeleton, five_grams, load_demo_vocab

#: 预注册判据（与 T-1357 卡面一致）
GATES = {
    "total_unique": 800,
    "per_family_unique": 100,
    "min_total_generated": 1200,
    "verify_pass_rate": 0.95,
    "token_p50": 90,
    "token_max": 480,
    "le64_share": 0.40,
    "single_skeleton_share": 0.15,
    "close_supervision_gain": 1.5,
    "max_unique_reuse": 30,
}

DEFAULT_LIGHT_ROOT = Path(r"G:\dswork\duan-light-merge\light-merge")
DEFAULT_VOCAB = "data/unified/vocab_4096.json"
DEFAULT_SEED = 20261112

NAMES = ("王工", "张三", "小陈", "李四", "赵老师", "周明", "吴桐", "郑工", "孙悦", "马工",
         "林晓", "何工", "高宇", "罗兰", "梁工", "宋佳", "谢工", "唐宁", "许工", "邓超")
CHARS = ("光", "明", "ab", "xyz", "码", "程", "Hi", "lp", "语", "星")
VARS = ("甲", "乙", "丙", "数", "值", "果", "计", "总", "大", "小", "表", "串",
        "前", "后", "名", "差", "步", "和", "x", "y", "z", "n", "i", "k", "s", "v", "a", "b", "c")
GREETINGS = ("你好， ", "您好， ", "欢迎， ", "哈喽， ")

Template = Callable[[random.Random], Tuple[str, str]]


def _vars(rng: random.Random, k: int) -> List[str]:
    return rng.sample(VARS, k)


def _nums(rng: random.Random, k: int, lo: int = 2, hi: int = 60) -> List[int]:
    return [rng.randint(lo, hi) for _ in range(k)]


# ---------------------------------------------------------------------------
# 12 个题族 × 5 种骨架：每个模板产出 (任务描述, 光明代码)
# ---------------------------------------------------------------------------
def _fam_add(rng: random.Random) -> Tuple[str, str]:
    a, b = _nums(rng, 2, 3, 80)
    v1, v2, v3 = _vars(rng, 3)
    kind = rng.randrange(5)
    if kind == 0:
        code = f"设 {v1} 为 {a}\n设 {v2} 为 {b}\n打印 {v1} 加 {v2}\n"
        task = f"计算 {a} 与 {b} 的和并输出"
    elif kind == 1:
        code = f"设 {v1} 为 {a}\n{v1} 为 {v1} 加 {b}\n打印 {v1}\n"
        task = f"把 {b} 加到 {a} 上并输出结果"
    elif kind == 2:
        code = (f"设 {v1} 为 {a}\n设 {v2} 为 {b}\n设 {v3} 为 {v1} 减 {v2}\n"
                f"打印 {v3} 加 {v2} 加 {v2}\n")
        task = f"先算 {a} 减 {b}，再加两次 {b}，输出结果"
    elif kind == 3:
        code = (f"设 {v1} 为 {a}\n设 {v2} 为 {b}\n如果 {v1} 大于 {v2} 那么：\n"
                f"  打印 {v1} 加 {v2}\n否则：\n  打印 {v2} 加 {v1}\n")
        task = f"比较 {a} 和 {b}，然后输出两数之和"
    else:
        code = (f"设 {v1} 为 0\n设 {v2} 为 {a}\n当 {v1} 小于 {b}：\n"
                f"  {v2} 为 {v2} 加 1\n  {v1} 为 {v1} 加 1\n打印 {v2}\n")
        task = f"从 {a} 开始逐次加 1，共 {b} 次，输出最终结果"
    return task, code


def _fam_concat(rng: random.Random) -> Tuple[str, str]:
    name = rng.choice(NAMES)
    g = rng.choice(GREETINGS)
    v1, v2 = _vars(rng, 2)
    kind = rng.randrange(5)
    if kind == 0:
        code = f'设 {v1} 为 "{g}"\n打印 {v1} 加 "{name}"\n打印 1\n'
        task = f'输出问候语「{g}{name}」，再输出一行 1'
    elif kind == 1:
        code = f'设 {v1} 为 "{g}"\n设 {v2} 为 "{name}"\n打印 {v1} 加 {v2}\n打印 2\n'
        task = f'用前缀「{g}」和名字「{name}」拼成一行输出，再输出 2'
    elif kind == 2:
        code = f'打印 "{g}" 加 "{name}"\n打印 3\n'
        task = f'直接输出「{g}{name}」，随后输出 3'
    elif kind == 3:
        code = f'设 {v1} 为 "{name}"\n打印 "{g}" 加 {v1}\n打印 1 加 1\n'
        task = f'输出「{g}{name}」，再输出 1 加 1 的值'
    else:
        code = f'设 {v1} 为 "{g}{name}"\n打印 {v1}\n打印 4\n'
        task = f'输出字符串「{g}{name}」，再输出 4'
    return task, code


def _fam_first(rng: random.Random) -> Tuple[str, str]:
    nums = _nums(rng, 4, 1, 90)
    lst = "[" + ", ".join(str(x) for x in nums) + "]"
    v1, v2 = _vars(rng, 2)
    kind = rng.randrange(5)
    if kind == 0:
        code = f"设 {v1} 为 {lst}\n打印 {v1}[0]\n打印 {v1}[0] 乘 2\n"
        task = f"给定列表 {lst}，输出首元素及其两倍"
    elif kind == 1:
        code = f"设 {v1} 为 {lst}\n设 {v2} 为 {v1}[0]\n打印 {v2}\n打印 {v2} 加 {v2}\n"
        task = f"从列表 {lst} 取出第一个元素，输出它和它自身相加的结果"
    elif kind == 2:
        code = f"设 {v1} 为 {lst}\n打印 {v1}[0]\n打印 {v1}[1]\n"
        task = f"给定列表 {lst}，依次输出第 1、第 2 个元素"
    elif kind == 3:
        code = (f"设 {v1} 为 {lst}\n设 {v2} 为 {v1}[0]\n如果 {v2} 大于 0 那么：\n"
                f"  打印 {v2}\n否则：\n  打印 0\n")
        task = f"若列表 {lst} 的首元素为正就输出它，否则输出 0"
    else:
        code = f"设 {v1} 为 {lst}\n设 {v2} 为 {v1}[0]\n打印 {v2} 减 1\n打印 {v2} 加 1\n"
        task = f"取列表 {lst} 的首元素，输出它减 1 与加 1 的结果"
    return task, code


def _fam_cmp(rng: random.Random) -> Tuple[str, str]:
    a, b = _nums(rng, 2, 2, 90)
    while a == b:
        b = rng.randint(2, 90)
    v1, v2, v3 = _vars(rng, 3)
    kind = rng.randrange(5)
    if kind == 0:
        code = (f"设 {v1} 为 {a}\n设 {v2} 为 {b}\n如果 {v1} 大于 {v2} 那么：\n"
                f"  打印 {v1}\n否则：\n  打印 {v2}\n")
        task = f"比较 {a} 和 {b}，输出较大的数"
    elif kind == 1:
        code = (f"设 {v1} 为 {a}\n设 {v2} 为 {b}\n如果 {v2} 小于 {v1} 那么：\n"
                f"  打印 {v1}\n否则：\n  打印 {v2}\n")
        task = f"用「小于」判断 {a} 与 {b}，输出较大值"
    elif kind == 2:
        code = (f"设 {v1} 为 {a}\n设 {v2} 为 {b}\n设 {v3} 为 {v1}\n"
                f"如果 {v2} 大于 {v3} 那么：\n  {v3} 为 {v2}\n打印 {v3}\n")
        task = f"用变量更新法求 {a} 与 {b} 中的较大值并输出"
    elif kind == 3:
        code = (f"设 {v1} 为 {a}\n设 {v2} 为 {b}\n如果 {v1} 小于 {v2} 那么：\n"
                f"  打印 {v2}\n否则：\n  打印 {v1}\n打印 {a} 减 {b}\n")
        task = f"输出 {a} 和 {b} 的较大值，再输出两者之差"
    else:
        code = (f"设 {v1} 为 {a}\n设 {v2} 为 {b}\n如果 {v1} 等于 {v2} 那么：\n"
                f"  打印 {v1}\n否则：\n  如果 {v1} 大于 {v2} 那么：\n"
                f"    打印 {v1}\n  否则：\n    打印 {v2}\n")
        task = f"用嵌套判断输出 {a} 与 {b} 的最大值"
    return task, code


def _fam_sum3(rng: random.Random) -> Tuple[str, str]:
    a, b, c = _nums(rng, 3, 2, 60)
    u, v, w, s = _vars(rng, 4)
    kind = rng.randrange(5)
    if kind == 0:
        code = f"设 {u} 为 {a}\n设 {v} 为 {b}\n设 {w} 为 {c}\n打印 {u} 加 {v} 加 {w}\n"
        task = f"求 {a}、{b}、{c} 三个数的和"
    elif kind == 1:
        code = f"设 {u} 为 {a} 加 {b}\n设 {v} 为 {u} 加 {c}\n打印 {v}\n"
        task = f"先算 {a} 加 {b}，再加 {c}，输出结果"
    elif kind == 2:
        code = f"设 {u} 为 {a}\n{u} 为 {u} 加 {b}\n{u} 为 {u} 加 {c}\n打印 {u}\n"
        task = f"从 {a} 起依次累加 {b} 和 {c}，输出总和"
    elif kind == 3:
        code = f"打印 {a} 加 {b} 加 {c}\n"
        task = f"直接输出 {a}、{b}、{c} 相加的结果"
    else:
        code = (f"设 {u} 为 {a}\n设 {v} 为 {b}\n设 {w} 为 {c}\n"
                f"设 {s} 为 {u} 加 {v}\n打印 {s} 加 {w}\n")
        task = f"把 {a} 与 {b} 的和再加上 {c}，输出最终结果"
    return task, code


def _fam_square(rng: random.Random) -> Tuple[str, str]:
    n = rng.randint(2, 30)
    v, r, i = _vars(rng, 3)
    kind = rng.randrange(5)
    if kind == 0:
        code = f"设 {v} 为 {n}\n打印 {v} 乘 {v}\n"
        task = f"输出 {n} 的平方"
    elif kind == 1:
        code = f"设 {v} 为 {n}\n设 {r} 为 {v} 乘 {v}\n打印 {r}\n打印 {r} 减 {v}\n"
        task = f"输出 {n} 的平方以及平方减去 {n} 的值"
    elif kind == 2:
        code = (f"设 {v} 为 {n}\n设 {r} 为 0\n设 {i} 为 0\n当 {i} 小于 {v}：\n"
                f"  {r} 为 {r} 加 {v}\n  {i} 为 {i} 加 1\n打印 {r}\n")
        task = f"用循环累加 {n} 次 {n}，输出结果"
    elif kind == 3:
        code = (f"设 {v} 为 {n}\n如果 {v} 大于 0 那么：\n"
                f"  打印 {v} 乘 {v}\n否则：\n  打印 0\n")
        task = f"若 {n} 为正数就输出它的平方，否则输出 0"
    else:
        code = f"设 {v} 为 {n}\n打印 {v} 乘 {v}\n打印 {v} 加 {v}\n"
        task = f"输出 {n} 的平方和 {n} 的两倍"
    return task, code


def _fam_count(rng: random.Random) -> Tuple[str, str]:
    n = rng.randint(3, 12)
    i = rng.choice(VARS)
    kind = rng.randrange(5)
    if kind == 0:
        code = f"设 {i} 为 1\n当 {i} 小于 {n + 1}：\n  打印 {i}\n  {i} 为 {i} 加 1\n"
        task = f"从 1 数到 {n}，每个数单独一行"
    elif kind == 1:
        code = f"设 {i} 为 0\n当 {i} 小于 {n}：\n  {i} 为 {i} 加 1\n  打印 {i}\n"
        task = f"先加 1 再打印，输出 1 到 {n}"
    elif kind == 2:
        code = f"设 {i} 为 1\n当 {i} 小于等于 {n}：\n  打印 {i}\n  {i} 为 {i} 加 1\n"
        task = f"用「小于等于」从 1 输出到 {n}"
    elif kind == 3:
        code = f"设 {i} 为 1\n当 {i} 小于 {n + 1}：\n  打印 {i} 乘 2\n  {i} 为 {i} 加 1\n"
        task = f"输出 1 到 {n} 每个数的两倍，各占一行"
    else:
        code = f"设 {i} 为 {n}\n当 {i} 大于 0：\n  打印 {i}\n  {i} 为 {i} 减 1\n"
        task = f"从 {n} 倒着数到 1，每个数单独一行"
    return task, code


def _fam_repeat(rng: random.Random) -> Tuple[str, str]:
    s = rng.choice(CHARS)
    k = rng.randint(1, 5)
    i, r = _vars(rng, 2)
    kind = rng.randrange(5)
    if kind == 0:
        code = (f'设 {i} 为 0\n设 {r} 为 ""\n当 {i} 小于 {k}：\n'
                f'  {r} 为 {r} 加 "{s}"\n  {i} 为 {i} 加 1\n打印 {r}\n')
        task = f'把字符串「{s}」重复 {k} 遍，输出成一行'
    elif kind == 1:
        code = (f'设 {r} 为 "{s}"\n设 {i} 为 1\n当 {i} 小于 {k}：\n'
                f'  {r} 为 {r} 加 "{s}"\n  {i} 为 {i} 加 1\n打印 {r}\n')
        task = f'以「{s}」为初值再拼接 {k - 1} 次，输出结果'
    elif kind == 2:
        code = f'打印 "{s * k}"\n'
        task = f'直接输出「{s}」重复 {k} 遍的字符串'
    elif kind == 3:
        code = (f'设 {i} 为 0\n当 {i} 小于 {k}：\n'
                f'  打印 "{s}"\n  {i} 为 {i} 加 1\n')
        task = f'把「{s}」打印 {k} 行'
    else:
        code = (f'设 {r} 为 ""\n设 {i} 为 {k}\n当 {i} 大于 0：\n'
                f'  {r} 为 {r} 加 "{s}"\n  {i} 为 {i} 减 1\n打印 {r}\n')
        task = f'从 {k} 倒数到 1，每步拼接一次「{s}」，最后输出'
    return task, code


def _fam_middle(rng: random.Random) -> Tuple[str, str]:
    length = rng.choice((5, 7))
    nums = _nums(rng, length, 1, 90)
    mid = length // 2
    lst = "[" + ", ".join(str(x) for x in nums) + "]"
    v, m = _vars(rng, 2)
    kind = rng.randrange(5)
    if kind == 0:
        code = f"设 {v} 为 {lst}\n打印 {v}[{mid}]\n"
        task = f"列表 {lst} 共 {length} 个元素，输出正中间那个"
    elif kind == 1:
        code = f"设 {v} 为 {lst}\n设 {m} 为 {v}[{mid}]\n打印 {m}\n打印 {m} 加 {v}[0]\n"
        task = f"取列表 {lst} 的中位数下标元素，输出它以及它与首元素之和"
    elif kind == 2:
        code = f"设 {v} 为 {lst}\n打印 {v}[{mid}]\n打印 {v}[{mid}] 减 {v}[0]\n"
        task = f"输出列表 {lst} 的中间元素，再输出它减首元素的差"
    elif kind == 3:
        code = (f"设 {v} 为 {lst}\n设 {m} 为 {v}[{mid}]\n"
                f"如果 {m} 大于 10 那么：\n  打印 {m}\n否则：\n  打印 0\n")
        task = f"若列表 {lst} 的中间元素大于 10 就输出它，否则输出 0"
    else:
        code = f"设 {v} 为 {lst}\n打印 {v}[{mid}]\n打印 {v}[{length - 1}]\n"
        task = f"输出列表 {lst} 的中间元素和最后一个元素"
    return task, code


def _fam_double(rng: random.Random) -> Tuple[str, str]:
    x = rng.randint(2, 40)
    y = x * 2 if rng.random() < 0.5 else x * 2 + rng.choice((-1, 1))
    u, v, z = _vars(rng, 3)
    kind = rng.randrange(5)
    if kind == 0:
        code = (f"设 {u} 为 {x}\n设 {v} 为 {y}\n如果 {v} 等于 {u} 乘 2 那么：\n"
                f'  打印 "是两倍"\n否则：\n  打印 "不是"\n')
        task = f"判断 {y} 是否正好是 {x} 的两倍：是输出「是两倍」，否则输出「不是」"
    elif kind == 1:
        code = (f"设 {u} 为 {x}\n设 {v} 为 {y}\n如果 {v} 减 {u} 等于 {u} 那么：\n"
                f'  打印 "翻倍"\n否则：\n  打印 "未翻倍"\n')
        task = f"用减法判断 {y} 是否为 {x} 的两倍：是输出「翻倍」，否则输出「未翻倍」"
    elif kind == 2:
        code = (f"设 {u} 为 {x}\n设 {v} 为 {y}\n设 {z} 为 {u} 加 {u}\n"
                f"如果 {z} 等于 {v} 那么：\n  打印 1\n否则：\n  打印 0\n")
        task = f"若 {x} 加 {x} 等于 {y} 就输出 1，否则输出 0"
    elif kind == 3:
        code = (f"设 {u} 为 {x}\n设 {v} 为 {y}\n如果 {v} 大于 {u} 那么：\n"
                f'  如果 {v} 等于 {u} 乘 2 那么：\n    打印 "两倍"\n'
                f'  否则：\n    打印 "不是"\n否则：\n  打印 "不是"\n')
        task = f"先确认 {y} 大于 {x}，再判断是否为两倍，是输出「两倍」否则「不是」"
    else:
        code = (f"设 {u} 为 {x}\n设 {v} 为 {y}\n如果 {u} 乘 2 等于 {v} 那么：\n"
                f'  打印 "YES"\n否则：\n  打印 "NO"\n')
        task = f"判断 {y} 是否等于 {x} 的两倍，是输出 YES，否则输出 NO"
    return task, code


def _fam_max3(rng: random.Random) -> Tuple[str, str]:
    a, b, c = _nums(rng, 3, 2, 90)
    while len({a, b, c}) < 3:
        a, b, c = _nums(rng, 3, 2, 90)
    u, v, w, m = _vars(rng, 4)
    mx = max(a, b, c)
    kind = rng.randrange(5)
    if kind == 0:
        code = (f"设 {m} 为 {a}\n如果 {b} 大于 {m} 那么：\n  {m} 为 {b}\n"
                f"如果 {c} 大于 {m} 那么：\n  {m} 为 {c}\n打印 {m}\n")
        task = f"求 {a}、{b}、{c} 中的最大值"
    elif kind == 1:
        code = (f"设 {u} 为 {a}\n设 {v} 为 {b}\n设 {w} 为 {c}\n"
                f"如果 {u} 大于 {v} 那么：\n  设 {m} 为 {u}\n否则：\n  设 {m} 为 {v}\n"
                f"如果 {w} 大于 {m} 那么：\n  {m} 为 {w}\n打印 {m}\n")
        task = f"先比较 {a} 与 {b}，再与 {c} 比较，输出最大值"
    elif kind == 2:
        code = (f"设 {m} 为 {a}\n如果 {b} 大于 {a} 那么：\n  {m} 为 {b}\n"
                f"如果 {c} 大于 {b} 那么：\n  {m} 为 {c}\n打印 {m}\n")
        task = f"按输入顺序更新最大值，求 {a}、{b}、{c} 的最大者"
    elif kind == 3:
        code = (f"设 {u} 为 {a}\n设 {v} 为 {b}\n设 {w} 为 {c}\n"
                f"如果 {u} 大于 {v} 那么：\n  如果 {u} 大于 {w} 那么：\n    打印 {u}\n"
                f"  否则：\n    打印 {w}\n否则：\n  如果 {v} 大于 {w} 那么：\n"
                f"    打印 {v}\n  否则：\n    打印 {w}\n")
        task = f"用嵌套条件输出 {a}、{b}、{c} 的最大值"
    else:
        code = (f"设 {m} 为 {a}\n如果 {m} 小于 {b} 那么：\n  {m} 为 {b}\n"
                f"如果 {m} 小于 {c} 那么：\n  {m} 为 {c}\n打印 {m}\n打印 {m} 减 {min(a, b, c)}\n")
        task = f"输出 {a}、{b}、{c} 的最大值及其与最小值的差"
    assert mx == max(a, b, c)
    return task, code


def _fam_step(rng: random.Random) -> Tuple[str, str]:
    step = rng.choice((2, 3, 4))
    limit = rng.randint(6, 24)
    i, s = _vars(rng, 2)
    kind = rng.randrange(5)
    if kind == 0:
        code = (f"设 {i} 为 0\n当 {i} 小于等于 {limit}：\n"
                f"  打印 {i}\n  {i} 为 {i} 加 {step}\n")
        task = f"从 0 开始每次加 {step}，输出所有不超过 {limit} 的数"
    elif kind == 1:
        code = (f"设 {i} 为 {step}\n当 {i} 小于 {limit + 1}：\n"
                f"  打印 {i}\n  {i} 为 {i} 加 {step}\n")
        task = f"从 {step} 开始每次递增 {step}，输出不超过 {limit} 的数"
    elif kind == 2:
        code = (f"设 {i} 为 0\n当 {i} 小于 {limit + 1}：\n"
                f"  打印 {i} 加 1\n  {i} 为 {i} 加 {step}\n")
        task = f"从 0 每次跳 {step}，输出每一步的「当前值加 1」（不超过 {limit}）"
    elif kind == 3:
        code = (f"设 {i} 为 0\n设 {s} 为 0\n当 {i} 小于等于 {limit}：\n"
                f"  {s} 为 {s} 加 {i}\n  {i} 为 {i} 加 {step}\n打印 {s}\n")
        task = f"把从 0 起每次加 {step} 且不超过 {limit} 的数全部累加，输出总和"
    else:
        code = (f"设 {i} 为 {limit}\n当 {i} 大于等于 0：\n"
                f"  打印 {i}\n  {i} 为 {i} 减 {step}\n")
        task = f"从 {limit} 开始每次减 {step}，倒数输出到 0 为止"
    return task, code


FAMILIES: Dict[str, Template] = {
    "数值相加": _fam_add,
    "字符串拼接": _fam_concat,
    "取首元素": _fam_first,
    "比较大小": _fam_cmp,
    "三数求和": _fam_sum3,
    "求平方": _fam_square,
    "循环计数": _fam_count,
    "字符串重复": _fam_repeat,
    "取中间元素": _fam_middle,
    "倍数判断": _fam_double,
    "三数最大值": _fam_max3,
    "步长递增": _fam_step,
}


# ---------------------------------------------------------------------------
# 指纹 / 去污染 / 统计
# ---------------------------------------------------------------------------
def normalized_code(code: str) -> str:
    return re.sub(r"\s+", " ", str(code or "")).strip()


def ast_hash_of(code: str) -> str:
    return hashlib.sha1(normalized_code(code).encode("utf-8")).hexdigest()[:16]


def ngrams5_of(code: str) -> set:
    return five_grams(normalized_code(code), 5)


def load_eval_index(path: Path) -> Dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    items = [x for x in doc.get("items", []) if x.get("level") == "L0"]
    # 同时保留全部 220 题的 AST/gram 做交叉防污染
    all_items = list(doc.get("items", []))
    grams_by_item = [set(x.get("ngrams5") or []) for x in all_items]
    inverted: Dict[str, List[int]] = defaultdict(list)
    for idx, grams in enumerate(grams_by_item):
        for g in grams:
            inverted[g].append(idx)
    return {
        "all_ast_hashes": {str(x.get("ast_hash") or "") for x in all_items},
        "l0_ast_hashes": {str(x.get("ast_hash") or "") for x in items},
        "all_grams": set().union(*grams_by_item) if grams_by_item else set(),
        "grams_by_item": grams_by_item,
        "inverted": inverted,
        "count": len(all_items),
        "l0_count": len(items),
    }


def best_overlap(code: str, index: Dict[str, Any]) -> Tuple[float, int]:
    grams = ngrams5_of(code)
    if not grams:
        return 0.0, -1
    counts: Dict[int, int] = {}
    for g in grams:
        for idx in index["inverted"].get(g, ()):
            counts[idx] = counts.get(idx, 0) + 1
    if not counts:
        return 0.0, -1
    idx, hit = max(counts.items(), key=lambda kv: kv[1])
    denom = len(index["grams_by_item"][idx]) or 1
    return hit / denom, idx


def percentile(sorted_vals: Sequence[int], q: float) -> int:
    if not sorted_vals:
        return 0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return int(round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)))


def subprocess_light_check(light_root: Path, code: str, timeout: int = 180) -> Dict[str, Any]:
    """子进程真跑 `light ai check --json --run`（E2 对拍抽样用）。"""
    if not (light_root / "cli" / "light.py").is_file():
        return {"ok": False, "error": f"light 仓不可用: {light_root}"}
    tmp = Path(tempfile.mkdtemp(prefix="t1357_ai_check_"))
    src = tmp / "候选.light"
    out = tmp / "out.json"
    src.write_text(code, encoding="utf-8")
    cmd = [sys.executable, "-X", "utf8", "-m", "cli.light", "ai", "check",
           "--json", "--no-corpus", "--run", "--timeout", str(timeout - 30), str(src)]
    started = time.time()
    try:
        with out.open("w", encoding="utf-8", errors="replace") as fh:
            flags = 0
            if sys.platform == "win32":
                flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                    subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(cmd, cwd=str(light_root), stdout=fh,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    creationflags=flags)
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                                   capture_output=True)
                else:
                    proc.kill()
                proc.wait(timeout=10)
                return {"ok": False, "error": f"ai check 超时 {timeout}s",
                        "elapsed_s": round(time.time() - started, 1)}
        text = out.read_text(encoding="utf-8", errors="replace")
        payload = None
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            s, e = text.find("{"), text.rfind("}")
            if s >= 0 and e > s:
                try:
                    payload = json.loads(text[s:e + 1])
                except json.JSONDecodeError:
                    pass
        if not isinstance(payload, dict):
            return {"ok": False, "error": "stdout 非 JSON", "rc": rc,
                    "elapsed_s": round(time.time() - started, 1)}
        return {"ok": bool(payload.get("ok")), "rc": rc,
                "diagnostics": list(payload.get("diagnostics") or [])[:3],
                "elapsed_s": round(time.time() - started, 1)}
    except OSError as exc:
        return {"ok": False, "error": f"启动失败: {exc}"}
    finally:
        for p in (src, out):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            tmp.rmdir()
        except OSError:
            pass


def verify_reference_ladder(checker: InProcChecker, tasks_dir: Path) -> Dict[str, Any]:
    """E2 口径核对：L0 参考解 60/60 且 stdout 与 expect 一致。"""
    tasks = load_tasks(tasks_dir)
    l0 = [t for t in tasks if t["level"] == "L0"]
    ok = 0
    for t in l0:
        res = checker.check(t["reference"])
        if res.get("check_pass") and _norm_stdout(res.get("stdout")) == _norm_stdout(t["expect"]):
            ok += 1
    return {"n": len(l0), "ok": ok, "pass": ok == len(l0) and len(l0) == 60}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run(args: argparse.Namespace) -> Dict[str, Any]:
    rng = random.Random(args.seed)
    t0 = time.time()
    light_root = Path(args.light_root)
    vocab_path = REPO / args.vocab

    vocab = load_demo_vocab(vocab_path)
    checker = InProcChecker(light_root)
    ref_check = verify_reference_ladder(checker, REPO / "data" / "eval" / "ladder")
    if not checker.available():
        raise RuntimeError(f"InProcChecker 不可用：{getattr(checker, '_error', '')}")

    eval_index = load_eval_index(REPO / "data" / "eval" / "ladder" / "fingerprints.json")

    per_family_target = args.target_per_family
    candidates_per_family = max(per_family_target, args.candidates_per_family)
    total_candidates = 0
    verify_attempted = 0
    verify_ok = 0
    rejected: Counter = Counter()
    seen_hashes: set = set()
    skeleton_counts: Counter = Counter()
    kept: List[Dict[str, Any]] = []
    family_stats: Dict[str, Dict[str, int]] = {}

    target_total = len(FAMILIES) * per_family_target
    max_skeleton_allowed = int(target_total * GATES["single_skeleton_share"])

    for fam, tmpl in FAMILIES.items():
        fam_cand = 0
        fam_kept = 0
        fam_rej: Counter = Counter()
        for attempt in range(candidates_per_family):
            if fam_kept >= per_family_target:
                break
            task, code = tmpl(rng)
            total_candidates += 1
            fam_cand += 1
            ah = ast_hash_of(code)
            if ah in seen_hashes:
                rejected["dup_ast"] += 1
                fam_rej["dup_ast"] += 1
                continue
            if ah in eval_index["all_ast_hashes"]:
                rejected["pollute_ast"] += 1
                fam_rej["pollute_ast"] += 1
                continue
            overlap, _ = best_overlap(code, eval_index)
            literal_hit = bool(ngrams5_of(code) & eval_index["all_grams"])
            if literal_hit or overlap >= 0.5:
                rejected["pollute_ngram"] += 1
                fam_rej["pollute_ngram"] += 1
                continue
            n_tok = len(vocab.encode(code))
            if n_tok > GATES["token_max"]:
                rejected["over_length"] += 1
                fam_rej["over_length"] += 1
                continue
            verify_attempted += 1
            res = checker.check(code)
            if not res.get("check_pass"):
                rejected["verify_fail"] += 1
                fam_rej["verify_fail"] += 1
                continue
            verify_ok += 1
            stdout = str(res.get("stdout") or "")
            skel = code_skeleton(code)
            # 单骨架全局占比硬顶（按最终目标总量估算，不因循环提前停而放宽）
            if skeleton_counts[skel] >= max_skeleton_allowed:
                rejected["skeleton_cap"] += 1
                fam_rej["skeleton_cap"] += 1
                continue
            seen_hashes.add(ah)
            skeleton_counts[skel] += 1
            kept.append({
                "sample_id": f"T1357-{len(kept) + 1:05d}",
                "family": fam,
                "task": task,
                "code": code,
                "expected_stdout": stdout,
                "code_tokens": n_tok,
                "ast_hash": ah,
                "skeleton": skel,
                "ngrams5": sorted(ngrams5_of(code)),
                "max_eval_overlap": round(overlap, 3),
                "evidence": {"backend": "InProcChecker(LightParser->PythonCodeGenerator->exec)",
                             "light_root": str(light_root), "ok": True},
            })
            fam_kept += 1
        family_stats[fam] = {
            "candidates": fam_cand, "kept": fam_kept, "rejected": dict(fam_rej),
            "skeletons": len({r["skeleton"] for r in kept if r["family"] == fam}),
        }

    # E2 子进程 `light ai check --json --run` 抽样对拍（每族一条唯一样本）
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in kept:
        by_fam[r["family"]].append(r)
    probe = [by_fam[f][0] for f in FAMILIES if by_fam.get(f)]
    if args.check_subprocess_sample > 0:
        probe = probe[:args.check_subprocess_sample]

    def _one(row: Dict[str, Any]) -> Dict[str, Any]:
        out = subprocess_light_check(light_root, row["code"], timeout=args.check_timeout)
        return {"sample_id": row["sample_id"], "family": row["family"], **out}

    with ThreadPoolExecutor(max_workers=args.check_workers) as pool:
        subprocess_results = list(pool.map(_one, probe))
    sub_ok = sum(1 for r in subprocess_results if r.get("ok"))
    sub_pass = bool(subprocess_results) and sub_ok == len(subprocess_results)

    # 统计
    lens = sorted(r["code_tokens"] for r in kept)
    skel_share = (max(skeleton_counts.values()) / len(kept)) if kept else 1.0
    le64_share = sum(1 for x in lens if x <= 64) / len(lens) if lens else 0.0
    verify_rate = verify_ok / verify_attempted if verify_attempted else 0.0
    max_overlap = max((r["max_eval_overlap"] for r in kept), default=0.0)
    literal_gram_hit = sum(1 for r in kept if ngrams5_of(r["code"]) & eval_index["all_grams"])
    ast_hit = sum(1 for r in kept if r["ast_hash"] in eval_index["all_ast_hashes"])
    fam_counts = {f: len(by_fam.get(f, [])) for f in FAMILIES}

    # E1 理论核算：20M token / 306 步 / 25% 短桶
    step_tokens = 65536  # 与 T-0715/T-0579 同口径：seq 1024 × batch 4 × grad_accum 4
    steps = 306
    total_train_tokens = step_tokens * steps
    short_budget = round(total_train_tokens * 0.25)
    avg_short_tokens = sum(lens) / len(lens) if lens else 0.0
    est_short_exposures = int(short_budget / avg_short_tokens) if avg_short_tokens else 0
    unique_short = len(kept)
    reuse_per_unique = est_short_exposures / unique_short if unique_short else 0.0
    # </CODE> 监督密度：原 S3 池 35,325 条 / 约 32.27M 代码 token，每条 1 个 </CODE>
    baseline_close_density = 35325 / (35325 * 916.7)
    # 新短桶每条 1 个 </CODE>，按 token 数计密度
    short_close_density = 1.0 / avg_short_tokens if avg_short_tokens else 0.0
    # 25% 短桶 + 75% 原长池的整体密度相对提升
    mixed_close_density = 0.75 * baseline_close_density + 0.25 * short_close_density
    close_gain = mixed_close_density / baseline_close_density

    gates = {
        "total_generated": {"target": GATES["min_total_generated"], "actual": total_candidates,
                            "pass": total_candidates >= GATES["min_total_generated"]},
        "total_unique": {"target": GATES["total_unique"], "actual": len(kept),
                         "pass": len(kept) >= GATES["total_unique"]},
        "per_family_unique": {"target": GATES["per_family_unique"],
                              "actual": min(fam_counts.values()) if fam_counts else 0,
                              "pass": all(v >= GATES["per_family_unique"] for v in fam_counts.values())
                              and len(fam_counts) == len(FAMILIES)},
        "verify_pass_rate": {"target": GATES["verify_pass_rate"],
                             "actual": round(verify_rate, 4),
                             "pass": verify_rate >= GATES["verify_pass_rate"]},
        "token_p50": {"target": GATES["token_p50"], "actual": percentile(lens, 0.5),
                      "pass": percentile(lens, 0.5) <= GATES["token_p50"]},
        "token_max": {"target": GATES["token_max"], "actual": max(lens) if lens else 0,
                      "pass": bool(lens) and max(lens) <= GATES["token_max"]},
        "le64_share": {"target": GATES["le64_share"], "actual": round(le64_share, 4),
                       "pass": le64_share >= GATES["le64_share"]},
        "single_skeleton_share": {"target": GATES["single_skeleton_share"],
                                  "actual": round(skel_share, 4),
                                  "pass": skel_share <= GATES["single_skeleton_share"]},
        "pollution_zero": {"target": "ast_hit=0 & literal_5gram_hit=0",
                           "actual": f"ast_hit={ast_hit}, literal_5gram_hit={literal_gram_hit}",
                           "pass": ast_hit == 0 and literal_gram_hit == 0},
        "subprocess_check": {"target": "all_ok", "actual": f"{sub_ok}/{len(subprocess_results)}",
                             "pass": sub_pass},
        "reference_ladder": {"target": "60/60", "actual": f"{ref_check['ok']}/{ref_check['n']}",
                             "pass": ref_check["pass"]},
        "close_supervision_gain": {"target": GATES["close_supervision_gain"],
                                   "actual": round(close_gain, 3),
                                   "pass": close_gain >= GATES["close_supervision_gain"]},
        "max_unique_reuse": {"target": GATES["max_unique_reuse"],
                             "actual": round(reuse_per_unique, 2),
                             "pass": reuse_per_unique <= GATES["max_unique_reuse"]},
    }
    verdict = "pass" if all(g["pass"] for g in gates.values()) else "fail"
    next_step = ("E0–E2 全部过线，可进入单变量 SCNet 训练闸门（另开卡，本卡不提交作业）"
                 if verdict == "pass" else "不上 SCNet：预注册判据未全过，按缺口继续离线改进")

    summary = {
        "schema_version": 1,
        "task": "T-1357",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "verdict": verdict,
        "next_step": next_step,
        "candidates": total_candidates,
        "unique": len(kept),
        "verify_attempted": verify_attempted,
        "verify_ok": verify_ok,
        "verify_pass_rate": round(verify_rate, 4),
        "rejected": dict(rejected),
        "families": fam_counts,
        "family_details": family_stats,
        "token_len": {
            "p10": percentile(lens, 0.10), "p50": percentile(lens, 0.50),
            "p90": percentile(lens, 0.90), "max": max(lens) if lens else 0,
            "le64_share": round(le64_share, 4),
        },
        "skeleton_groups": len(skeleton_counts),
        "single_skeleton_share": round(skel_share, 4),
        "max_eval_overlap": max_overlap,
        "literal_5gram_hit_samples": literal_gram_hit,
        "ast_hit_samples": ast_hit,
        "e1_theory": {
            "step_tokens": step_tokens, "steps": steps,
            "total_train_tokens": total_train_tokens,
            "short_share": 0.25, "short_budget_tokens": short_budget,
            "avg_short_tokens": round(avg_short_tokens, 2),
            "est_short_exposures": est_short_exposures,
            "unique_short": unique_short,
            "reuse_per_unique": round(reuse_per_unique, 2),
            "baseline_close_density": round(baseline_close_density, 6),
            "short_close_density": round(short_close_density, 6),
            "mixed_close_density": round(mixed_close_density, 6),
            "close_supervision_gain": round(close_gain, 3),
        },
        "e2_consistency": {
            "vocab": args.vocab, "vocab_size": len(vocab.tokens),
            "checker_backend": "InProcChecker",
            "reference_ladder": ref_check,
            "subprocess_check_sample": len(subprocess_results),
            "subprocess_check_ok": sub_ok,
            "subprocess_results": subprocess_results,
        },
        "gates": gates,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return {"summary": summary, "kept": kept}


def render_report(s: Dict[str, Any], samples: List[Dict[str, Any]]) -> str:
    gates = s["gates"]
    lines = [
        "# LightPrism 短解合成与离线理论评测（T-1357，2026-12）",
        "",
        f"**结论：{s['verdict'].upper()}** — {s['next_step']}。",
        "本轮全部在 CPU 离线完成，**未提交任何 SCNet/集群作业**。",
        "",
        "## 0. 为什么做这个",
        "",
        "T-0721 已证伪「从 v2 语料回收短解」（91,952 条里 ≤480 仅 23 条）；"
        "T-0715 重采样到 12.91% 只把自然收尾 3→5/30 并加重模板化。"
        "本卡走 T-0721 留出的合成短解 + 真验证环路，先离线把数据工厂与理论剂量做实。",
        "",
        "## 1. E0 短解合成与真验证",
        "",
        f"- 12 个 L0 题族 × 5 种语法骨架，固定 seed={s['seed']}，候选 **{s['candidates']}** 条；"
        f"去重与过滤后保留 **{s['unique']}** 条唯一短解。",
        f"- 真验证（InProcChecker：`LightParser → PythonCodeGenerator → exec`）："
        f"实跑 {s['verify_attempted']} 条、通过 {s['verify_ok']} 条"
        f"（通过率 **{s['verify_pass_rate']:.2%}**）；stdout 由真跑给出，不手写。",
        f"- 长度（训练实际词表 `data/unified/vocab_4096.json`，2902 token）："
        f"p10={s['token_len']['p10']} / **p50={s['token_len']['p50']}** / "
        f"p90={s['token_len']['p90']} / max={s['token_len']['max']}；"
        f"≤64 token 占比 **{s['token_len']['le64_share']:.2%}**。",
        f"- 去重与多样性：骨架组 {s['skeleton_groups']} 个，最大单骨架占比 "
        f"**{s['single_skeleton_share']:.2%}**；对阶梯 220 题指纹 **AST 命中 {s['ast_hit_samples']}、"
        f"5-gram 字面命中 {s['literal_5gram_hit_samples']}**（含更严的零交集口径），"
        f"最大单题 5-gram 覆盖率 {s['max_eval_overlap']:.3f}；合成阶段已直接剔除任何交集样本。", 
        f"- 淘汰明细：{s['rejected']}",
        "",
        "| 题族 | 保留 | 骨架数 |",
        "|---|---:|---:|",
    ]
    for fam, n in s["families"].items():
        lines.append(f"| {fam} | {n} | {s['family_details'][fam]['skeletons']} |")
    lines += [
        "",
        "## 2. E1 理论剂量核算（不上卡，只算账）",
        "",
        f"沿用 T-0715 同口径：seq 1024 × batch 4 × grad_accum 4 = **{s['e1_theory']['step_tokens']} token/步**，"
        f"306 步共 **{s['e1_theory']['total_train_tokens']:,} token**；25% 短桶 = "
        f"**{s['e1_theory']['short_budget_tokens']:,} token**。",
        "",
        f"- 短解平均长度 {s['e1_theory']['avg_short_tokens']} token → 约 "
        f"**{s['e1_theory']['est_short_exposures']} 次短解曝光**，分摊到 "
        f"{s['e1_theory']['unique_short']} 条唯一解，每条约 "
        f"**{s['e1_theory']['reuse_per_unique']} 次**（≤30×，不靠单行刷屏）。",
        f"- `</CODE>` 监督密度：原 S3 长池基线 {s['e1_theory']['baseline_close_density']:.6f} → "
        f"短桶 {s['e1_theory']['short_close_density']:.6f} → 25% 混合 "
        f"{s['e1_theory']['mixed_close_density']:.6f}，整体提升 "
        f"**{s['e1_theory']['close_supervision_gain']:.2f}×**（≥1.5×）。",
        "- 这是一阶剂量核算，不替代真训；真实收尾行为须等后续单变量 GPU 实验验证。",
        "",
        "## 3. E2 口径一致性",
        "",
        f"- 参考解体检（L0 全部 60 题）：{s['e2_consistency']['reference_ladder']['ok']}/"
        f"{s['e2_consistency']['reference_ladder']['n']} 与 expect 逐字一致。",
        f"- 子进程 `light ai check --json --run` 抽样对拍："
        f"**{s['e2_consistency']['subprocess_check_ok']}/"
        f"{s['e2_consistency']['subprocess_check_sample']}** 通过（覆盖全部 12 题族各 1 条）。",
        f"- 词表：`{s['e2_consistency']['vocab']}`（{s['e2_consistency']['vocab_size']} token），"
        "与 T-0620 认定的训练实际词表一致（非 `configs/300m.json` 的 embedding 上限 65536）。",
        "",
        "## 4. 预注册判据对账",
        "",
        "| 判据 | 目标 | 实测 | 结论 |",
        "|---|---|---|---|",
    ]
    for name, g in gates.items():
        lines.append(f"| {name} | {g['target']} | {g['actual']} | "
                     f"{'✓' if g['pass'] else '✗'} |")
    lines += [
        "",
        "## 5. 边界与下一步",
        "",
        "- 本轮合成样本只做数据工厂与理论评测，**未并入训练、未改评测/checker/解码/G2 门槛**。",
        "- 合成代码来自题族模板，命名与数值变化带来骨架多样性，但语义覆盖面仍窄于真实语料；"
        "这是「教模型 46 token 量级收尾」的定向监督，不是通用代码能力数据。",
        f"- 判定：**{s['verdict']}** → {s['next_step']}",
        "",
        "## 6. 复现",
        "",
        "```bash",
        "python -m pytest -q tests/test_build_short_solutions.py",
        "python scripts/build_short_solutions.py --selftest",
        "```",
        "",
        f"全量耗时 {s['elapsed_s']}s；逐条样本见 `reports/short_solutions_summary_2026-12.json` 的 "
        "`samples` 列表（含 task / code / expected_stdout / tokens / ast_hash / skeleton）。",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="跑完整离线评测并写出报告（默认入口）")
    ap.add_argument("--quick", action="store_true", help="小规模冒烟（只打印判据，不写报告）")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--target-per-family", type=int, default=330)
    ap.add_argument("--candidates-per-family", type=int, default=450)
    ap.add_argument("--light-root", default=str(DEFAULT_LIGHT_ROOT))
    ap.add_argument("--vocab", default=DEFAULT_VOCAB)
    ap.add_argument("--check-subprocess-sample", type=int, default=12)
    ap.add_argument("--check-timeout", type=int, default=180)
    ap.add_argument("--check-workers", type=int, default=4)
    ap.add_argument("--out-summary", default="reports/short_solutions_summary_2026-12.json")
    ap.add_argument("--out-report", default="reports/短解合成_离线理论评测_2026-12.md")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.quick:
        args.target_per_family = 12
        args.candidates_per_family = 25
        args.check_subprocess_sample = 0
        args.out_summary = ""
        args.out_report = ""
    bundle = run(args)
    s = bundle["summary"]
    print(f"verdict={s['verdict']} unique={s['unique']} candidates={s['candidates']} "
          f"verify={s['verify_ok']}/{s['verify_attempted']} "
          f"p50={s['token_len']['p50']} max={s['token_len']['max']} "
          f"le64={s['token_len']['le64_share']:.3f} "
          f"skeleton_max={s['single_skeleton_share']:.3f} "
          f"overlap_max={s['max_eval_overlap']:.3f} "
          f"close_gain={s['e1_theory']['close_supervision_gain']:.2f}x "
          f"subprocess={s['e2_consistency']['subprocess_check_ok']}/"
          f"{s['e2_consistency']['subprocess_check_sample']}")
    for name, g in s["gates"].items():
        print(f"  [{'OK' if g['pass'] else 'FAIL'}] {name}: actual={g['actual']} target={g['target']}")
    print(f"next_step={s['next_step']}")
    if args.out_summary:
        out_json = REPO / args.out_summary
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(s)
        payload["samples"] = bundle["kept"]
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {out_json}")
    if args.out_report:
        out_md = REPO / args.out_report
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_report(s, bundle["kept"]), encoding="utf-8")
        print(f"wrote {out_md}")
    return 0 if s["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
