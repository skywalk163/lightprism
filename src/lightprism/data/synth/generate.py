"""程序采样：类别 × 规模 → AST。

采样器维护「已定义变量」集合，随机插入的分支只引用已定义名字，保证生成的程序
真能跑通（这是「现跑证据」的前提）。骨架分散靠**随机插入 + 随机结构**获得：
参数换值不改骨架，插入的 if/while/print/let 才会改骨架。
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

Program = Tuple[tuple, ...]

#: 五路来源（卡面要求缺一不可）。
SOURCES = ("light_source", "translation", "syntax_synth", "task_program", "decision_err")

#: 六类 + 通用。
CATEGORIES = ("数学运算", "字符串处理", "列表操作", "条件分支", "循环迭代", "函数封装", "通用程序")

#: 模板家族 → 允许的样本占比上限（卡面：单模板家族 ≤5%）。
FAMILY_CAP = 0.05

VARS = ("甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸",
        "子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉",
        "戌", "亥", "东", "南", "西", "北", "春", "夏", "秋", "冬")
WORDS = ("光明", "代码", "数据", "训练", "样本", "验证", "语法", "骨架", "测试", "缓存",
         "仓库", "分支", "提交", "构建", "清单", "指纹", "家族", "预算", "报告", "流水线")


class Sampler:
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.defined: List[str] = []
        #: 只给「整数变量」建索引：比较 / 循环上界只允许引用它们
        self.numeric: List[str] = []

    # ---- 基础构件 ---------------------------------------------------
    def new_var(self, prefix: str = "", numeric: bool = False) -> str:
        for _ in range(40):
            name = prefix + self.rng.choice(VARS)
            if name not in self.defined:
                self.defined.append(name)
                if numeric:
                    self.numeric.append(name)
                return name
        name = prefix + f"变量{len(self.defined)}"
        self.defined.append(name)
        return name

    def any_var(self, numeric: bool = False) -> str:
        pool = self.numeric if numeric else self.defined
        return self.rng.choice(pool or self.defined)

    def integer(self, lo: int = 0, hi: int = 99) -> tuple:
        return ("int", self.rng.randint(lo, hi))

    def text(self) -> tuple:
        return ("str", self.rng.choice(WORDS))

    def int_list(self, size: int | None = None, hi: int = 60) -> tuple:
        size = size or self.rng.randint(3, 7)
        return ("list", [("int", self.rng.randint(0, hi)) for _ in range(size)])

    def let(self, expr: tuple, prefix: str = "") -> tuple:
        return ("let", self.new_var(prefix), expr)

    # ---- 各类别程序 -------------------------------------------------
    def math_program(self) -> List[tuple]:
        a, b = self.new_var(numeric=True), self.new_var(numeric=True)
        return [
            ("let", a, self.integer()),
            ("let", b, self.integer(1, 20)),
            ("print", ("bin", "+", ("var", a), ("var", b))),
            ("print", ("bin", "*", ("var", a), ("var", b))),
            ("print", ("bin", "-", ("bin", "*", ("var", b), ("var", a)), ("var", b))),
        ]

    def string_program(self) -> List[tuple]:
        s = self.new_var("文")
        counter = self.new_var("次", numeric=True)
        stmts: List[tuple] = [("let", s, self.text()), ("let", counter, ("int", 0)),
                              ("print", ("var", s)),
                              ("print", ("str", "结果："))]
        for _ in range(self.rng.randint(1, 3)):
            t = self.new_var("新")
            stmts += [("let", t, self.text()), ("print", ("var", t))]
        return stmts

    def list_program(self) -> List[tuple]:
        data, total = self.new_var("表"), self.new_var("和")
        return [
            ("let", data, self.int_list()),
            ("let", total, ("int", 0)),
            ("for", "项", ("var", data),
             [("assign", total, ("bin", "+", ("var", total), ("var", "项")))]),
            ("print", ("var", total)),
            ("print", ("idx", ("var", data), ("int", 0))),
            ("print", ("idx", ("var", data), ("int", 1))),
        ]

    def cond_program(self) -> List[tuple]:
        x, y = self.new_var(numeric=True), self.new_var(numeric=True)
        return [
            ("let", x, self.integer()),
            ("let", y, self.integer()),
            ("if", ("cmp", ">", ("var", x), ("var", y)),
             [("print", ("str", "前者大"))], [("print", ("str", "后者大"))]),
            ("if", ("cmp", "==", ("bin", "+", ("var", x), ("int", 1)), ("var", y)),
             [("print", ("str", "相邻"))], []),
        ]

    def loop_program(self) -> List[tuple]:
        acc, seq = self.new_var("累", numeric=True), self.new_var("序列")
        limit = self.rng.randint(2, 9)
        return [
            ("let", acc, ("int", 0)),
            ("let", "计数", ("int", 0)),
            ("let", seq, self.int_list(4)),
            ("while", "计数", ("int", limit),
             [("assign", acc, ("bin", "+", ("var", acc), ("var", "计数"))),
              ("assign", "计数", ("bin", "+", ("var", "计数"), ("int", 1)))]),
            ("print", ("var", acc)),
            ("for", "项", ("var", seq),
             [("print", ("bin", "*", ("var", "项"), ("int", 2)))]),
        ]

    def func_program(self) -> List[tuple]:
        name = self.rng.choice(("求和", "加权", "翻倍", "累加", "合并"))
        a, b = "甲", "乙"
        body = [("let", "临时", ("bin", "+", ("var", a), ("var", b))),
                ("print", ("var", "临时"))]
        return [
            ("func", name, (a, b), body, ("bin", "*", ("var", "临时"), ("int", 2))),
            ("let", self.new_var("结", numeric=True),
             ("call", name, (self.integer(), self.integer()))),
        ]

    # ---- 随机插入：拉开骨架 -----------------------------------------
    def filler(self) -> List[tuple]:
        kind = self.rng.choice(("if", "while", "print", "let", "for"))
        if kind == "if":
            return [("if", ("cmp", self.rng.choice((">", "<", ">=", "<=")),
                            ("var", self.any_var(numeric=True)), ("int", self.rng.randint(0, 30))),
                     [("print", self.text())], [("print", self.integer())])]
        if kind == "while":
            var = self.new_var("循", numeric=True)
            return [("let", var, ("int", 0)),
                    ("while", var, ("int", self.rng.randint(1, 4)),
                     [("print", ("var", var)),
                      ("assign", var, ("bin", "+", ("var", var), ("int", 1)))])]
        if kind == "for":
            return [("for", "项", self.int_list(3),
                     [("print", ("bin", "+", ("var", "项"), ("int", self.rng.randint(0, 9))))])]
        if kind == "let":
            return [("let", self.new_var("临"), self.integer())]
        return [("print", self.text())]

    def extra(self) -> List[tuple]:
        """一段稍长的语句块，换更深的骨架。"""
        kind = self.rng.choice(("nest_if", "nest_loop", "accumulate"))
        if kind == "nest_if":
            return [("if", ("cmp", ">", ("var", self.any_var(numeric=True)), ("int", 5)),
                     [("if", ("cmp", "<", ("var", self.any_var(numeric=True)), ("int", 40)),
                       [("print", ("str", "内层"))], [("print", ("str", "外层"))])],
                     [("print", ("str", "否则"))])]
        if kind == "nest_loop":
            outer = self.new_var("外", numeric=True)
            inner = self.new_var("内", numeric=True)
            return [("let", outer, ("int", 0)), ("let", inner, ("int", 0)),
                    ("while", outer, ("int", 2),
                     [("while", inner, ("int", 2),
                       [("print", ("bin", "+", ("var", outer), ("var", inner))),
                        ("assign", inner, ("bin", "+", ("var", inner), ("int", 1)))]),
                      ("assign", inner, ("int", 0)),
                      ("assign", outer, ("bin", "+", ("var", outer), ("int", 1)))])]
        acc = self.new_var("累", numeric=True)
        return [("let", acc, ("int", 0)),
                ("for", "项", self.int_list(5),
                 [("assign", acc, ("bin", "+", ("var", "项"), ("int", 1))),
                  ("print", ("var", acc))])]


    # ---- 调度 -------------------------------------------------------
    def program(self, category: str, size: int = 40) -> tuple:
        builders = {
            "数学运算": self.math_program,
            "字符串处理": self.string_program,
            "列表操作": self.list_program,
            "条件分支": self.cond_program,
            "循环迭代": self.loop_program,
            "函数封装": self.func_program,
            "通用程序": self.math_program,
        }
        stmts: List[tuple] = list(builders[category]())
        guard = 0
        while len(stmts) < size and guard < size * 4:
            guard += 1
            block = self.extra() if self.rng.random() < 0.35 else self.filler()
            # 只往尾部追加：块内新建的变量一定在引用之前定义（顺序敏感）
            stmts.extend(block)
        return tuple(stmts)


def sample_program(seed: int, category: str, size: int = 40) -> Program:
    """确定性入口：同 seed + 类别 → 同一程序。"""
    return Sampler(seed).program(category, size)
