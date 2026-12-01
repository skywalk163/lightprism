"""程序 AST：元组表示 + AST 骨架指纹。

刻意不用 dataclass：合成侧一秒要出几万个程序，元组的构造 / 比较 / 哈希都更省。
节点形态：

语句
    ("let", 名字, 表达式)
    ("print", 表达式)
    ("if", 条件, 语句表, 语句表)
    ("for", 变量, 列表表达式, 语句表)
    ("while", 循环变量, 上界表达式, 语句表)
    ("func", 函数名, 参数表, 语句表, 返回表达式|None)

表达式
    ("int", n) ("str", s) ("var", 名) ("bin", 运算符, 左, 右)
    ("list", [表达式]) ("idx", 列表表达式, 下标) ("len", 表达式)
    ("call", 名, [参数]) ("cmp", 运算符, 左, 右)
"""

from __future__ import annotations

import hashlib
from typing import Iterable, List, Sequence, Tuple

Program = Tuple[Tuple, ...]

STATEMENT_KINDS = ("let", "print", "if", "for", "while", "func")
EXPR_KINDS = ("int", "str", "var", "bin", "list", "idx", "len", "call", "cmp")


def _is_node(value) -> bool:
    return isinstance(value, tuple) and bool(value) and isinstance(value[0], str)


def walk(node) -> Iterable[tuple]:
    """先序遍历：产出所有节点（语句体既可能是 list 也可能是 tuple）。"""
    if _is_node(node):
        yield node
        for part in node[1:]:
            yield from walk(part)
    elif isinstance(node, (list, tuple)):
        for part in node:
            yield from walk(part)


def skeleton(program: Sequence) -> str:
    """结构骨架：只保留节点种类与子结构形状，不含任何字面量 / 标识符。

    同一骨架 = 同一程序家族（模板换参数），用于去重与多样性统计。
    """
    out: List[str] = []

    def visit(node, depth: int) -> None:
        if _is_node(node):
            out.append(f"{depth}:{node[0]}")
            for part in node[1:]:
                visit(part, depth + 1)
        elif isinstance(node, (list, tuple)):
            out.append(f"{depth}:[]")
            for part in node:
                visit(part, depth + 1)

    visit(program, 0)
    return "/".join(out)


def skeleton_hash(program: Sequence) -> str:
    return hashlib.sha256(skeleton(program).encode("utf-8")).hexdigest()[:16]


def canonical_hash(text: str) -> str:
    """源码级精确去重：按行去尾空白 + 压缩空行后取 sha256。"""
    lines = [line.rstrip() for line in str(text).strip().splitlines()]
    squash = [line for line in lines if line]
    return hashlib.sha256("\n".join(squash).encode("utf-8")).hexdigest()


def statement_kind(node: tuple) -> str:
    return str(node[0]) if isinstance(node, tuple) else "?"
