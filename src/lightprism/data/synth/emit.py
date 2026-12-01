"""AST → 光明源码 / Python 源码。

只覆盖合成器实际会产出的子集：变量、整数/字符串、加减乘、比较、列表与下标、
``如果/否则``、``当``、``遍历``、``段落/返回``、``打印``。刻意避开除法与浮点，
让「光明跑出来的 stdout」和「Python 跑出来的 stdout」逐字可比。
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

LIGHT_BIN = {"+": "加", "-": "减", "*": "乘"}
PY_BIN = {"+": "+", "-": "-", "*": "*"}
LIGHT_CMP = {
    ">": "大于",
    "<": "小于",
    "==": "等于",
    ">=": "大于等于",
    "<=": "小于等于",
    "!=": "不等于",
}
PY_CMP = {">": ">", "<": "<", "==": "==", ">=": ">=", "<=": "<=", "!=": "!="}


def _expr_light(node: tuple) -> str:
    kind = node[0]
    if kind == "int":
        return str(node[1])
    if kind == "str":
        return '"' + str(node[1]).replace('"', '\\"') + '"'
    if kind == "var":
        return str(node[1])
    if kind == "bin":
        return f"{_expr_light(node[2])} {LIGHT_BIN[node[1]]} {_expr_light(node[3])}"
    if kind == "list":
        return "[" + ", ".join(_expr_light(x) for x in node[1]) + "]"
    if kind == "idx":
        return f"{_expr_light(node[1])}[{_expr_light(node[2])}]"
    if kind == "call":
        args = ", ".join(_expr_light(x) for x in node[2])
        return f"{node[1]}({args})"
    if kind == "cmp":
        return f"{_expr_light(node[2])} {LIGHT_CMP[node[1]]} {_expr_light(node[3])}"
    raise ValueError(f"未知表达式节点：{kind}")


def _stmts_light(stmts: Sequence[tuple], indent: int) -> List[str]:
    pad = "  " * indent
    out: List[str] = []
    for stmt in stmts:
        kind = stmt[0]
        if kind == "let":
            out.append(f"{pad}设 {stmt[1]} 为 {_expr_light(stmt[2])}")
        elif kind == "print":
            out.append(f"{pad}打印 {_expr_light(stmt[1])}")
        elif kind == "if":
            out.append(f"{pad}如果 {_expr_light(stmt[1])} 那么：")
            out.extend(_stmts_light(stmt[2], indent + 1) or [f"{pad}  设 空操作 为 0"])
            if stmt[3]:
                out.append(f"{pad}否则：")
                out.extend(_stmts_light(stmt[3], indent + 1))
        elif kind == "for":
            out.append(f"{pad}遍历 {stmt[1]} 在 {_expr_light(stmt[2])}：")
            out.extend(_stmts_light(stmt[3], indent + 1) or [f"{pad}  设 空操作 为 0"])
        elif kind == "while":
            out.append(f"{pad}当 {stmt[1]} 小于 {_expr_light(stmt[2])}：")
            out.extend(_stmts_light(stmt[3], indent + 1) or [f"{pad}  设 空操作 为 0"])
        elif kind == "func":
            params = ", ".join(stmt[2])
            out.append(f"{pad}段落 {stmt[1]}({params})：")
            body = list(stmt[3])
            if stmt[4] is not None:
                body = body + [("return", stmt[4])]
            out.extend(_stmts_light(body, indent + 1) or [f"{pad}  返回 0"])
        elif kind == "return":
            out.append(f"{pad}返回 {_expr_light(stmt[1])}")
        elif kind == "assign":
            out.append(f"{pad}{stmt[1]} 为 {_expr_light(stmt[2])}")
        elif kind == "break":
            out.append(f"{pad}断")
        else:
            raise ValueError(f"未知语句节点：{kind}")
    return out


def to_light(program: Sequence[tuple]) -> str:
    return "\n".join(_stmts_light(program, 0)) + "\n"


def _expr_py(node: tuple) -> str:
    kind = node[0]
    if kind == "int":
        return str(node[1])
    if kind == "str":
        return '"' + str(node[1]).replace('"', '\\"') + '"'
    if kind == "var":
        return str(node[1])
    if kind == "bin":
        return f"({_expr_py(node[2])} {PY_BIN[node[1]]} {_expr_py(node[3])})"
    if kind == "list":
        return "[" + ", ".join(_expr_py(x) for x in node[1]) + "]"
    if kind == "idx":
        return f"{_expr_py(node[1])}[{_expr_py(node[2])}]"
    if kind == "call":
        args = ", ".join(_expr_py(x) for x in node[2])
        return f"{node[1]}({args})"
    if kind == "cmp":
        return f"({_expr_py(node[2])} {PY_CMP[node[1]]} {_expr_py(node[3])})"
    raise ValueError(f"未知表达式节点：{kind}")


def _stmts_py(stmts: Sequence[tuple], indent: int) -> List[str]:
    pad = "    " * indent
    out: List[str] = []
    for stmt in stmts:
        kind = stmt[0]
        if kind == "let":
            out.append(f"{pad}{stmt[1]} = {_expr_py(stmt[2])}")
        elif kind == "print":
            out.append(f"{pad}print({_expr_py(stmt[1])})")
        elif kind == "if":
            out.append(f"{pad}if {_expr_py(stmt[1])}:")
            out.extend(_stmts_py(stmt[2], indent + 1) or [f"{pad}    pass"])
            if stmt[3]:
                out.append(f"{pad}else:")
                out.extend(_stmts_py(stmt[3], indent + 1))
        elif kind == "for":
            out.append(f"{pad}for {stmt[1]} in {_expr_py(stmt[2])}:")
            out.extend(_stmts_py(stmt[3], indent + 1) or [f"{pad}    pass"])
        elif kind == "while":
            out.append(f"{pad}while {stmt[1]} < {_expr_py(stmt[2])}:")
            out.extend(_stmts_py(stmt[3], indent + 1) or [f"{pad}    pass"])
        elif kind == "func":
            params = ", ".join(stmt[2])
            out.append(f"{pad}def {stmt[1]}({params}):")
            body = list(stmt[3])
            if stmt[4] is not None:
                body = body + [("return", stmt[4])]
            out.extend(_stmts_py(body, indent + 1) or [f"{pad}    pass"])
        elif kind == "return":
            out.append(f"{pad}return {_expr_py(stmt[1])}")
        elif kind == "assign":
            out.append(f"{pad}{stmt[1]} = {_expr_py(stmt[2])}")
        elif kind == "break":
            out.append(f"{pad}break")
        else:
            raise ValueError(f"未知语句节点：{kind}")
    return out


def to_python(program: Sequence[tuple]) -> str:
    return "\n".join(_stmts_py(program, 0)) + "\n"


def stats(program: Sequence[tuple]) -> Tuple[int, int]:
    """(语句数, 最大嵌套深度)。"""
    n = 0
    depth = 0

    def visit(stmts: Sequence[tuple], d: int) -> None:
        nonlocal n, depth
        for stmt in stmts:
            n += 1
            depth = max(depth, d)
            if stmt[0] in ("if", "for", "while", "func"):
                body = stmt[2] if stmt[0] == "if" else (stmt[3] if stmt[0] != "func" else stmt[3])
                visit(body, d + 1)
                if stmt[0] == "if":
                    visit(stmt[3], d + 1)

    visit(program, 0)
    return n, depth
