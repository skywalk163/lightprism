# -*- coding: utf-8 -*-
"""T-0614：Stage B 负例生成器回归（不依赖集群）。

覆盖：
1. 六种故障注入都能确定性地产出不同代码；
2. 只收带真实诊断码的失败，``L0000`` 不算；
3. 去重与单源封顶；
4. 评测 5-gram 污染判据；
5. checker 输出解析（取最后一条 JSON）。
"""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "gen_stageb_negatives.py"


def _load():
    spec = importlib.util.spec_from_file_location("gen_stageb_negatives", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


PROG = "设 甲 为 1\n设 乙 为 2\n打印 甲 加 乙\n"
PROG_BRACKET = "设 甲 为 [1, 2]\n打印(甲[0])\n"
PROG_QUOTE = "设 名 为 '小明'\n打印 名\n"
PROG_COLON = "若 1 大于 0:\n打印 1\n"


def test_mutations_change_code() -> None:
    mod = _load()
    rng = random.Random(1)
    special = {"drop_bracket": PROG_BRACKET, "drop_quote": PROG_QUOTE,
               "drop_colon": PROG_COLON}
    for kind in mod.MUTATIONS:
        code = special.get(kind, PROG)
        out = mod.mutate(code, kind, rng)
        assert out is not None, kind
        assert out != code, kind


def test_delete_line_needs_two_lines() -> None:
    mod = _load()
    assert mod.mutate("打印 1\n", "delete_line", random.Random(1)) is None


def test_generate_dedupes_and_caps() -> None:
    mod = _load()
    sources = [{"instruction": "t", "light": PROG.replace("1", str(i)), "sha256": f"s{i}"}
               for i in range(3)]

    def fake(code: str):
        if "未定义变量甲" in code:
            return {"ok": False, "diagnostics": [{"code": "L2001", "message": "未定义"}]}
        return {"ok": False, "diagnostics": [{"code": "L1001", "message": "语法"}]}

    rows, stats = mod.generate(sources, fake, target=4, jobs=3, max_per_source=2)
    assert len(rows) == 4
    assert len({r["sha256"] for r in rows}) == 4
    per: dict[str, int] = {}
    for r in rows:
        per[r["source_id"]] = per.get(r["source_id"], 0) + 1
    assert all(v <= 2 for v in per.values())
    assert all(r["verdict"] == "FAIL" and r["diagnostic_code"] for r in rows)


def test_l0000_is_not_a_failure() -> None:
    mod = _load()
    sources = [{"instruction": "t", "light": PROG, "sha256": "s"}]
    rows, _ = mod.generate(
        sources, lambda code: {"ok": False, "diagnostics": [{"code": "L0000"}]},
        target=1, jobs=1)
    assert rows == []


def test_eval_contamination_rejected() -> None:
    mod = _load()
    src = "把两个数 21 和 34 相加并输出结果"
    grams = mod.load_eval_grams  # 仅确认函数存在
    assert grams is not None
    # 直接构造 5-gram 集，代码整段来自评测参考解时命中率 100%
    code = "设 甲 为 21\n设 乙 为 34\n设 果 为 甲 加 乙\n打印 果"
    gram_set = {code[i:i + 5] for i in range(len(code) - 4)}
    assert mod.contaminated(code, gram_set)
    assert not mod.contaminated("设 甲 为 1\n打印 甲", gram_set)


def test_parse_checker_output_takes_last_json() -> None:
    mod = _load()
    out = '[1/2] 语法检查\n{"ok": true, "diagnostics": []}\n noise \n{"ok": false, "diagnostics": [{"code": "L3001"}]}\n'
    payload = mod.parse_checker_output(out)
    assert payload is not None
    assert payload["ok"] is False
    assert payload["diagnostics"][0]["code"] == "L3001"


def test_sources_dedupe_by_code() -> None:
    mod = _load()
    rows = [{"instruction": "a", "light": PROG}, {"instruction": "b", "light": PROG}]
    assert len(mod.sources_from_rows(rows)) == 1


def test_selftest_entrypoint() -> None:
    mod = _load()
    assert mod._selftest() == 0