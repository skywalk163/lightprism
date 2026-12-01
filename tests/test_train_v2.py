"""T-0577 数据引擎单测：合成 / 指纹 / 去重 / 隔离 / 验收。

原则：默认不依赖本机 light 仓（CI 上未必有）；只有 ``LIGHT_ROOT`` 存在时才真跑
一条端到端验证，其余全部走纯 Python 逻辑，保证 pytest 又快又能跑。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "src" / "lightprism" / "data"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from synth.check import format_report, validate  # noqa: E402
from synth.emit import to_light, to_python  # noqa: E402
from synth.generate import CATEGORIES, sample_program  # noqa: E402
from synth.manifest import cap_families, dedupe, eval_overlap, five_grams  # noqa: E402
from synth.model import canonical_hash, skeleton  # noqa: E402

LIGHT_ROOT = Path(os.environ.get("LIGHT_ROOT") or r"G:\dswork\duan-light-merge\light-merge")
HAS_LIGHT = (LIGHT_ROOT / "cli" / "light.py").is_file()


# ---- 1. 合成器 -----------------------------------------------------------
def test_sampler_is_deterministic_and_covers_categories():
    for category in CATEGORIES:
        a = sample_program(4242, category, size=24)
        b = sample_program(4242, category, size=24)
        assert to_light(a) == to_light(b), "同 seed 必须产同一程序"
    assert len(CATEGORIES) == 7 and "通用程序" in CATEGORIES


def test_programs_only_reference_defined_variables():
    """生成的程序不能引用没定义的名字——否则「现跑」全变 NameError。"""
    for category in CATEGORIES:
        for seed in range(6):
            program = sample_program(seed * 131 + 7, category, size=30)
            defined = set()
            for stmt in program:
                if stmt[0] == "let":
                    defined.add(stmt[1])
                elif stmt[0] == "for":
                    defined.add(stmt[1])
            used = {node[1] for node in _walk(program) if node[0] == "var"}
            # 段落内的形参/局部变量只在该函数体内可见，单独放行
            allowed = defined | {"项", "甲", "乙", "临时"}
            assert used <= allowed, f"{category} 引用了未定义变量：{used - allowed}"


def _walk(node):
    if isinstance(node, tuple) and node and isinstance(node[0], str):
        yield node
        for part in node[1:]:
            yield from _walk(part)
    elif isinstance(node, (list, tuple)):
        for part in node:
            yield from _walk(part)


def test_light_and_python_emit_same_print_count():
    program = sample_program(11, "循环迭代", size=20)
    light, python = to_light(program), to_python(program)
    assert light.count("打印 ") == python.count("print(") > 0
    assert "当 " in light and "while " in python


# ---- 2. 指纹与去重 -------------------------------------------------------
def test_skeleton_ignores_literals_but_not_structure():
    left = sample_program(5, "数学运算", size=12)
    right = tuple(
        ("let", name, ("int", 7)) if stmt[0] == "let" else stmt
        for name, stmt in ((stmt[1], stmt) for stmt in left)
    )
    assert skeleton(left) == skeleton(right), "只换字面量不该换骨架"
    other = sample_program(5, "函数封装", size=12)
    assert skeleton(left) != skeleton(other)


def test_canonical_hash_ignores_trailing_spaces_and_blank_lines():
    assert canonical_hash("设 甲 为 1  \n\n打印 甲") == canonical_hash("设 甲 为 1\n打印 甲")
    assert canonical_hash("设 甲 为 1") != canonical_hash("设 甲 为 2")


def test_dedupe_and_family_cap():
    rows = [{"code": "设 甲 为 1", "family": "f1"},
            {"code": "设 甲 为 1  ", "family": "f1"},
            {"code": "设 乙 为 2", "family": "f1"},
            {"code": "设 丙 为 3", "family": "f2"}]
    kept, dropped = dedupe(rows)
    assert dropped == 1 and len(kept) == 3
    capped, dropped_family = cap_families(kept, 0.5)
    assert dropped_family == 1 and sum(1 for r in capped if r["family"] == "f1") == 1


# ---- 3. 评测隔离 ---------------------------------------------------------
def test_eval_overlap_flags_copied_prompt_and_keeps_clean():
    prompt = "文件列表 = [\"delta.txt\", \"alpha.txt\"]，按字典序从小到大排序"
    dirty = {"sample_id": "d", "task": prompt, "code": "打印 1\n"}
    clean = {"sample_id": "c", "task": "打印九九乘法表", "code": "设 甲 为 1\n"}
    kept, hits = eval_overlap([dirty, clean], [prompt])
    assert [h["sample_id"] for h in hits] == ["d"]
    assert [k["sample_id"] for k in kept] == ["c"]
    assert len(five_grams(prompt)) > 10


# ---- 4. 验收 -------------------------------------------------------------
def _write_dataset(tmp: Path, samples, manifest):
    tmp.mkdir(parents=True, exist_ok=True)
    with (tmp / "samples.jsonl").open("w", encoding="utf-8") as fh:
        for row in samples:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _row(i: int, category: str, source: str = "syntax_synth"):
    return {"sample_id": f"s{i}", "source": source, "category": category,
            "family": f"f{i % 7}", "task": "打印 1", "code": f"打印 {i}\n",
            "expected_stdout": str(i), "chars": 1000, "skeleton": f"sk{i}",
            "evidence": {"ok": True, "rc": 0}}


def test_validate_reports_every_red_line(tmp_path: Path):
    samples = [_row(i, CATEGORIES[i % 7]) for i in range(70)]
    manifest = {"verify": {"pass_rate": 0.9, "passes": 9, "attempts": 10},
                "eval_isolation": {"hit_rate": 0.0},
                "counts": {"dedup_dropped": 0, "family_dropped": 0, "max_family_share": 0.1}}
    _write_dataset(tmp_path, samples, manifest)
    result = validate(tmp_path)
    names = [c["name"] for c in result["checks"]]
    assert "总 token（字符口径）" in names and "checker 通过率" in names
    assert "AST 骨架种类" in names and "类别份额（六类+通用）" in names
    # 70k 字符 / 70 个骨架必然不达标：验收要如实报红
    assert result["problems"]
    assert result["total"] == 70_000


def test_validate_rejects_missing_files(tmp_path: Path):
    with pytest.raises(SystemExit):
        validate(tmp_path)


def test_report_contains_required_sections(tmp_path: Path):
    samples = [_row(i, CATEGORIES[i % 7]) for i in range(70)]
    manifest = {"verify": {"pass_rate": 0.9, "passes": 9, "attempts": 10},
                "eval_isolation": {"hit_rate": 0.0}, "counts": {}}
    _write_dataset(tmp_path, samples, manifest)
    text = format_report(validate(tmp_path), tmp_path)
    for needle in ("验收表", "来源分布", "类别分布", "现跑验证", "去重与隔离", "总 token"):
        assert needle in text


# ---- 5. 端到端（有 light 仓才跑）----------------------------------------
@pytest.mark.skipif(not HAS_LIGHT, reason="本机没有 light 仓，跳过真跑验证")
def test_light_runner_matches_python_stdout():
    from synth.verify import LightRunner, PythonRunner

    program = sample_program(9, "数学运算", size=16)
    light = LightRunner(str(LIGHT_ROOT)).run(to_light(program))
    python = PythonRunner().run(to_python(program))
    assert light["ok"] is True, light.get("error")
    assert light["stdout"] == python["stdout"]
