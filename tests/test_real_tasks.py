# -*- coding: utf-8 -*-
"""T-0560 真实任务-代码对的回归测试。

守四条底线（对应卡片「验收判据」与「红线」）：

1. **schema 与来源口径**：每行都能被 ``lightprism.data`` 读进来并展开成序列；
2. **代码/描述都去重**：code sha256 与任务文本两两不同，且与既有 363 条 SFT 的重复率 ≤10%；
3. **PASS 有证据**：每条都带 ``light ai check --run`` 的现跑记录（命令、ok、rc、源码 sha），
   去掉一条证据 ``--validate`` 必须变红——证据不是装饰；
4. **不动原数据**：原 363 条 SFT 三个文件的 sha256 与 manifest 记录一致。

另外覆盖 ``--classify`` 的判定边界（不能把 Python 体、空壳模块、纯注释当真实程序），
避免以后放宽体检时静默放进垃圾样本。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from lightprism.data import SOURCES, load_jsonl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_real_tasks as B  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "sft" / "real_tasks.jsonl"
MANIFEST = ROOT / "data" / "sft" / "manifest.json"


def _rows(path: Path = REAL) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    assert REAL.is_file(), f"缺少产物 {REAL}"
    return _rows()


@pytest.fixture(scope="module")
def samples(rows):
    good, problems = load_jsonl(REAL)
    assert problems == [], f"load_jsonl 报问题: {problems[:3]}"
    assert len(good) == len(rows)
    return good


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


# ---- 1. schema 与来源 ---------------------------------------------------
def test_count_meets_floor(rows):
    assert len(rows) >= B.MIN_TOTAL, f"只有 {len(rows)} 条，要求 ≥{B.MIN_TOTAL}"


def test_schema_is_loadable(samples):
    for s in samples:
        assert s.task.strip(), "task 为空"
        assert s.source == B.SOURCE and s.source in SOURCES
        assert len(s.steps) == 1, "一条样本只该有一个 task→code 步"
        step = s.steps[0]
        assert step.code.strip()
        assert step.validation == "PASS"


def test_samples_are_consumable_by_sequence_parser(samples):
    """schema 兼容：能走现有 ``Sample.to_sequence()``，不另起一套。"""
    for s in samples:
        seq = s.to_sequence()
        assert seq.task == s.task
        assert seq.validate() == [], f"序列不合法: {s.task[:24]}"


def test_meta_fields_complete(rows):
    for row in rows:
        meta = row.get("meta") or {}
        assert meta.get("source_kind") == B.SOURCE_KIND
        assert meta.get("category") in B.ALL_CATEGORY_IDS, f"未登记类别 {meta.get('category')!r}"
        assert meta.get("origin", "").startswith("light/"), f"来源不是 light 仓: {meta.get('origin')}"
        assert isinstance(meta.get("category_evidence"), list) and meta["category_evidence"]
        assert meta.get("format") == "code"


# ---- 2. 去重 -------------------------------------------------------------
def test_code_sha256_unique(rows):
    shas = [r["meta"]["code_sha256"] for r in rows]
    assert len(shas) == len(set(shas)), "新样本内部有重复代码"
    for row in rows:
        assert row["meta"]["code_sha256"] == B.sha256_text(row["steps"][0]["code"]), \
            "meta.code_sha256 与代码正文不一致"


def test_task_text_unique(rows):
    tasks = [r["task"] for r in rows]
    dup = [t for t, n in Counter(tasks).items() if n > 1]
    assert not dup, f"任务描述重复 {len(dup)} 条: {dup[:2]}"


def test_duplicate_ratio_vs_existing_sft(rows, manifest):
    sft = B.existing_sft_codes()
    assert len(sft) >= 250, f"既有 SFT 代码 sha 只读到 {len(sft)} 条"
    collisions = sum(1 for r in rows if r["meta"]["code_sha256"] in sft)
    ratio = collisions / len(rows)
    assert ratio <= B.MAX_DUP_RATIO, f"与既有 SFT 重复率 {ratio:.2%} 超过 {B.MAX_DUP_RATIO:.0%}"
    assert manifest["real_tasks"]["dedup"]["ratio"] <= B.MAX_DUP_RATIO


# ---- 3. check 证据 ------------------------------------------------------
def test_every_row_has_run_evidence(rows):
    for row in rows:
        chk = row["meta"].get("light_ai_check") or {}
        assert chk.get("ok") is True, f"{row['meta']['origin']} 没有 ok=true 的现跑证据"
        assert "ai check" in chk.get("command", "")
        assert "--run" in chk.get("command", ""), "证据必须来自带 --run 的真跑"
        assert chk.get("mode") == "syntax+run"
        assert chk.get("rc") == 0
        assert chk.get("source_sha256") == row["meta"]["code_sha256"], "证据与代码对不上"


def test_manifest_records_check_stats(manifest):
    rt = manifest["real_tasks"]
    assert rt["check"]["mode"] == "syntax+run"
    assert rt["check"]["checked"] > 0 and rt["check"]["passed"] > 0
    assert 0.0 <= rt["check"]["pass_rate"] <= 1.0
    assert rt["count"] == manifest["counts"]["real_tasks"]


# ---- 4. 类别覆盖 --------------------------------------------------------
def test_all_six_categories_covered(rows, manifest):
    """六类都要有样本；某一类在 light 仓里确实没有能跑通的真实程序时，
    允许为 0，但必须先在 manifest 里声明缺口。"""
    counts = Counter(r["meta"]["category"] for r in rows)
    shortfalls = manifest["real_tasks"].get("shortfalls") or {}
    missing = [cid for cid in B.CATEGORY_IDS if counts.get(cid, 0) == 0]
    undeclared = [cid for cid in missing if cid not in shortfalls]
    assert not undeclared, f"六类里缺 {undeclared}，且没有声明缺口"


def test_category_quota_or_declared_shortfall(rows, manifest):
    """每类 ≥20；不够的必须先在 manifest 里声明缺口与原因（不许悄悄少）。"""
    counts = Counter(r["meta"]["category"] for r in rows)
    shortfalls = manifest["real_tasks"].get("shortfalls") or {}
    for cid in B.CATEGORY_IDS:
        n = counts.get(cid, 0)
        if n < B.MIN_PER_CATEGORY:
            assert cid in shortfalls, f"{cid} 只有 {n} 条，却没在 manifest 里声明缺口"
            assert int(shortfalls[cid]["count"]) == n
            assert shortfalls[cid]["reason"].strip(), "缺口必须写原因"
    assert sum(counts.values()) == len(rows)


def test_categories_only_from_registry(rows):
    for row in rows:
        assert row["meta"]["category"] in B.ALL_CATEGORY_IDS


# ---- 5. 原数据没被动 ------------------------------------------------
def test_original_sft_files_untouched(manifest):
    for name in B.SFT_FILES:
        path = ROOT / "data" / "sft" / name
        assert path.is_file(), f"原 SFT 文件不见了: {name}"
        assert B.file_matches_sha(path, manifest["files"][name]), f"{name} 被改动了"


def test_manifest_marks_this_as_addition(manifest):
    rt = manifest["real_tasks"]
    assert "不替代" in rt["note"]
    assert manifest["counts"]["total"] == manifest["counts"]["json_tasks"] + manifest["counts"]["code_tasks"]
    assert manifest["counts"]["all_total"] == manifest["counts"]["total"] + rt["count"]


# ---- 6. validate CLI（验收命令本体） ----------------------------------
def _run_validate(path: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, "scripts/build_real_tasks.py", "--validate", str(path)],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=120,
    )


def test_validate_cli_passes():
    proc = _run_validate(REAL)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[PASS]" in proc.stdout
    assert "重复率" in proc.stdout


def test_validate_turns_red_when_check_evidence_removed(tmp_path):
    """反跑：去掉一条样本的 check 证据，validate 必须红。"""
    rows = _rows()
    rows[0]["meta"]["light_ai_check"]["ok"] = False
    target = tmp_path / "real_tasks.jsonl"
    target.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    proc = _run_validate(target)
    assert proc.returncode != 0, "去掉证据后 validate 仍通过，说明判据没牙"
    assert "[FAIL]" in proc.stdout


def test_validate_turns_red_on_duplicate_code(tmp_path):
    rows = _rows()
    rows[-1] = json.loads(json.dumps(rows[0], ensure_ascii=False))
    rows[-1]["task"] = rows[0]["task"] + "（重复）"
    target = tmp_path / "real_tasks.jsonl"
    target.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    proc = _run_validate(target)
    assert proc.returncode != 0
    assert "两两不同" in proc.stdout


# ---- 7. 体检与归类的边界 -------------------------------------------------
def _cand(text: str) -> B.Candidate:
    return B.Candidate(root=Path("."), rel="examples/x.light", size=len(text), text=text)


def test_quality_gate_rejects_python_in_light_suffix():
    text = (
        "import os\n"
        "class 模板引擎:\n"
        "    def __init__(self):\n"
        "        self.t = {}\n"
        "    def 渲染(self, s):\n"
        "        return s\n"
    )
    rej = B.quality_gate(_cand(text))
    assert rej is not None and rej.reason in ("python_code", "no_light_statement")


def test_quality_gate_rejects_export_only_module():
    text = "# 标准库模块\n导出 转二进制 转八进制 转十进制 转十六进制。\n导出 二进制转 八进制转。\n"
    rej = B.quality_gate(_cand(text))
    assert rej is not None and rej.reason in ("export_only", "too_short")


def test_quality_gate_rejects_comment_only():
    rej = B.quality_gate(_cand("# 练习 6\n# TODO: 创建列表\n# TODO: 排序\n"))
    assert rej is not None


def test_quality_gate_accepts_real_program():
    text = (
        "# 统计一组分数的平均值\n"
        "设 分数 为 [90, 80, 70]。\n"
        "设 合计 为 0。\n"
        "遍历 分 于 分数：\n"
        "  合计 为 合计 加 分。\n"
        "打印 \"合计：\"。\n"
        "打印 合计 除以 列表长度(分数)。\n"
    )
    assert B.quality_gate(_cand(text)) is None


def test_classify_file_sort_needs_file_ops_and_sort():
    text = (
        "导入 文件系统。\n"
        "设 目录 为 列表文件(\".\")。\n"
        "设 结果 为 排序(目录)。\n"
        "遍历 文件 于 结果：\n"
        "  打印 文件。\n"
    )
    cls = B.classify_source(text)
    assert cls.best == "file_sort"
    assert cls.evidence["file_sort"]


def test_classify_json_field():
    text = (
        "导入 JSON。\n"
        "设 数据 为 JSON.解析(\"{\\\"名称\\\": \\\"光明\\\"}\")。\n"
        "打印 数据[\"名称\"]。\n"
    )
    cls = B.classify_source(text)
    assert cls.best == "json_field"


def test_classify_ignores_plain_hello_world():
    cls = B.classify_source("打印 \"你好，世界\"。\n")
    assert cls.best is None, f"纯输出不该被归类，实际 {cls.scores}"


def test_derive_task_uses_code_facts_only():
    text = (
        "# 计算购物折扣\n"
        "段落 打折(原价, 折扣)：\n"
        "  返回 原价 乘 折扣。\n"
        "打印 \"折扣后：\"。\n"
        "打印 打折(100, 0.8)。\n"
    )
    task = B.derive_task(text, "arithmetic_function", "light/examples/x.light")
    assert "计算购物折扣" in task, "应优先用文件头注释做主题"
    for fabricated in ("文件排序", "JSON", "数据库"):
        assert fabricated not in task, f"描述里出现了代码没有的能力: {fabricated}"
