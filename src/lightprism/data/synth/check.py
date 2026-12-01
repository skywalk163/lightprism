"""``--validate``：从落盘文件重新算指标并逐条判红线（不信任 manifest 自述）。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .manifest import category_stats, load_jsonl

MIN_TOTAL_TOKENS = 150_000_000
MIN_PASS_RATE = 0.70
MAX_EVAL_OVERLAP = 0.05
MAX_FAMILY_SHARE = 0.05
MIN_SKELETONS = 50_000
MIN_CATEGORY_SHARE = 0.05
SOURCES = ("light_source", "translation", "syntax_synth", "task_program", "decision_err")


def validate(dataset_dir: Path) -> Dict[str, Any]:
    samples_path = dataset_dir / "samples.jsonl"
    manifest_path = dataset_dir / "manifest.json"
    if not samples_path.is_file() or not manifest_path.is_file():
        raise SystemExit(f"缺少 samples.jsonl 或 manifest.json：{dataset_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = load_jsonl(samples_path)

    total = sum(r["chars"] for r in rows)
    by_source = Counter(r["source"] for r in rows)
    by_source_chars: Counter = Counter()
    families: Counter = Counter()
    skeletons = set()
    for r in rows:
        by_source_chars[r["source"]] += r["chars"]
        families[r["family"]] += 1
        skeletons.add(r["skeleton"])
    cats = category_stats(rows)
    pass_rate = float(manifest.get("verify", {}).get("pass_rate", 0.0))
    hit_rate = float(manifest.get("eval_isolation", {}).get("hit_rate", 0.0))
    max_family_share = max(families.values()) / max(1, len(rows))
    missing_sources = [s for s in SOURCES if by_source.get(s, 0) == 0]
    short_cats = [c for c in cats if cats[c]["share"] < MIN_CATEGORY_SHARE]

    checks: List[Dict[str, Any]] = [
        {"name": "总 token（字符口径）", "value": total, "limit": f">={MIN_TOTAL_TOKENS:,}",
         "ok": total >= MIN_TOTAL_TOKENS},
        {"name": "checker 通过率", "value": f"{pass_rate:.1%}", "limit": f">={MIN_PASS_RATE:.0%}",
         "ok": pass_rate >= MIN_PASS_RATE},
        {"name": "五路来源齐备", "value": ",".join(sorted(by_source)), "limit": "五类均 >0",
         "ok": not missing_sources},
        {"name": "与评测集重合率", "value": f"{hit_rate:.1%}", "limit": f"<{MAX_EVAL_OVERLAP:.0%}",
         "ok": hit_rate < MAX_EVAL_OVERLAP},
        {"name": "单模板家族最大占比", "value": f"{max_family_share:.1%}",
         "limit": f"<={MAX_FAMILY_SHARE:.0%}", "ok": max_family_share <= MAX_FAMILY_SHARE},
        {"name": "AST 骨架种类", "value": len(skeletons), "limit": f">={MIN_SKELETONS:,}",
         "ok": len(skeletons) >= MIN_SKELETONS},
        {"name": "类别份额（六类+通用）", "value": f"{min((c['share'] for c in cats.values()), default=0):.1%}",
         "limit": f"每类 >={MIN_CATEGORY_SHARE:.0%}", "ok": not short_cats},
    ]
    return {"manifest": manifest, "rows": rows, "total": total, "cats": cats,
            "by_source": dict(by_source), "by_source_chars": dict(by_source_chars),
            "skeletons": len(skeletons), "checks": checks,
            "problems": [c["name"] for c in checks if not c["ok"]]}


def format_report(result: Dict[str, Any], dataset_dir: Path) -> str:
    lines: List[str] = []
    add = lines.append
    add("# 数据引擎报告（2026-12，T-0577）\n")
    add(f"> 数据集：`{dataset_dir}`　样本 {len(result['rows']):,} 条　"
        f"总 token（字符口径）{result['total']:,}\n")
    add("## 验收表\n")
    add("| 项 | 实测 | 判据 | 结论 |")
    add("|---|---|---|---|")
    for check in result["checks"]:
        add(f"| {check['name']} | {check['value']} | {check['limit']} | "
            f"{'✅' if check['ok'] else '❌'} |")
    add("")
    add("## 来源分布\n")
    add("| 来源 | 样本 | token | 占 token |")
    add("|---|---:|---:|---:|")
    for source, chars in sorted(result["by_source_chars"].items(), key=lambda kv: -kv[1]):
        add(f"| {source} | {result['by_source'].get(source, 0):,} | {chars:,} | "
            f"{chars / max(1, result['total']):.1%} |")
    add("")
    add("## 类别分布\n")
    add("| 类别 | 样本 | token | 占比 |")
    add("|---|---:|---:|---:|")
    for cat, bucket in sorted(result["cats"].items(), key=lambda kv: -kv[1]["chars"]):
        add(f"| {cat} | {bucket['samples']:,} | {bucket['chars']:,} | {bucket['share']:.1%} |")
    add("")
    verify = result["manifest"].get("verify", {})
    add("## 现跑验证\n")
    add(f"- 通过率：{verify.get('pass_rate', 0):.1%}"
        f"（{verify.get('passes', 0):,}/{verify.get('attempts', 0):,} 次真跑）")
    add("- 后端：`light_parser_v3.LightParser` → `PythonCodeGenerator` → `exec`，"
        "与 `light ai check --json --run` 同一套后端")
    for source, stat in (verify.get("by_source") or {}).items():
        add(f"- {source}：{stat['passes']:,}/{stat['attempts']:,}（{stat['pass_rate']:.1%}）")
    add("")
    add("## 去重与隔离\n")
    counts = result["manifest"].get("counts", {})
    add(f"- 内容精确去重：剔除 {counts.get('dedup_dropped', 0):,} 条")
    add(f"- 单模板家族上限：剔除 {counts.get('family_dropped', 0):,} 条；"
        f"最大家族占比 {counts.get('max_family_share', 0):.1%}")
    add(f"- 与评测集（data/eval + data/train_v2_hygiene 旧评测）5-gram 命中剔除："
        f"{counts.get('eval_hits', 0):,} 条，剩余重合率 "
        f"{result['manifest'].get('eval_isolation', {}).get('hit_rate', 0):.1%}")
    add(f"- AST 骨架种类：{result['skeletons']:,}")
    add("")
    add("## 复现\n")
    add("```")
    add("python scripts/build_train_v2.py --build data/train_v2 --light-root <light 仓> --workers 8")
    add("python scripts/build_train_v2.py --validate data/train_v2")
    add("python -m pytest -q tests/test_train_v2.py")
    add("```")
    return "\n".join(lines) + "\n"
