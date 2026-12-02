# -*- coding: utf-8 -*-
"""T-0579：把 T-0577 的 v2 训练池（data/train_v2/samples.jsonl）转成训练器可读的数据目录。

训练器（``lightprism.demo.train_demo``）只认 unified 口径：

* ``corpus.jsonl``            —— ``{"src_path", "text"}``，纯文本按 token 流打包（Stage A 预训练）
* ``translation_tasks.jsonl`` —— ``{"kind","instruction","light","verdict"}``，
  渲染成 ``<FORMAT>light</FORMAT><TASK>…</TASK><CODE>…</CODE><V:PASS>`` 且提示段掩码（Stage B）

本脚本只做**格式搬运**，不改内容、不改配比：
* 每条 v2 样本的 ``verdict`` 直接取自构建期真跑的证据（``evidence.ok``），
  证据不通过的样本不写进 Stage B（Stage A 也只收证据通过的）。
* 两臂 token 预算、步数在 ``plan_a1.json`` / ``plan_a0.json`` 里如实记录。

用法：
    python make_v2_train_data.py --samples <data/train_v2/samples.jsonl> --out <run_dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

#: Stage B 收哪些来源：任务/决策/翻译/工程体（真正的「任务形态」），
#: syntax_synth 是语法合成池，留在 Stage A 做预训练。
STAGE_B_SOURCES = ("task_program", "decision_err", "translation", "light_source")


def render_stage_a(row: Dict[str, Any]) -> str:
    """Stage A：完整训练形态的文本流（FORMAT / TASK / CODE / V）。"""
    task = str(row.get("task") or "").strip()
    code = str(row.get("code") or "").strip()
    return (
        "<FORMAT>code</FORMAT>\n"
        f"<TASK>{task}</TASK>\n"
        f"<CODE>\n{code}\n</CODE>\n"
        "<V:PASS>\n"
    )


def iter_rows(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def build(samples: Path, out_dir: Path) -> Dict[str, Any]:
    stage_a = out_dir / "stage_a"
    stage_b = out_dir / "stage_b"
    stage_a.mkdir(parents=True, exist_ok=True)
    stage_b.mkdir(parents=True, exist_ok=True)

    n_a = chars_a = 0
    n_b = chars_b = 0
    skipped_no_evidence = 0
    with (stage_a / "corpus.jsonl").open("w", encoding="utf-8", newline="\n") as fa, \
            (stage_b / "translation_tasks.jsonl").open("w", encoding="utf-8", newline="\n") as fb:
        for row in iter_rows(samples):
            ev = row.get("evidence") or {}
            if not ev.get("ok"):
                skipped_no_evidence += 1
                continue
            text = render_stage_a(row)
            fa.write(json.dumps({"src_path": f"train_v2/{row.get('sample_id') or ''}",
                                 "text": text}, ensure_ascii=False) + "\n")
            n_a += 1
            chars_a += len(text)

            if str(row.get("source")) in STAGE_B_SOURCES:
                rec = {
                    "kind": "light",
                    "instruction": str(row.get("task") or ""),
                    "light": str(row.get("code") or ""),
                    "verdict": "PASS",          # 来自构建期真跑证据，不是自吐
                    "source": str(row.get("source") or ""),
                    "category": str(row.get("category") or ""),
                    "sha256": str(row.get("sample_id") or ""),
                }
                fb.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_b += 1
                chars_b += len(rec["instruction"]) + len(rec["light"])

    plan = {
        "task": "T-0579",
        "stage_a": {"file": "stage_a/corpus.jsonl", "samples": n_a, "chars": chars_a},
        "stage_b": {"file": "stage_b/translation_tasks.jsonl", "samples": n_b, "chars": chars_b,
                    "sources": list(STAGE_B_SOURCES)},
        "skipped_no_evidence": skipped_no_evidence,
        "note": "chars 是字符口径（与 data/train_v2/manifest.json 的 token_unit=char 一致），"
                "训练 token 由训练器分词后如实写进 train_log.json",
    }
    (out_dir / "v2_data_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return plan


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-0579 v2 → 训练器数据目录")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    plan = build(Path(args.samples), Path(args.out))
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
