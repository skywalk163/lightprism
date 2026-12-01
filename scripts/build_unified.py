#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-0576：统一数据目录构建 + 数据形态验收（薄 CLI，逻辑都在 ``train_demo``）。

两个模式：

```
# 1) 构建 v2 数据（PASS 条件化 / 去重复 / 控制 token 归位 / 去污染）
python scripts/build_unified.py --build data/train_v2_hygiene \
    --source data/unified --err-jsonl <真跑取证.jsonl>

# 2) 验收 + 出报告（就是卡面第二条命令）
python scripts/build_unified.py --validate data/train_v2_hygiene \
    --report reports/数据形态_2026-12.md
```

构建期只做「真值搬运」：所有 ``<V:…>`` 都来自 ``light ai check`` 的原始结果、
``json.loads`` 实跑或运行时决策日志；没有证据的样本不产出，也不许兜底成 PASS。

退出码：构建/验收有任一红线不达标 → 1；全绿 → 0。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lightprism.demo.train_demo import (  # noqa: E402
    FAIL_MIN_RATIO,
    MAX_EVAL_OVERLAP,
    MAX_SAMPLE_REPEAT,
    MIN_ERR_SAMPLES,
    MAX_CONTROL_SHARE,
    CONTROL_SHARE_MIN_CHARS,
    EVAL_MIN_PROMPT_CHARS,
    PASS_MAX_RATIO,
    TOKEN_BUDGET,
    DataHygieneError,
    audit_dataset,
    audit_sequences,
    code_bodies,
    code_skeleton,
    skeleton_comparable,
    control_tokens_in_code,
    EvalOverlapIndex,
    five_grams,
    overlap_ratio,
    plan_repeats,
    render_decision_samples,
    render_translation_sequence,
    union_grams,
)
from lightprism.tokens import DIAGNOSTIC_TO_VALIDATION, map_diagnostics  # noqa: E402

#: 单条错误样本的代码长度上限（超长的真实文件不适合当一条训练样本）。
ERR_CODE_MAX_CHARS = 4000
#: 模板化 JSON 样本的「同模板同骨架」上限（T-0576 去重复）。
TEMPLATE_GROUP_CAP = 2
#: 5-gram 覆盖率到多少判「污染」。
OVERLAP_DROP_THRESHOLD = 0.5


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# 错误样本：真跑取证 → err_tasks.jsonl
# --------------------------------------------------------------------------
def build_err_records(
    harvest: Sequence[Mapping[str, Any]],
    existing: Sequence[Mapping[str, Any]] = (),
    generated_at: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """把 88 上真跑出来的诊断记录整理成 err_tasks（每条都带原始报错与证据）。"""
    records: List[Dict[str, Any]] = []
    seen: set = set()
    stats = {"harvest_rows": len(harvest), "kept": 0, "dup": 0, "too_long": 0,
             "no_message": 0, "with_control_token": 0}

    def _add(code_text: str, diag_code: str, message: str, stage: str,
             evidence: str, source: str, mutation: str) -> None:
        code_text = code_text.strip("\n")
        if not code_text.strip() or not diag_code or not message:
            stats["no_message"] += 1
            return
        if len(code_text) > ERR_CODE_MAX_CHARS:
            stats["too_long"] += 1
            return
        token = DIAGNOSTIC_TO_VALIDATION.get(diag_code, "ERR=CHECKER_FAIL")
        if token == "PASS":
            stats["no_message"] += 1  # 失败的样本不可能 PASS
            return
        if control_tokens_in_code(code_text):
            stats["with_control_token"] += 1
            return
        digest = _sha(code_text)
        if digest in seen:
            stats["dup"] += 1
            return
        seen.add(digest)
        records.append({
            "task": f"修复光明代码中的错误（{diag_code}）：{message[:60]}",
            "steps": [{
                "decisions": {"EDIT": "FR"},
                "code": code_text,
                "validation": token,
                "validation_detail": message,
            }],
            "meta": {
                "category": "err", "format": "code", "diagnostic_code": diag_code,
                "stage": stage, "message": message, "source": source,
                "mutation": mutation, "evidence": evidence,
                "evidence_sha256": digest,
                "generated_at": generated_at or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "split": "train",
            },
        })
        stats["kept"] += 1

    for row in harvest:
        if row.get("ok") is not False or not row.get("code"):
            continue
        mode = str(row.get("mode") or "syntax")
        evidence = ("light ai check --json --no-corpus" + (" --run" if mode == "run" else "")
                    + " --timeout 30 <tmp.light>")
        _add(str(row.get("code_text") or ""), str(row.get("code") or ""),
             str(row.get("message") or ""), str(row.get("stage") or ""),
             evidence, str(row.get("path") or row.get("source_path") or ""),
             str(row.get("mutation") or "native"))

    for rec in existing:
        steps = rec.get("steps") or [{}]
        step = steps[0] if isinstance(steps, list) and steps else {}
        meta = rec.get("meta") or {}
        _add(str(step.get("code") or ""), str(meta.get("diagnostic_code") or ""),
             str(step.get("validation_detail") or meta.get("message") or ""),
             str(meta.get("stage") or ""),
             str(meta.get("source") or "light_ai_check"),
             str(meta.get("source_path") or meta.get("origin") or "existing:err_tasks"),
             str(meta.get("variant") or "existing"))
    return records, stats


# --------------------------------------------------------------------------
# 构建 v2
# --------------------------------------------------------------------------
def _render_pair(text: str, kind: str, verdict: str, evidence: Mapping[str, Any],
                 sample_id: str) -> Dict[str, Any]:
    return {"sample_id": sample_id, "kind": kind, "verdict": verdict,
            "evidence": dict(evidence), "text": text, "tokens": len(text), "repeat": 1}


def _err_sequence(rec: Mapping[str, Any]) -> str:
    """单条 err 记录 → 训练序列（与 ``train_demo.render_err_sequences`` 同格式）。"""
    step = (rec.get("steps") or [{}])[0]
    decisions = step.get("decisions") or {}
    tokens = [f"<D:{k}={v}>" for k, v in sorted(decisions.items())]
    return (
        "<FORMAT>err</FORMAT>\n"
        f"<TASK>{str(rec.get('task') or '').strip()}</TASK>\n"
        f"{chr(10).join(tokens)}\n"
        f"<CODE>\n{str(step.get('code') or '').strip()}\n</CODE>\n"
        f"<V:{str(step.get('validation') or '').strip()}>\n"
    )


def _verdict_of_sequence(text: str) -> str:
    match = re.search(r"<V:([A-Z]+(?:=[A-Z_]+)?)>", text)
    return match.group(1) if match else ""


def build_dataset(
    dataset_dir: Path,
    source: Path,
    harvest_paths: Sequence[Path],
    eval_path: Path,
) -> Dict[str, Any]:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    generated_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    # 1) 错误样本（真跑取证 + 既有 25 条）
    harvest: List[Dict[str, Any]] = []
    for p in harvest_paths:
        harvest.extend(_read_jsonl(p))
    existing_err = _read_jsonl(source / "err_tasks.jsonl")
    err_records, err_stats = build_err_records(harvest, existing_err, generated_at)

    # 2) 各类样本 → 渲染
    from lightprism.data import Sample  # noqa: E402
    from lightprism.demo.sft_build import render_training_sequence  # noqa: E402
    from lightprism.demo.train_demo import _apply_trailing_verdict  # noqa: E402

    rows: List[Dict[str, Any]] = []
    stats = {"control_in_code": 0, "dup_text": 0, "no_evidence": 0,
             "template_dropped": 0}

    def _add(kind: str, text: str, verdict: str, evidence: Mapping[str, Any]) -> None:
        if control_tokens_in_code(text):
            stats["control_in_code"] += 1
            return
        rows.append(_render_pair(text, kind, verdict, evidence, f"{kind}-{len(rows):05d}"))

    template_groups: Dict[str, int] = {}
    for name, fmt in (("json_tasks.jsonl", "json"), ("code_tasks.jsonl", "code")):
        path = source / name
        if not path.is_file():
            continue
        for rec in _read_jsonl(path):
            meta = rec.get("meta") or {}
            step = (rec.get("steps") or [{}])[0]
            code = str(step.get("code") or "")
            if fmt == "json":
                try:
                    json.loads(code)
                except (json.JSONDecodeError, TypeError):
                    stats["no_evidence"] += 1
                    continue
                verdict = "PASS"
                evidence: Dict[str, Any] = {"source": "json.loads", "ok": True,
                                            "mode": "json.loads"}
            else:
                check = meta.get("light_ai_check") or {}
                if "ok" not in check:
                    stats["no_evidence"] += 1
                    continue
                evidence = {"source": "light_ai_check", "ok": bool(check.get("ok")),
                            "diagnostics": check.get("diagnostics") or []}
                verdict = ("PASS" if evidence["ok"]
                           else map_diagnostics(evidence["diagnostics"]).code)
            # 模板去重：同模板 + 同骨架最多留 2 条（json_tasks 是同一套模板换参数）
            group = f"{meta.get('template') or meta.get('category') or ''}|{code_skeleton(code)[:160]}"
            if template_groups.get(group, 0) >= TEMPLATE_GROUP_CAP:
                stats["template_dropped"] += 1
                continue
            template_groups[group] = template_groups.get(group, 0) + 1
            evidence["group"] = group
            try:
                sample = Sample.from_dict(rec)
                text = _apply_trailing_verdict(render_training_sequence(sample, fmt), verdict)
            except (KeyError, TypeError):
                stats["no_evidence"] += 1
                continue
            _add("sft", text, verdict, evidence)

    # 翻译对照（light_check 真值；只有通过检查的 1394 条有代码可复原）
    for rec in _read_jsonl(source / "translation_tasks.jsonl"):
        check = rec.get("light_check") or {}
        if "ok" not in check:
            stats["no_evidence"] += 1
            continue
        verdict = ("PASS" if check.get("ok")
                   else map_diagnostics(check.get("diagnostics") or []).code)
        rec = dict(rec)
        rec["verdict"] = verdict
        try:
            seq = render_translation_sequence(rec)
        except DataHygieneError:
            stats["no_evidence"] += 1
            continue
        _add(str(rec.get("kind") or "pair"), seq, verdict,
             {"source": "light_check", "ok": bool(check.get("ok")),
              "mode": check.get("mode"), "sha256": rec.get("sha256")})

    # 决策日志（运行时真值）
    for kind, seq in render_decision_samples(source):
        _add(kind, seq, _verdict_of_sequence(seq), {"source": "runtime_decisions"})

    # 错误样本
    for rec in err_records:
        seq = _err_sequence(rec)
        _add("err", seq, str(rec["steps"][0].get("validation") or ""),
             {"source": "light_ai_check", "diagnostic_code": rec["meta"]["diagnostic_code"],
              "stage": rec["meta"]["stage"], "mutation": rec["meta"]["mutation"],
              "sha256": rec["meta"]["evidence_sha256"]})

    # 3) 去污染 + 精确去重
    eval_doc = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.is_file() else {}
    eval_texts: List[str] = []
    for item in eval_doc.get("prompts") or []:
        eval_texts.append(str(item.get("prompt") or ""))
        eval_texts.append(str(item.get("expect") or ""))
    eval_index = EvalOverlapIndex(eval_texts)
    eval_skeletons = {code_skeleton(t) for t in eval_texts
                      if len(str(t or "")) >= EVAL_MIN_PROMPT_CHARS}
    eval_skeletons = {s for s in eval_skeletons if skeleton_comparable(s)}

    kept: List[Dict[str, Any]] = []
    dropped_overlap: List[Dict[str, Any]] = []
    seen_text: set = set()
    for row in rows:
        ratio, eval_item = eval_index.best(row["text"])
        bodies = code_bodies(row["text"])
        skeleton = code_skeleton(bodies[0]) if bodies else ""
        if ratio >= OVERLAP_DROP_THRESHOLD or (skeleton_comparable(skeleton)
                                              and skeleton in eval_skeletons):
            dropped_overlap.append({
                "sample_id": row["sample_id"], "kind": row["kind"],
                "ratio": round(ratio, 3), "eval_item": eval_item,
                "reason": "5gram" if ratio >= OVERLAP_DROP_THRESHOLD else "skeleton",
                "preview": row["text"][:80]})
            continue
        digest = _sha(re.sub(r"\s+", "", row["text"]))
        if digest in seen_text:
            stats["dup_text"] += 1
            continue
        seen_text.add(digest)
        kept.append(row)

    # 4) token 预算 → 重复次数（≤2）
    kind_tokens: Dict[str, int] = {}
    for row in kept:
        kind_tokens[row["kind"]] = kind_tokens.get(row["kind"], 0) + int(row["tokens"])
    corpus_chars = sum(len(str(r.get("text") or ""))
                       for r in _read_jsonl(source / "corpus.jsonl"))
    kind_tokens["corpus"] = corpus_chars
    repeats = plan_repeats(kind_tokens)
    for row in kept:
        row["repeat"] = int(repeats.get(row["kind"], 1))

    # 5) 落盘（err_tasks 只保留进了 sequences 的那些，两边条数必须对得上）
    kept_err_shas = {str(r["evidence"].get("sha256")) for r in kept if r["kind"] == "err"}
    err_records = [r for r in err_records
                   if r["meta"].get("evidence_sha256") in kept_err_shas]
    err_stats["kept_in_sequences"] = len(err_records)
    seq_path = dataset_dir / "sequences.jsonl"
    n_seq = _write_jsonl(seq_path, kept)
    n_err = _write_jsonl(dataset_dir / "err_tasks.jsonl", err_records)
    audit = audit_sequences(kept, eval_texts)
    audit.pop("problems", None)
    total_tokens = sum(int(r["tokens"]) * int(r["repeat"]) for r in kept)

    manifest = {
        "schema_version": 2,
        "task": "T-0576",
        "generated_at": generated_at,
        "build": {
            "source": str(source),
            "dataset": str(dataset_dir),
            "harvest_files": [str(p) for p in harvest_paths],
            "eval_set": str(eval_path),
            "generator": "scripts/build_unified.py",
        },
        "rules": {
            "pass_max_ratio": PASS_MAX_RATIO,
            "fail_min_ratio": FAIL_MIN_RATIO,
            "max_sample_repeat": MAX_SAMPLE_REPEAT,
            "min_err_samples": MIN_ERR_SAMPLES,
            "max_eval_overlap": MAX_EVAL_OVERLAP,
            "max_control_share": MAX_CONTROL_SHARE,
            "token_budget": TOKEN_BUDGET,
        },
        "counts": {
            "sequences": n_seq,
            "err_tasks": n_err,
            "pass": audit["pass"],
            "fail": audit["fail"],
            "by_kind": {k: v["total"] for k, v in audit["by_kind"].items()},
            "dropped_by_template": stats["template_dropped"],
            "dropped_by_control_token": stats["control_in_code"],
            "dropped_by_eval_overlap": len(dropped_overlap),
            "dropped_by_dup_text": stats["dup_text"],
            "no_evidence": stats["no_evidence"],
        },
        "ratios": {"pass": audit["pass_ratio"], "fail": audit["fail_ratio"]},
        "max_sample_repeat": max((int(r["repeat"]) for r in kept), default=1),
        "planned_repeats": repeats,
        "tokens": {"sequences": total_tokens, "corpus_chars": corpus_chars,
                   "by_kind": kind_tokens},
        "control_in_code": audit["control_in_code"],
        "max_control_share": audit.get("max_control_share", 0.0),
        "max_control_share_all": audit.get("max_control_share_all", 0.0),
        "control_density": audit.get("control_density", 0.0),
        "eval_overlap": audit["overlap"],
        "err_build": err_stats,
        "files": {
            "sequences.jsonl": _sha(seq_path.read_text(encoding="utf-8")),
            "err_tasks.jsonl": _sha((dataset_dir / "err_tasks.jsonl").read_text(encoding="utf-8")),
        },
    }
    (dataset_dir / "eval_overlap.json").write_text(
        json.dumps({"dropped": dropped_overlap,
                    "eval_items": len(eval_doc.get("prompts") or []),
                    "hit_ratio": audit["overlap"]["hit_ratio"],
                    "threshold": OVERLAP_DROP_THRESHOLD},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (dataset_dir / ".gitignore").write_text(
        "# T-0576：大数据本体不入库；manifest / 重合清单 / 报告随仓可审计\n"
        "sequences.jsonl\nerr_tasks.jsonl\n", encoding="utf-8", newline="\n")

    return {"manifest": manifest, "err_stats": err_stats,
            "problems": audit.get("problems") or []}


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------
def write_report(path: Path, audit: Dict[str, Any], manifest: Dict[str, Any],
                 dataset_dir: Path) -> None:
    m = audit.get("metrics") or {}
    err = audit.get("err") or {}
    lines: List[str] = []
    add = lines.append
    add("# 数据形态报告（2026-12，T-0576）\n")
    add(f"> 数据集：`{dataset_dir}`　生成时间：{manifest.get('generated_at', '-')}\n")
    add("## 一眼结论\n")
    add("| 项 | 值 | 红线 | 结论 |")
    add("|---|---|---|---|")
    add(f"| PASS 占比 | {m.get('pass_ratio', 0):.1%}（{m.get('pass', 0)}/{m.get('total', 0)}）"
        f" | ≤{PASS_MAX_RATIO:.0%} | "
        f"{'✅' if m.get('pass_ratio', 1) <= PASS_MAX_RATIO else '❌'} |")
    add(f"| FAIL 占比 | {m.get('fail_ratio', 0):.1%}（{m.get('fail', 0)}/{m.get('total', 0)}）"
        f" | ≥{FAIL_MIN_RATIO:.0%} | "
        f"{'✅' if m.get('fail_ratio', 0) >= FAIL_MIN_RATIO else '❌'} |")
    add(f"| 单样本最大重复 | {m.get('max_repeat', 0)} 次 | ≤{MAX_SAMPLE_REPEAT} | "
        f"{'✅' if m.get('max_repeat', 99) <= MAX_SAMPLE_REPEAT else '❌'} |")
    add(f"| 代码体内控制 token | {m.get('control_in_code', 0)} 条 | =0 | "
        f"{'✅' if m.get('control_in_code', 1) == 0 else '❌'} |")
    add(f"| 控制 token 密度（全量） | {m.get('control_density', 0):.1%} | 参考 | — |")
    add(f"| 长样本单条控制占比最高（≥{CONTROL_SHARE_MIN_CHARS} 字） "
        f"| {m.get('max_control_share', 0):.1%} | ≤{MAX_CONTROL_SHARE:.0%} | "
        f"{'✅' if m.get('max_control_share', 1) <= MAX_CONTROL_SHARE else '❌'} |")
    add(f"| 与 36 条评测集重合率 | {m.get('overlap', {}).get('hit_ratio', 0):.1%}"
        f"（5-gram {m.get('overlap', {}).get('five_gram_hits', 0)} / "
        f"骨架 {m.get('overlap', {}).get('skeleton_hits', 0)}） | <{MAX_EVAL_OVERLAP:.0%} | "
        f"{'✅' if m.get('overlap', {}).get('hit_ratio', 1) < MAX_EVAL_OVERLAP else '❌'} |")
    add(f"| 错误样本 | {err.get('err_samples', 0)} 条 | ≥{MIN_ERR_SAMPLES} | "
        f"{'✅' if err.get('err_samples', 0) >= MIN_ERR_SAMPLES else '❌'} |")
    add("")
    add("## 分类型构成\n")
    add("| kind | 条数 | PASS | FAIL | tokens | 计划重复 |")
    add("|---|---|---|---|---|---|")
    for kind, b in sorted((m.get("by_kind") or {}).items(), key=lambda kv: -kv[1]["total"]):
        add(f"| {kind} | {b['total']} | {b['pass']} | {b['fail']} | {b['tokens']} | "
            f"{manifest.get('planned_repeats', {}).get(kind, 1)} |")
    add("")
    add("## 错误样本（真跑取证）\n")
    eb = manifest.get("err_build", {})
    add("- 取证命令：`light ai check --json --no-corpus [--run] --timeout 30 <tmp.light>`"
        "（192.168.0.88 / FreeBSD 15.1，light 仓 `/home/skywalk/dswork/light`）")
    add(f"- 采集：harvest {eb.get('harvest_rows', 0)} 条 → 去重 {eb.get('dup', 0)}、"
        f"过长 {eb.get('too_long', 0)}、无报错 {eb.get('no_message', 0)}、"
        f"代码体含控制 token {eb.get('with_control_token', 0)} → 收录 {eb.get('kept', 0)} 条")
    add("- 每条保存 `diagnostic_code` / `stage` / 原始 `message` / `evidence`；验证码由 "
        "`DIAGNOSTIC_TO_VALIDATION` 映射，**没有任何手写错误文本**")
    add("")
    add("| 诊断码 | 条数 | 映射验证码 |")
    add("|---|---|---|")
    for code, n in sorted((err.get("err_codes") or {}).items(), key=lambda kv: -kv[1]):
        add(f"| `{code}` | {n} | `{DIAGNOSTIC_TO_VALIDATION.get(code, 'ERR=CHECKER_FAIL')}` |")
    add("")
    add("说明：`L0000` 是 light 的兜底码（诊断码表 pattern 覆盖不到时统一回落）。"
        "本轮多数语法类缺陷落在它上面；`D101/D114/D115/D118` 等具体码只在"
        "「把 def 当关键字 / 遍历介词混用 / 单引号字符串 / 英文模块名」这些族上可达。"
        "数据集如实保留分布，没有拿 `L0000` 冒充具体错误类型。")
    add("")
    add("## 与 36 条旧评测集的重合检查\n")
    add("- 口径：字符 5-gram（去空白）覆盖率 ≥50% 判污染；骨架 = 关键字 + 标点 + 缩进归一"
        "（仓库暂无光明 AST 解析器，`train_demo.code_skeleton` 里写明这是近似骨架）")
    add("- 评测集只有 `prompt` / `expect` 文本、没有参考代码，骨架参照物按 prompt 文本计算")
    add(f"- 命中并剔除：{manifest.get('counts', {}).get('dropped_by_eval_overlap', 0)} 条；"
        f"剩余重合率 {m.get('overlap', {}).get('hit_ratio', 0):.1%}")
    overlap_doc: Dict[str, Any] = {}
    p = dataset_dir / "eval_overlap.json"
    if p.is_file():
        overlap_doc = json.loads(p.read_text(encoding="utf-8"))
    dropped = overlap_doc.get("dropped") or []
    add("")
    if dropped:
        add("| sample_id | kind | 覆盖率 | 预览 |")
        add("|---|---|---|---|")
        for item in dropped[:30]:
            add(f"| {item['sample_id']} | {item['kind']} | {item['ratio']:.2f} | "
                f"`{item['preview'][:40]}` |")
    else:
        add("- 本轮没有样本命中污染判据（剔除清单为空）")
    add("")
    add("## 去重复\n")
    add(f"- 模板化 JSON 样本按「同模板 + 同骨架」最多留 {TEMPLATE_GROUP_CAP} 条，剔除 "
        f"{manifest.get('counts', {}).get('dropped_by_template', 0)} 条")
    add(f"- 完全相同的序列文本只留 1 条，剔除 "
        f"{manifest.get('counts', {}).get('dropped_by_dup_text', 0)} 条")
    add(f"- 单 epoch 重复次数按 token 预算 `{TOKEN_BUDGET}` 计算："
        f"`{manifest.get('planned_repeats')}`；最大 {m.get('max_repeat', 0)} 次")
    add("")
    add("## 未纳入的数据与原因\n")
    add(f"- 没有真实判决证据的样本：{manifest.get('counts', {}).get('no_evidence', 0)} 条，"
        "按「不猜 PASS」原则不产出")
    add("- `data/unified/translation_tasks.jsonl` 只留了通过检查的 1394 条；构建期被 "
        "`light ai check` 淘汰的 236 条没有留存代码文本，无法复原成负样本，"
        "所以本轮 FAIL 侧由错误样本承担")
    add("- v1（`data/unified/`、`data/eval/`）原地保留，未改动、未删除")
    add("")
    add("## 复现\n")
    add("```")
    add("python -m pytest -q tests/test_data_hygiene.py")
    add("python scripts/build_unified.py --validate data/train_v2_hygiene "
        "--report reports/数据形态_2026-12.md")
    add("python scripts/verify_ab_outputs.py")
    add("```")
    add("")
    problems = audit.get("problems") or []
    if problems:
        add("## 未通过项\n")
        for item in problems:
            add(f"- {item}")
        add("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-0576 数据形态构建 / 验收")
    ap.add_argument("--build", metavar="DIR", help="构建目标目录（如 data/train_v2_hygiene）")
    ap.add_argument("--source", default=str(ROOT / "data" / "unified"))
    ap.add_argument("--err-jsonl", action="append", default=[],
                    help="真跑取证的 jsonl（可多次传入）")
    ap.add_argument("--eval", default=str(ROOT / "data" / "eval" / "unconstrained_tasks.json"))
    ap.add_argument("--validate", metavar="DIR", help="验收数据集目录")
    ap.add_argument("--report", default=str(ROOT / "reports" / "数据形态_2026-12.md"))
    args = ap.parse_args(argv)

    if args.build:
        dataset_dir = Path(args.build)
        if not dataset_dir.is_absolute():
            dataset_dir = ROOT / dataset_dir
        harvest = [Path(p) if Path(p).is_absolute() else ROOT / p for p in args.err_jsonl]
        result = build_dataset(dataset_dir, Path(args.source), harvest, Path(args.eval))
        man = result["manifest"]
        print(f"[build] sequences={man['counts']['sequences']} err={man['counts']['err_tasks']} "
              f"pass={man['ratios']['pass']:.1%} fail={man['ratios']['fail']:.1%} "
              f"max_repeat={man['max_sample_repeat']}")
        if result["problems"]:
            print("[build] 未通过：")
            for item in result["problems"]:
                print("  -", item)
            return 1
        return 0

    if args.validate:
        dataset_dir = Path(args.validate)
        if not dataset_dir.is_absolute():
            dataset_dir = ROOT / dataset_dir
        audit = audit_dataset(dataset_dir, args.eval)
        report = Path(args.report)
        if not report.is_absolute():
            report = ROOT / report
        manifest = audit.get("manifest") or {}
        m = audit.get("metrics") or {}
        print(f"[validate] {dataset_dir}")
        if m:
            print(f"  序列 {m['total']} 条：PASS {m['pass']}（{m['pass_ratio']:.1%}）"
                  f" / FAIL {m['fail']}（{m['fail_ratio']:.1%}）")
            print(f"  单样本最大重复 {m['max_repeat']}；代码体内控制 token {m['control_in_code']}；"
                  f"评测集重合 {m['overlap']['hit_ratio']:.1%}")
        err = audit.get("err") or {}
        if err:
            print(f"  错误样本 {err.get('err_samples', 0)} 条；诊断码 "
                  f"{len(err.get('err_codes', {}))} 种")
        write_report(report, audit, manifest, dataset_dir)
        print(f"  报告：{report}")
        if audit["problems"]:
            print("[validate] 未通过：")
            for item in audit["problems"]:
                print("  -", item)
            return 1
        print("[validate] 全部红线通过")
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
