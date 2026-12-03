# -*- coding: utf-8 -*-
"""T-0612：Stage B 形态消融的数据构建与审计。

三臂（同一 base、同一 token 预算，只改 Stage B 样本形态）：

* ``S0`` —— 现状复现：``<FORMAT>light</FORMAT>`` + ``<TASK>`` + ``<CODE>``，判决原样。
* ``S1`` —— 提示同构：去掉 ``<FORMAT>`` 行，训练序列从 ``<TASK>`` 开始，
  与 ``infer_demo.ConstrainDemoGenerator.generate`` 的评测 prompt 完全一致。
* ``S2`` —— 同 S1，但判决按真证据混合：FAIL 样本占比 ≥ ``FAIL_MIN_RATIO``。

红线（沿用 T-0576）：

* FAIL 负例必须带真证据（``diagnostic_code`` 或 ``evidence.ok is False``），
  不允许手写 ``<V:FAIL>``；
* 没有负例时 **拒绝生成 S2**，不产出「全 PASS 看起来绿」的数据；
* 单条样本控制 token 字符占比 ≤ ``MAX_CONTROL_SHARE``（超了如实记进审计并报错）。

用法::

    python scripts/build_stageb_ablation.py --source stage_b/translation_tasks.jsonl \
        --out lightprism_runs/stageb_ablation/data [--negatives negatives.jsonl]

    python scripts/build_stageb_ablation.py --selftest

退出码：0 成功；2 输入不满足红线（缺负例 / 审计不过）。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

#: 与 T-0576 一致：PASS 上限 / FAIL 下限 / 单条控制字符占比上限。
PASS_MAX_RATIO = 0.70
FAIL_MIN_RATIO = 0.30
MAX_CONTROL_SHARE = 0.35
#: 单条样本在单 epoch 内的最大重复次数（结构约束，本脚本不重复样本）。
MAX_SAMPLE_REPEAT = 2

CONTROL_TOKEN_RE = re.compile(
    r"</?(?:TASK|CODE|FORMAT|PY|LIGHT)>"
    r"|<D:[A-Z_]+=[A-Z0-9_]+>"
    r"|<V:[A-Z]+(?:=[A-Z_]+)?>"
)

PASS_VERDICTS = {"PASS"}
FAIL_VERDICTS = {"FAIL", "ERR", "ERR=RUNTIME", "ERR=PARSE"}


class AuditError(ValueError):
    """数据形态不过红线。"""


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AuditError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def _control_share(text: str) -> float:
    if not text:
        return 0.0
    hit = sum(len(m.group(0)) for m in CONTROL_TOKEN_RE.finditer(text))
    return hit / len(text)


def _is_real_failure(row: Dict[str, Any]) -> bool:
    """负例必须带真证据：诊断码或构建期证据明确 ok=False。"""
    verdict = str(row.get("verdict") or "")
    if verdict.upper() not in FAIL_VERDICTS:
        return False
    if str(row.get("diagnostic_code") or "").strip():
        return True
    evidence = row.get("evidence")
    if isinstance(evidence, dict) and evidence.get("ok") is False:
        return True
    return False


def _normalize(row: Dict[str, Any]) -> Dict[str, Any]:
    """只保留训练需要的字段，避免把上游临时字段带进数据目录。"""
    return {
        "kind": "light",
        "instruction": str(row.get("instruction") or row.get("task") or "").strip(),
        "light": str(row.get("light") or row.get("code") or "").strip(),
        "verdict": "FAIL" if str(row.get("verdict") or "").upper() in FAIL_VERDICTS else "PASS",
        "source": str(row.get("source") or ""),
        "category": str(row.get("category") or ""),
        "sha256": str(row.get("sha256") or ""),
        "evidence": str(row.get("diagnostic_code") or row.get("evidence_id") or ""),
    }


def audit_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """审计一份 Stage B 数据：判决占比、控制字符占比、空代码、重复。"""
    n = len(rows)
    if n == 0:
        raise AuditError("数据为空")
    verdicts = {"PASS": 0, "FAIL": 0}
    empty = 0
    worst = 0.0
    worst_id = ""
    shas: Dict[str, int] = {}
    for row in rows:
        v = str(row.get("verdict") or "PASS").upper()
        verdicts["FAIL" if v in FAIL_VERDICTS else "PASS"] += 1
        body = f"{row.get('instruction') or ''}{row.get('light') or ''}"
        if not str(row.get("light") or "").strip():
            empty += 1
        share = _control_share(body)
        if share > worst:
            worst, worst_id = share, str(row.get("sha256") or "")[:12]
        sha = str(row.get("sha256") or "")
        if sha:
            shas[sha] = shas.get(sha, 0) + 1

    pass_ratio = verdicts["PASS"] / n
    fail_ratio = verdicts["FAIL"] / n
    duplicates = sum(1 for c in shas.values() if c > 1)
    return {
        "samples": n,
        "pass": verdicts["PASS"],
        "fail": verdicts["FAIL"],
        "pass_ratio": round(pass_ratio, 6),
        "fail_ratio": round(fail_ratio, 6),
        "empty_code": empty,
        "max_control_share": round(worst, 6),
        "max_control_share_sample": worst_id,
        "duplicate_sha_samples": duplicates,
        "max_sample_repeat": MAX_SAMPLE_REPEAT,
        #: S0/S1 故意复现全 PASS 缺陷；把违规写进审计，不静默。
        "redline_violations": (
            [f"PASS 占比 {pass_ratio:.3f} > {PASS_MAX_RATIO}"]
            if pass_ratio > PASS_MAX_RATIO + 1e-9 else []
        ) + (
            [f"FAIL 占比 {fail_ratio:.3f} < {FAIL_MIN_RATIO}"]
            if fail_ratio < FAIL_MIN_RATIO - 1e-9 else []
        ),
    }


def check_redlines(audit: Dict[str, Any], *, arm: str) -> None:
    """S0/S1 是故意复现缺陷的对照臂，PASS 占比违规只记录、不拦；
    S2 是修正臂，必须过 T-0576 的 PASS/FAIL 比例。

    所有臂都必须过：单条控制字符占比、重复 sha。
    """
    problems: List[str] = []
    if arm == "S2":
        if audit["pass_ratio"] > PASS_MAX_RATIO + 1e-9:
            problems.append(f"PASS 占比 {audit['pass_ratio']:.3f} > {PASS_MAX_RATIO}")
        if audit["fail_ratio"] < FAIL_MIN_RATIO - 1e-9:
            problems.append(f"FAIL 占比 {audit['fail_ratio']:.3f} < {FAIL_MIN_RATIO}")
    if audit["max_control_share"] > MAX_CONTROL_SHARE + 1e-9:
        problems.append(
            f"单条控制字符占比 {audit['max_control_share']:.3f} > {MAX_CONTROL_SHARE}"
            f"（样本 {audit['max_control_share_sample']}）")
    if audit["duplicate_sha_samples"] > 0:
        problems.append(f"重复 sha 样本 {audit['duplicate_sha_samples']} 条")
    if problems:
        raise AuditError(f"{arm} 未过红线：" + "；".join(problems))


def _mix_fail(positives: Sequence[Dict[str, Any]],
              negatives: Sequence[Dict[str, Any]],
              seed: int = 20261202) -> List[Dict[str, Any]]:
    """按 FAIL 占比 ≥0.30 反向抽正例，负例全量保留（不重复、不伪造）。"""
    bad = [_normalize(r) for r in negatives if _is_real_failure(r)]
    if not bad:
        raise AuditError("负例里没有带真证据的 FAIL 样本")
    good = [_normalize(r) for r in positives if str(r.get("verdict") or "PASS").upper() in PASS_VERDICTS]
    if not good:
        raise AuditError("正例为空，无法混合")
    # 需要 n_bad / (n_bad + n_good) >= FAIL_MIN_RATIO
    keep = int(len(bad) * (1.0 - FAIL_MIN_RATIO) / FAIL_MIN_RATIO)
    keep = max(1, min(keep, len(good)))
    rng = random.Random(seed)
    picked = list(good)
    rng.shuffle(picked)
    rows = picked[:keep] + bad
    rng.shuffle(rows)
    return rows


def build_arm(rows: Sequence[Dict[str, Any]], out_dir: Path, *,
              arm: str, prompt_style: str, token_budget: int,
              source: Path, decisions: Path | None = None) -> Dict[str, Any]:
    audit = audit_rows(rows)
    check_redlines(audit, arm=arm)
    data_dir = out_dir / arm / "stage_b"
    write_jsonl(data_dir / "translation_tasks.jsonl", rows)
    decisions_rows = 0
    if decisions is not None:
        # T-0612 S3：把真实运行时决策日志原样拷贝进数据目录，train_demo 的
        # render_decision_samples 才会读到（否则 <D:…> 监督恒为 0）。
        payload = Path(decisions).read_bytes()
        (data_dir / "decisions.jsonl").write_bytes(payload)
        decisions_rows = sum(1 for line in payload.decode("utf-8").splitlines() if line.strip())
    plan = {
        "task": "T-0612",
        "arm": arm,
        "prompt_style": prompt_style,
        "token_budget": token_budget,
        "source": str(source),
        "samples": len(rows),
        "decisions_rows": decisions_rows,
        "audit": audit,
        "note": "同 base / 同预算 / 同 seed；S0 保留 <FORMAT> 前缀，S1/S2 从 <TASK> 开始",
    }
    (out_dir / arm / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return plan


def build(source: Path, out_dir: Path, *, negatives: Path | None = None,
          decisions: Path | None = None,
          token_budget: int = 20_000_000,
          arms: Sequence[str] = ("S0", "S1", "S2")) -> Dict[str, Any]:
    unknown = [a for a in arms if a not in ("S0", "S1", "S2", "S3")]
    if unknown:
        raise AuditError(f"未知臂：{unknown}")
    rows = read_jsonl(source)
    positives = [r for r in rows if str(r.get("verdict") or "PASS").upper() in PASS_VERDICTS]
    if not positives:
        raise AuditError("源数据没有 PASS 样本")

    plans: Dict[str, Any] = {}
    if "S0" in arms:
        # S0：完全复现现状（判决原样、带 FORMAT 前缀）。
        plans["S0"] = build_arm([_normalize(r) for r in rows], out_dir, arm="S0",
                                prompt_style="format", token_budget=token_budget, source=source)
    if "S1" in arms:
        # S1：只改提示形态，判决仍为源数据（全 PASS 时 PASS 占比 100%）。
        plans["S1"] = build_arm([_normalize(r) for r in positives], out_dir, arm="S1",
                                prompt_style="task", token_budget=token_budget, source=source)

    if "S2" in arms:
        # S2：必须有真证据负例；缺了就直接拒绝，不产出假绿数据。
        if negatives is None:
            raise AuditError("S2 需要 --negatives（带诊断码的真证据失败样本）；未提供则拒绝构建")
        neg_rows = read_jsonl(negatives)
        mixed = _mix_fail(positives, neg_rows)
        plans["S2"] = build_arm(mixed, out_dir, arm="S2",
                                prompt_style="task", token_budget=token_budget, source=source)
    if "S3" in arms:
        # S3：S1 的全部正例 + 真实决策日志（补齐 <D:…> 监督）。缺日志就拒绝。
        if decisions is None:
            raise AuditError("S3 需要 --decisions（真实运行时决策日志 decisions.jsonl）")
        plans["S3"] = build_arm([_normalize(r) for r in positives], out_dir, arm="S3",
                                prompt_style="task", token_budget=token_budget, source=source,
                                decisions=decisions)
    return plans


# ---------------------------------------------------------------------------
# 自检：不依赖集群与真实语料，覆盖三臂关键差异与红线
# ---------------------------------------------------------------------------
def _selftest() -> int:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="t0612_selftest_") as tmp:
        root = Path(tmp)
        src = root / "translation_tasks.jsonl"
        write_jsonl(src, [
            {"kind": "light", "instruction": f"把第 {i} 个数加一", "light": f"打印 {i} + 1",
             "verdict": "PASS", "sha256": f"pos{i}", "source": "selftest"}
            for i in range(1, 11)
        ])
        neg = root / "negatives.jsonl"
        write_jsonl(neg, [
            {"instruction": "把两个数相加", "light": "设 甲 为 1", "verdict": "FAIL",
             "diagnostic_code": "L3001", "sha256": "neg1"},
            {"instruction": "打印列表", "light": "打印(甲[9])", "verdict": "FAIL",
             "diagnostic_code": "L3002", "sha256": "neg2"},
        ])

        plans = build(src, root / "out", negatives=neg, token_budget=1_000)
        assert plans["S0"]["prompt_style"] == "format"
        assert plans["S1"]["prompt_style"] == "task"
        # S0/S1 复现全 PASS 缺陷：审计必须把它写成违规，而不是装作合规
        assert plans["S0"]["audit"]["pass_ratio"] == 1.0
        assert plans["S0"]["audit"]["redline_violations"]
        assert plans["S1"]["audit"]["redline_violations"]
        assert plans["S2"]["audit"]["fail_ratio"] >= FAIL_MIN_RATIO - 1e-9, plans["S2"]["audit"]
        # S2 混合后正例被抽稀，不应再是 100% PASS
        assert plans["S2"]["audit"]["pass_ratio"] <= PASS_MAX_RATIO + 1e-9
        assert not plans["S2"]["audit"]["redline_violations"], plans["S2"]["audit"]

        def rows_of(d: Path) -> List[Dict[str, Any]]:
            return read_jsonl(d / "stage_b" / "translation_tasks.jsonl")

        assert rows_of(root / "out" / "S0")[0]["verdict"] in {"PASS", "FAIL"}
        s2 = rows_of(root / "out" / "S2")
        fails = [r for r in s2 if r["verdict"] == "FAIL"]
        assert fails, "S2 必须有 FAIL 负例"
        assert all(r["evidence"] for r in fails), "S2 每条 FAIL 负例必须带真证据"

        # 没给负例时只跑 S0/S1 是允许的；要求 S2 必须拒绝
        only = build(src, root / "out2", negatives=None, token_budget=1_000, arms=("S0", "S1"))
        assert set(only) == {"S0", "S1"}
        try:
            build(src, root / "out2b", negatives=None, token_budget=1_000, arms=("S0", "S2"))
        except AuditError:
            pass
        else:
            raise AssertionError("缺负例时仍生成了 S2")

        # 控制 token 挤满的单条样本要被审计拦下
        dirty = root / "dirty.jsonl"
        write_jsonl(dirty, [{"kind": "light", "instruction": "x",
                             "light": "<V:PASS>" * 20, "verdict": "PASS", "sha256": "d1"}])
        try:
            build_arm([_normalize(r) for r in read_jsonl(dirty)], root / "out3",
                      arm="S0", prompt_style="format", token_budget=1, source=dirty)
        except AuditError:
            pass
        else:
            raise AssertionError("控制字符超限未被拦下")

    print("selftest OK：S0/S1/S2 形态、FAIL 比例、缺负例拒绝、控制字符红线")
    return 0


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-0612 Stage B 形态消融数据构建")
    ap.add_argument("--source", type=Path, help="stage_b/translation_tasks.jsonl")
    ap.add_argument("--out", type=Path, help="输出根目录")
    ap.add_argument("--negatives", type=Path, default=None,
                    help="带真证据的 FAIL 样本 jsonl（S2 必需）")
    ap.add_argument("--decisions", type=Path, default=None,
                    help="真实运行时决策日志 decisions.jsonl（S3 必需）")
    ap.add_argument("--token-budget", type=int, default=20_000_000)
    ap.add_argument("--arms", nargs="+", default=["S0", "S1", "S2"],
                    choices=("S0", "S1", "S2", "S3"),
                    help="只构建这些臂（默认三臂；S3 = S1 + 真实决策日志）")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.source or not args.out:
        ap.error("需要 --source 与 --out（或 --selftest）")
    try:
        plans = build(args.source, args.out, negatives=args.negatives,
                      decisions=args.decisions,
                      token_budget=args.token_budget, arms=args.arms)
    except AuditError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(plans, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())