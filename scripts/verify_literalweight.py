# -*- coding: utf-8 -*-
"""T-1602 LITERALWEIGHT 全量 G2 评测产物复核（纯 CPU）。

复核 reports/t1358_literalweight_g2_eval_2026-12.json：
- task=T-1602、data.sha256 为 T-1541 ALIGN100 冻结值、model.sha256 为 64 位 hex；
- L0/L1 各 60 行、id 无重复、逐题字段齐全；
- summary 与逐题行重算完全一致；
- G2 主判据按固定阈值（L0 counts_toward>=51 且 L1 semantic_ok>=15）重算一致；
- 报告与训练日志存在且非空，日志含 `--literal-loss-weight 5.0`、`--no-loss-mask` 与 LITERALW。

用法：
    python scripts/verify_literalweight.py --selftest
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
EVAL_PATH = REPO / "reports" / "t1358_literalweight_g2_eval_2026-12.json"
REPORT_PATH = REPO / "reports" / "LITERALWEIGHT短解真训_2026-12.md"
TRAIN_LOG_PATH = REPO / "reports" / "t1358_literalweight_train.log"
L0_MIN = 51
L1_MIN = 15
DATA_SHA = "cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620"
DATA_ROWS = 35325

L0_REQUIRED = ("id", "level", "structure_ok", "truncated", "counts_toward", "natural_close",
               "empty_code", "code_len", "tokens", "max_run", "blank_ratio", "text", "code")
L1_REQUIRED = L0_REQUIRED + ("prompt", "check_pass", "check_error", "check_stdout",
                             "expect", "semantic_ok")


def _recompute_l0(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    return {
        "n": n,
        "counts_toward": sum(1 for r in rows if r.get("counts_toward")),
        "natural_close": sum(1 for r in rows if r.get("natural_close")),
        "truncated": sum(1 for r in rows if r.get("truncated")),
        "loop_ge100": sum(1 for r in rows if int(r.get("max_run") or 0) >= 100),
        "empty_code": sum(1 for r in rows if r.get("empty_code")),
        "blank_ratio_mean": round(sum(float(r.get("blank_ratio") or 0.0) for r in rows) / n, 4) if n else 0.0,
    }


def _recompute_l1(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    cp = sum(1 for r in rows if r.get("check_pass"))
    sem = sum(1 for r in rows if r.get("semantic_ok"))
    return {
        "n": n,
        "counts_toward": sum(1 for r in rows if r.get("counts_toward")),
        "natural_close": sum(1 for r in rows if r.get("natural_close")),
        "truncated": sum(1 for r in rows if r.get("truncated")),
        "loop_ge100": sum(1 for r in rows if int(r.get("max_run") or 0) >= 100),
        "empty_code": sum(1 for r in rows if r.get("empty_code")),
        "blank_ratio_mean": round(sum(float(r.get("blank_ratio") or 0.0) for r in rows) / n, 4) if n else 0.0,
        "check_pass": cp,
        "semantic_ok": sem,
        "semantic_rate": round(sem / n, 4) if n else 0.0,
        "check_timeout": sum(1 for r in rows if "Timeout" in str(r.get("check_error") or "")),
    }


def _check_summary(got: Dict[str, Any], want: Dict[str, Any], label: str) -> None:
    for k, v in want.items():
        assert k in got, f"{label}.summary 缺字段 {k}"
        if isinstance(v, float) or isinstance(got.get(k), float):
            assert abs(float(got[k]) - float(v)) <= 1e-4, f"{label}.{k} 不一致: {got[k]} != {v}"
        else:
            assert got[k] == v, f"{label}.{k} 不一致: {got[k]} != {v}"


def validate_doc(doc: Dict[str, Any], check_data: bool = True) -> Dict[str, Any]:
    assert doc.get("task") == "T-1602", f"task 应为 T-1602，实际 {doc.get('task')}"
    model = doc.get("model") or {}
    assert re.fullmatch(r"[0-9a-f]{64}", str(model.get("sha256") or "")), "model.sha256 非 64 位 hex"
    assert model.get("ckpt"), "缺 model.ckpt"
    if check_data:
        data = doc.get("data") or {}
        assert data.get("sha256") == DATA_SHA, f"data.sha256 应为 T-1541 冻结值，实际 {data.get('sha256')}"
        assert data.get("rows") == DATA_ROWS, f"data.rows 应为 {DATA_ROWS}，实际 {data.get('rows')}"
    ec = doc.get("eval_config") or {}
    assert ec.get("budget") == 480, "budget 应为 480"
    assert ec.get("guard_n") == 0, "guard_n 应为 0"
    assert ec.get("constrain_structure") is True, "constrain_structure 应为 True"
    assert ec.get("max_same_token_run") == 0, "max_same_token_run 应为 0"
    assert float(ec.get("check_timeout_s") or 0) == 10.0, "check_timeout_s 应为 10s"

    l0 = doc.get("L0_rows") or []
    l1 = doc.get("L1_rows") or []
    assert len(l0) == 60, f"L0_rows 应 60 行，实际 {len(l0)}"
    assert len(l1) == 60, f"L1_rows 应 60 行，实际 {len(l1)}"
    assert len({r.get("id") for r in l0}) == 60 and all(str(r.get("id", "")).startswith("L0-") for r in l0)
    assert len({r.get("id") for r in l1}) == 60 and all(str(r.get("id", "")).startswith("L1-") for r in l1)
    for r in l0:
        for k in L0_REQUIRED:
            assert k in r, f"{r.get('id')} 缺字段 {k}"
        assert r.get("level") == "L0"
        assert bool(r.get("counts_toward")) == (bool(r.get("structure_ok")) and not bool(r.get("truncated")))
    for r in l1:
        for k in L1_REQUIRED:
            assert k in r, f"{r.get('id')} 缺字段 {k}"
        assert r.get("level") == "L1"
        assert bool(r.get("counts_toward")) == (bool(r.get("structure_ok")) and not bool(r.get("truncated")))
        if r.get("semantic_ok"):
            assert r.get("check_pass") is True, f"{r.get('id')} semantic_ok 却 check_pass=False"

    s = doc.get("summary") or {}
    s0 = _recompute_l0(l0)
    s1 = _recompute_l1(l1)
    _check_summary(s.get("L0") or {}, s0, "L0")
    _check_summary(s.get("L1") or {}, s1, "L1")

    g2 = doc.get("g2") or {}
    want = {
        "L0_min": L0_MIN, "L1_min": L1_MIN,
        "L0_pass": s0["counts_toward"] >= L0_MIN,
        "L1_pass": s1["semantic_ok"] >= L1_MIN,
    }
    want["pass"] = bool(want["L0_pass"] and want["L1_pass"])
    for k, v in want.items():
        assert g2.get(k) == v, f"g2.{k} 不一致: {g2.get(k)} != {v}"
    return {"L0": s0, "L1": s1, "g2": want}


def selftest(repo: Path = REPO) -> Dict[str, Any]:
    eval_path = repo / "reports" / "t1358_literalweight_g2_eval_2026-12.json"
    report_path = repo / "reports" / "LITERALWEIGHT短解真训_2026-12.md"
    log_path = repo / "reports" / "t1358_literalweight_train.log"
    assert eval_path.is_file(), f"缺少 {eval_path}"
    assert report_path.is_file(), f"缺少 {report_path}"
    assert log_path.is_file() and log_path.stat().st_size > 100, f"训练日志缺失/过短 {log_path}"
    doc = json.loads(eval_path.read_text(encoding="utf-8"))
    res = validate_doc(doc)
    text = report_path.read_text(encoding="utf-8")
    assert len(text) > 500, "训练报告过短"
    for token in ("T-1602", "LITERALWEIGHT", "--literal-loss-weight", "5.0",
                  "--no-loss-mask", "15/60", "51/60"):
        assert token in text, f"训练报告缺少关键信息 {token}"
    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    for token in ("T-1602", "LITERALWEIGHT", "--literal-loss-weight", "5.0", "--no-loss-mask"):
        assert token in log_text, f"训练日志缺少 {token}"
    print("SELFTEST OK T-1602 LITERALWEIGHT: "
          f"L0 counts_toward={res['L0']['counts_toward']}/60 "
          f"L1 semantic_ok={res['L1']['semantic_ok']}/60 "
          f"L1 check_pass={res['L1']['check_pass']}/60 "
          f"g2={res['g2']}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1602 LITERALWEIGHT 产物复核")
    ap.add_argument("--selftest", action="store_true", help="校验冻结产物（默认）")
    ap.parse_args(argv)
    selftest(REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())