#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-0579 验收：真训产物是否够格（步数 / token 数 / checkpoint / 报告 / 评测）。

口径写死在脚本里，**不看 val loss**，只回答四件事：

1. ``train_log.json`` 的训练 token 数 ≥ 3 亿（300M），且世界大小与设备是加速卡；
2. checkpoint：本地有 ``model.pt``，或报告里明确写「本地有、远端无」；
3. 评测：``reports/eval_true_train_<arm>.json`` 存在，含分级评测与连续性集两段；
4. 报告：``reports/真训第一轮_2026-12.md`` 含「分级评测」「判定」两节。

跨平台：只用 pathlib / json / argparse，不调用 head/grep/awk，
Windows / Linux / FreeBSD 退出码一致（0 通过，1 不通过）。

用法：
    python scripts/verify_true_train.py [--run-dir lightprism_runs/300m_v2_a1]
                                        [--min-tokens 300000000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOKEN_FLOOR = 300_000_000
REPORT_PATH = "reports/真训第一轮_2026-12.md"
REPORT_SECTIONS = ("分级评测", "判定")
REMOTE_NOTE = "本地有、远端无"

#: 不许被覆盖的历史产物（只检查仍在，不检查内容）
PROTECTED = (
    "lightprism_runs/300m_2000",
    "lightprism_runs/300m_ab_a",
    "lightprism_runs/300m_ab_b",
    "lightprism_runs/300m_ab_a2",
    "lightprism_runs/300m_ab_s8000",
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _tokens_from_log(log: dict) -> int:
    for key in ("tokens_seen", "train_tokens_seen"):
        val = log.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    steps = log.get("step_count") or log.get("steps") or 0
    cfg = log.get("config") or {}
    seq = cfg.get("seq_len") or 0
    batch = cfg.get("batch_size") or 0
    accum = cfg.get("grad_accum") or 1
    world = log.get("world_size") or (log.get("env") or {}).get("world_size") or 1
    if not steps:
        steps = len(log.get("history") or [])
    return int(steps) * int(seq) * int(batch) * int(accum) * int(world)


def check(root: Path, run_dir: Path, min_tokens: int) -> tuple[list[str], list[str]]:
    ok: list[str] = []
    bad: list[str] = []

    log_path = run_dir / "train_log.json"
    if not log_path.is_file() or log_path.stat().st_size == 0:
        bad.append(f"缺 train_log.json 或为空：{log_path.relative_to(root)}")
        log = {}
    else:
        try:
            log = _load_json(log_path)
        except json.JSONDecodeError as exc:
            bad.append(f"train_log.json 不是合法 JSON：{exc}")
            log = {}
        else:
            ok.append(f"train_log.json 存在（{log_path.stat().st_size:,} B）")

    if log:
        tokens = _tokens_from_log(log)
        steps = int(log.get("step_count") or log.get("steps") or len(log.get("history") or []) or 0)
        world = int(log.get("world_size") or (log.get("env") or {}).get("world_size") or 1)
        device = str(log.get("device") or (log.get("env") or {}).get("plan", {}).get("device_type") or "")
        if tokens >= min_tokens:
            ok.append(f"训练 token={tokens:,} ≥ {min_tokens:,}（步数 {steps}，世界大小 {world}）")
        else:
            bad.append(f"训练 token 不足：{tokens:,} < {min_tokens:,}（步数 {steps}，世界大小 {world}）")
        if "cuda" in device or "dcu" in device.lower():
            ok.append(f"设备={device}（DCU/GPU 路径）")
        else:
            bad.append(f"设备={device!r} 不是加速卡，CPU 冒烟不得冒充真训")

    ckpt = run_dir / "model.pt"
    report = root / REPORT_PATH
    report_text = report.read_text(encoding="utf-8", errors="replace") if report.is_file() else ""
    if ckpt.is_file() and ckpt.stat().st_size > 0:
        ok.append(f"checkpoint 存在（{ckpt.stat().st_size:,} B）")
    elif REMOTE_NOTE in report_text:
        ok.append(f"checkpoint 未随仓：报告已注明「{REMOTE_NOTE}」")
    else:
        bad.append(f"缺 checkpoint 且报告未注明「{REMOTE_NOTE}」：{ckpt.relative_to(root)}")

    arm = run_dir.name.replace("300m_v2_", "")
    eval_path = root / "reports" / f"eval_true_train_{arm}.json"
    if not eval_path.is_file() or eval_path.stat().st_size == 0:
        bad.append(f"缺评测产物：{eval_path.relative_to(root)}")
    else:
        try:
            ev = _load_json(eval_path)
        except json.JSONDecodeError as exc:
            bad.append(f"评测 JSON 不合法：{exc}")
        else:
            missing = [k for k in ("levels", "continuity", "verdict") if k not in ev]
            if missing:
                bad.append(f"评测缺段：{','.join(missing)}")
            else:
                levels = ev.get("levels") or {}
                ok.append(f"评测含分级评测 {sorted(levels)} / 连续性集 / 判定={ev.get('verdict')}")

    if not report.is_file():
        bad.append(f"缺报告：{REPORT_PATH}")
    else:
        missing = [s for s in REPORT_SECTIONS if s not in report_text]
        if missing:
            bad.append(f"报告缺节：{','.join(missing)}")
        else:
            ok.append(f"报告含 {' / '.join(REPORT_SECTIONS)}")

    for rel in PROTECTED:
        if not (root / rel).exists():
            bad.append(f"历史产物丢失（不许覆盖）：{rel}")

    return ok, bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-0579 真训产物验收")
    ap.add_argument("--run-dir", default="lightprism_runs/300m_v2_a1")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--min-tokens", type=int, default=TOKEN_FLOOR)
    args = ap.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    run_dir = (root / args.run_dir).resolve()
    print(f"检查根目录: {root}")
    print(f"训练目录  : {run_dir}")

    ok, bad = check(root, run_dir, args.min_tokens)
    for line in ok:
        print(f"  [OK]   {line}")
    for line in bad:
        print(f"  [FAIL] {line}")

    if bad:
        print("\n验收未通过：")
        for line in bad:
            print(f"  - {line}")
        return 1
    print("\n验收通过：300M token 真训、checkpoint、分级评测与判定报告齐备。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
