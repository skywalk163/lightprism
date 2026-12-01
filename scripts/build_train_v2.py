"""T-0577 数据引擎 CLI：构建 / 验收 ``data/train_v2``。

用法：
    python scripts/build_train_v2.py --build data/train_v2 --light-root <light 仓> --workers 8
    python scripts/build_train_v2.py --validate data/train_v2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for extra in (ROOT / "src", ROOT / "src" / "lightprism" / "data"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

DEFAULT_LIGHT_ROOT = os.environ.get("LIGHT_ROOT") or str(
    Path(r"G:\dswork\duan-light-merge\light-merge"))
DEFAULT_REPORT = ROOT / "reports" / "数据引擎_2026-12.md"


def _eval_texts() -> list:
    """评测集参照：data/eval 的 36 条 + T-0576 v2 的旧评测（存在才读）。"""
    texts: list = []
    eval_path = ROOT / "data" / "eval" / "unconstrained_tasks.json"
    if eval_path.is_file():
        doc = json.loads(eval_path.read_text(encoding="utf-8"))
        for item in doc.get("prompts") or []:
            texts.append(str(item.get("prompt") or ""))
            texts.append(str(item.get("expect") or ""))
    old = ROOT / "data" / "train_v2_hygiene" / "manifest.json"
    if old.is_file():
        try:
            doc = json.loads(old.read_text(encoding="utf-8"))
            texts.extend(doc.get("eval_prompts") or [])
        except json.JSONDecodeError:
            pass
    return [t for t in texts if t]


def cmd_build(args) -> int:
    from synth.assemble import build_dataset

    light_root = Path(args.light_root)
    if not light_root.is_dir():
        print(f"[build] light 仓不存在：{light_root}", file=sys.stderr)
        return 2
    manifest = build_dataset(Path(args.out), light_root, workers=args.workers,
                             target_tokens=args.target_tokens,
                             eval_texts=_eval_texts(),
                             log=lambda msg: print(msg, flush=True))
    print(f"[build] 样本 {manifest['counts']['samples']:,} 条，"
          f"token {manifest['tokens']['total']:,}，"
          f"通过率 {manifest['verify']['pass_rate']:.1%}，"
          f"骨架 {manifest['counts']['skeletons']:,}")
    return 0


def cmd_validate(args) -> int:
    from synth.check import format_report, validate

    result = validate(Path(args.dataset))
    print(f"[validate] {Path(args.dataset)}")
    print(f"  样本 {len(result['rows']):,} 条；总 token（字符口径）{result['total']:,}")
    for check in result["checks"]:
        flag = "OK" if check["ok"] else "FAIL"
        print(f"  [{flag}] {check['name']}：{check['value']}（判据 {check['limit']}）")
    print("  来源：" + "，".join(f"{k}={v:,}" for k, v in sorted(result["by_source"].items())))
    print("  类别：" + "，".join(f"{k}={v['share']:.1%}"
                                 for k, v in sorted(result["cats"].items(), key=lambda kv: -kv[1]["chars"])))
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(format_report(result, Path(args.dataset)), encoding="utf-8", newline="\n")
    print(f"  报告：{report}")
    if result["problems"]:
        print("[validate] 未通过：" + "；".join(result["problems"]))
        return 1
    print("[validate] 全部红线通过")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="T-0577 LightPrism 数据引擎")
    parser.add_argument("--build", action="store_true", help="构建数据集")
    parser.add_argument("--validate", action="store_true", help="校验数据集")
    parser.add_argument("--out", default="data/train_v2", help="构建输出目录")
    parser.add_argument("--dataset", default="data/train_v2", help="待校验目录")
    parser.add_argument("--light-root", default=DEFAULT_LIGHT_ROOT)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--target-tokens", type=int, default=0,
                        help="按比例缩放五路预算（0 = 用卡面 150M；冒烟测试用 2000000）")
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    # 卡面验收写的是 `--validate data/train_v2`（位置参数），这里两种写法都认
    parser.add_argument("dataset_pos", nargs="?", default="",
                        help="数据集目录（等价于 --dataset/--out）")
    args = parser.parse_args(argv)
    if args.dataset_pos:
        args.dataset = args.dataset_pos
        if args.build and args.out == "data/train_v2":
            args.out = args.dataset_pos
    if args.build:
        return cmd_build(args)
    if args.validate:
        return cmd_validate(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
