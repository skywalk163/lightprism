# -*- coding: utf-8 -*-
"""T-0559：训练数据配比 A/B 的配置快照与预期密度核算。

## 这张卡解决什么

``300m_2000`` 那次训练用 ``control_weight=3.0 / decision_repeat=30 /
sft_repeat=2 / err_repeat=5``，验收在生成侧实测控制 token 密度 **12.97%**
（单条最高 20%），而训练集决策密度只有 **2.04%** —— 模型在「为了决策而决策」
地放大控制 token。根因候选有两个方向：配比（``decision_repeat`` /
``control_weight``）和步数。本脚本把配比这一维单独抽出来做 A/B：

* **A 组**：``--decision-repeat 15 --control-weight 2.0``（把决策密度压回 2% 以内）；
* **B 组**：保持现配置 ``decision_repeat=30 / control_weight=3.0``；
* 两组除这两个变量外**逐字相同**（seed / steps / seq_len / batch_size / 模型配置…），
  步数差异不许混进配比变量；``demo/train_demo.py`` 的默认值一个都不改 —— A/B 全靠
  命令行覆盖。

输出 ``reports/ab_config_<日期>.json``：每组的 argv、训练数据 token 统计（直接调
``DemoTrainer.prepare_data()`` 的统计，不自己另算一套），以及基于该统计算出的
预期控制 / 决策 token 密度。

## 统计怎么来

``prepare_data()`` 只依赖 ``cfg`` 与 ``vocab``，不碰模型；为了不在 CPU 上白建一个
300M 参数模型，这里用 ``object.__new__`` 造一个「只有数据侧」的 trainer 实例再调
``prepare_data()``。被复用的仍然是训练管线自己的分词 / 加权 / 切分 / 打包代码，
统计口径与真实训练完全一致。

统计不依赖 torch（只有词表 + 分词 + JSONL 读盘）；若 demo 管线导入失败或统一目录
缺失，脚本**优雅降级**：照样产出两组 argv，把 ``data_stats`` 置空并写明原因，不编造数字。

## 用法

```
PYTHONPATH=src python scripts/ab_config.py --out reports/ab_config_20261129.json
PYTHONPATH=src python scripts/ab_config.py --no-stats          # 只出 argv，跳过统计
```

## 判定口径（详见 reports/配比A-B设计.md）

**只看 val loss 不算数**。采纳 A 的条件是：用 T-0558 的无约束评测工具跑两组
checkpoint，控制 token 密度下降，且「无约束结构合法率 / 重复率 / 语义正确率」不恶化。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SCHEMA_VERSION = 1
TASK_ID = "T-0559"
TRAIN_MODULE = "lightprism.demo.train_demo"

#: 对照实验的固定量（两组逐字相同）。
DEFAULT_SEED = 20261112
DEFAULT_STEPS = 2000
DEFAULT_SEQ_LEN = 512
DEFAULT_BATCH_SIZE = 4
DEFAULT_MODEL_CONFIG = "configs/300m.json"
DEFAULT_SFT_REPEAT = 2
DEFAULT_ERR_REPEAT = 5
DEFAULT_TRANSLATE_REPEAT = 1

#: 现配置（300m_2000 那次训练的取值），B 组原样复刻。
BASELINE_CONTROL_WEIGHT = 3.0
BASELINE_DECISION_REPEAT = 30

#: A 组：把决策密度压回 2% 以内的两个旋钮。
A_CONTROL_WEIGHT = 2.0
A_DECISION_REPEAT = 15

#: 决策 token 密度上限（与 train_openi.py 的 DENSITY_MAX 同口径：2%）。
DECISION_DENSITY_TARGET = 0.02

#: 验收实测（scnet agent 2026-11-29 报告）：生成侧控制 token 密度 / 训练集决策密度。
OBSERVED_GENERATION_CONTROL_DENSITY = 0.1297
OBSERVED_TRAIN_DECISION_DENSITY = 0.0204
OBSERVED_MAX_SINGLE_SAMPLE_CONTROL_DENSITY = 0.20

#: 只允许在这两个变量上分叉。
VARIABLE_KEYS: Tuple[str, ...] = ("decision_repeat", "control_weight")

#: T-0558 无约束评测工具的指标名（本卡只引用，不依赖它跑通）。
EVAL_METRICS: Tuple[Dict[str, str], ...] = (
    {"key": "unconstrained_structure_legal_rate", "label": "无约束结构合法率"},
    {"key": "repeat_rate", "label": "重复率"},
    {"key": "semantic_accuracy", "label": "语义正确率"},
    {"key": "control_token_density", "label": "控制 token 密度"},
)


# --------------------------------------------------------------------------
# 组参数与 argv
# --------------------------------------------------------------------------
def build_group_params(
    decision_repeat: int,
    control_weight: float,
    *,
    sft_repeat: int = DEFAULT_SFT_REPEAT,
    err_repeat: int = DEFAULT_ERR_REPEAT,
    translate_repeat: int = DEFAULT_TRANSLATE_REPEAT,
    steps: int = DEFAULT_STEPS,
    seq_len: int = DEFAULT_SEQ_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    config: str = DEFAULT_MODEL_CONFIG,
) -> Dict[str, Any]:
    """一组的全部训练参数。除 ``decision_repeat`` / ``control_weight`` 外两组必须一致。"""
    return {
        "config": config,
        "steps": steps,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "seed": seed,
        "sft_repeat": sft_repeat,
        "translate_repeat": translate_repeat,
        "err_repeat": err_repeat,
        "decision_repeat": decision_repeat,
        "control_weight": control_weight,
    }


def build_argv(params: Dict[str, Any]) -> List[str]:
    """把一组参数翻成 ``python -m lightprism.demo.train_demo`` 的可直接执行 argv。

    **不动 demo 的默认值**：所有取值都靠命令行覆盖，未列出的参数两组都取同一默认。
    """
    argv = [
        "python", "-m", TRAIN_MODULE,
        "--config", str(params["config"]),
        "--steps", str(params["steps"]),
        "--seq-len", str(params["seq_len"]),
        "--batch-size", str(params["batch_size"]),
        "--seed", str(params["seed"]),
        "--sft-repeat", str(params["sft_repeat"]),
        "--translate-repeat", str(params["translate_repeat"]),
        "--err-repeat", str(params["err_repeat"]),
        "--decision-repeat", str(params["decision_repeat"]),
        "--control-weight", str(float(params["control_weight"])),
    ]
    return argv


def build_command(argv: Sequence[str]) -> str:
    """argv → 一行可直接粘进 shell 的命令（只做最朴素的空格拼接）。"""
    return " ".join(argv)


# --------------------------------------------------------------------------
# token 统计：复用 DemoTrainer.prepare_data()
# --------------------------------------------------------------------------
def _make_data_only_trainer(cfg: Any) -> Any:
    """造一个「只有数据侧」的 DemoTrainer：跳过模型 / 设备 / torch 初始化。

    ``prepare_data()`` 只用到 ``cfg`` 与 ``vocab``，用 ``object.__new__`` 绕过
    ``__init__`` 里的模型构建（300M 参数在 CPU 上建一遍只为数 token 不值得）。
    被复用的是训练管线自己的分词 / 加权 / 切分 / 打包代码，口径不变。
    """
    from lightprism.demo import train_demo as td

    trainer = object.__new__(td.DemoTrainer)
    trainer.cfg = cfg
    trainer.vocab = td.load_demo_vocab(td.resolve_vocab_path(cfg.data_dir or None))
    trainer.train_blocks = []
    trainer.train_weights = []
    trainer.val_blocks = []
    trainer.train_meta = {}
    trainer.history = []
    trainer.step_count = 0
    trainer._prepared = False
    return trainer


def collect_data_stats(params: Dict[str, Any]) -> Dict[str, Any]:
    """跑一次 ``prepare_data()``，返回统计 + 基于统计算出的预期密度。

    无 torch / 数据缺失时不抛异常，返回 ``{"available": False, "reason": ...}``。
    """
    try:
        from lightprism.demo.train_demo import DemoTrainConfig
    except Exception as exc:  # noqa: BLE001 - 环境缺 src / 缺依赖都要降级
        return {"available": False, "reason": f"无法导入 demo 训练管线：{exc!r}"}

    cfg = DemoTrainConfig(
        config=str(params["config"]),
        steps=int(params["steps"]),
        seq_len=int(params["seq_len"]),
        batch_size=int(params["batch_size"]),
        seed=int(params["seed"]),
        control_weight=float(params["control_weight"]),
        sft_repeat=int(params["sft_repeat"]),
        translate_repeat=int(params["translate_repeat"]),
        decision_repeat=int(params["decision_repeat"]),
        err_repeat=int(params["err_repeat"]),
    )
    try:
        trainer = _make_data_only_trainer(cfg)
        meta = trainer.prepare_data()
    except Exception as exc:  # noqa: BLE001 - 统一目录缺失 / 词表缺失都算降级
        return {"available": False, "reason": f"prepare_data() 失败：{exc!r}"}

    total = int(meta["corpus_tokens"]) + int(meta["sample_tokens"])
    control = int(meta["control_tokens"])
    decision = int(meta["decision_tokens"])
    weight = float(params["control_weight"])
    # loss 加权后的控制 token 占比：控制 token 权重 w，文本 token 权重 1。
    weighted_control_share = (weight * control / (weight * control + (total - control))) \
        if total else 0.0

    stats: Dict[str, Any] = {
        "available": True,
        "source": "DemoTrainer.prepare_data()",
        "data_dir": meta["data_dir"],
        "corpus_source": meta["corpus_source"],
        "corpus_files": meta["corpus_files"],
        "corpus_files_skipped": meta["corpus_files_skipped"],
        "train_files": meta["train_files"],
        "val_files": meta["val_files"],
        "sample_counts": meta["sample_counts"],
        "sample_repeats": meta["sample_repeats"],
        "corpus_tokens": meta["corpus_tokens"],
        "sample_tokens": meta["sample_tokens"],
        "train_tokens_total": total,
        "packed_train_blocks": meta["train_blocks"],
        "packed_train_tokens": meta["train_tokens"],
        "control_tokens": control,
        "decision_tokens": decision,
        "validation_tokens": meta["validation_tokens"],
        "unk_tokens": meta["unk_tokens"],
        "control_token_density": round(control / max(total, 1), 6),
        "decision_token_density": round(decision / max(total, 1), 6),
        "raw_decision_token_density": meta["raw_decision_ratio"],
        "loss_weighted_control_share": round(weighted_control_share, 6),
        "decision_density_target": DECISION_DENSITY_TARGET,
        "decision_density_ok": decision / max(total, 1) <= DECISION_DENSITY_TARGET,
        "density_scope": "训练序列 token 口径（语料 + 重复进流样本，未计切块丢弃的余块）",
    }
    return stats


# --------------------------------------------------------------------------
# 组装计划
# --------------------------------------------------------------------------
def _group_entry(name: str, params: Dict[str, Any], out_dir: str,
                 stats: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    argv = build_argv(params)
    entry: Dict[str, Any] = {
        "name": name,
        "params": dict(params),
        "argv": argv,
        "command": build_command(argv),
        # 产物目录：不属于配比变量，跑之前自己追加 --out-dir 区分；
        # 两组 argv 因此保持逐字相同（只有两个变量不同）。
        "suggested_out_dir": out_dir,
        "data_stats": stats if stats is not None else {"available": False,
                                                      "reason": "未跑统计（--no-stats）"},
    }
    if stats and stats.get("available"):
        entry["expected"] = {
            "control_token_density": stats["control_token_density"],
            "decision_token_density": stats["decision_token_density"],
            "loss_weighted_control_share": stats["loss_weighted_control_share"],
            "decision_density_target": DECISION_DENSITY_TARGET,
            "decision_density_ok": stats["decision_density_ok"],
        }
    return entry


def build_plan(
    *,
    a_decision_repeat: int = A_DECISION_REPEAT,
    a_control_weight: float = A_CONTROL_WEIGHT,
    b_decision_repeat: int = BASELINE_DECISION_REPEAT,
    b_control_weight: float = BASELINE_CONTROL_WEIGHT,
    sft_repeat: int = DEFAULT_SFT_REPEAT,
    err_repeat: int = DEFAULT_ERR_REPEAT,
    translate_repeat: int = DEFAULT_TRANSLATE_REPEAT,
    steps: int = DEFAULT_STEPS,
    seq_len: int = DEFAULT_SEQ_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    config: str = DEFAULT_MODEL_CONFIG,
    with_stats: bool = True,
    say: Optional[Any] = None,
) -> Dict[str, Any]:
    """生成 A/B 计划（两个组的 argv + 数据统计 + 预期密度）。

    ``steps`` / ``seed`` / ``seq_len`` / ``batch_size`` / ``sft_repeat`` /
    ``err_repeat`` / ``translate_repeat`` 两组共用 —— 步数差异不许混进配比变量。
    """
    log = say or (lambda msg: None)
    common = dict(
        sft_repeat=sft_repeat, err_repeat=err_repeat, translate_repeat=translate_repeat,
        steps=steps, seq_len=seq_len, batch_size=batch_size, seed=seed, config=config,
    )
    params_a = build_group_params(a_decision_repeat, a_control_weight, **common)
    params_b = build_group_params(b_decision_repeat, b_control_weight, **common)

    stats_a = stats_b = None
    if with_stats:
        log("[ab] 统计 A 组（decision_repeat=%d, control_weight=%s）…"
            % (a_decision_repeat, a_control_weight))
        stats_a = collect_data_stats(params_a)
        log("[ab] 统计 B 组（decision_repeat=%d, control_weight=%s）…"
            % (b_decision_repeat, b_control_weight))
        stats_b = collect_data_stats(params_b)

    plan: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK_ID,
        "repo": "lightprism",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "purpose": "压回决策密度：A=decision_repeat 15 / control_weight 2.0，B=现配置 30 / 3.0，"
                   "其余参数逐字相同，用 T-0558 无约束评测判定，不看 val loss。",
        "variables": list(VARIABLE_KEYS),
        "fixed": {
            "seed": seed,
            "steps": steps,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "sft_repeat": sft_repeat,
            "err_repeat": err_repeat,
            "translate_repeat": translate_repeat,
            "model_config": config,
            "entry": TRAIN_MODULE,
            "note": "A/B 只覆盖命令行参数；demo/train_demo.py 的默认值不改。",
        },
        "baseline_300m_2000": {
            "control_weight": BASELINE_CONTROL_WEIGHT,
            "decision_repeat": BASELINE_DECISION_REPEAT,
            "sft_repeat": DEFAULT_SFT_REPEAT,
            "err_repeat": DEFAULT_ERR_REPEAT,
            "observed_train_decision_density": OBSERVED_TRAIN_DECISION_DENSITY,
            "observed_generation_control_density": OBSERVED_GENERATION_CONTROL_DENSITY,
            "observed_max_single_sample_control_density":
                OBSERVED_MAX_SINGLE_SAMPLE_CONTROL_DENSITY,
            "source": "scnet agent 2026-11-29 验收报告",
        },
        "density_target": DECISION_DENSITY_TARGET,
        "groups": {
            "A": _group_entry("A", params_a, "checkpoints/ab_A", stats_a),
            "B": _group_entry("B", params_b, "checkpoints/ab_B", stats_b),
        },
        "eval": {
            "tool": "T-0558 无约束评测",
            "metrics": [dict(m) for m in EVAL_METRICS],
            "primary_metric": "control_token_density",
            "rule": [
                "控制 token 密度相对 B 下降（A < B），且 A 的训练侧决策密度 ≤ 2%；",
                "无约束结构合法率不低于 B（允许 ±0.5 个百分点测量噪声）；",
                "重复率不高于 B；语义正确率不低于 B；",
                "三条同时满足才采纳 A；只报 val loss 不算数（val loss 不参与判定）。",
            ],
            "note": "本卡只产出配置与预期密度；真实判定要等两组各跑 2000 步后用 T-0558 生成侧评测。",
        },
    }

    # 自检：两组 argv 只在两个变量上分叉。
    diff = [k for k in ("decision_repeat", "control_weight")
            if params_a[k] != params_b[k]]
    unchanged = [k for k in params_a if k not in VARIABLE_KEYS and params_a[k] != params_b[k]]

    warnings: List[str] = []
    if unchanged:
        warnings.append("除配比变量外还有参数不一致：" + ", ".join(unchanged))
    if stats_a and stats_a.get("available"):
        density_a = stats_a["decision_token_density"]
        target = DECISION_DENSITY_TARGET
        if density_a > target:
            warnings.append(
                f"A 组决策密度 {density_a:.4%} 仍高于目标 {target:.0%}："
                "先把 decision_repeat 再往下压，别把 control_weight 继续降")
        if stats_b and stats_b.get("available"):
            if stats_a["control_token_density"] >= stats_b["control_token_density"]:
                warnings.append("A 组控制 token 密度没有低于 B 组，这次 A/B 白跑")
            ratio = (stats_a["control_token_density"]
                     / max(stats_b["control_token_density"], 1e-9))
            projection = OBSERVED_GENERATION_CONTROL_DENSITY * ratio
            plan["groups"]["A"]["expected"][
                "generation_control_density_projection"] = round(projection, 6)
            plan["groups"]["A"]["expected"]["projection_note"] = (
                "按「A/B 训练侧控制密度之比 × B 组实测生成侧 12.97%」线性缩放，"
                "只用于排期判断，不作为判据；真实数值必须由 T-0558 生成侧评测给出")
    else:
        reason = (stats_a or {}).get("reason", "统计未跑")
        warnings.append(f"数据统计不可用（{reason}）：本文件只给 argv，密度待统计补齐")

    plan["checks"] = {
        "differs_only_in": diff,
        "unexpected_diffs": unchanged,
        "steps_identical": params_a["steps"] == params_b["steps"],
        "decision_density_target": DECISION_DENSITY_TARGET,
    }
    plan["warnings"] = warnings
    return plan


# --------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------
def default_out_path(today: Optional[str] = None) -> Path:
    stamp = today or time.strftime("%Y%m%d")
    return ROOT / "reports" / f"ab_config_{stamp}.json"


def write_plan(path: str | Path, plan: Dict[str, Any]) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8", newline="\n")
    return p


def print_summary(plan: Dict[str, Any], out: Path) -> None:
    print("=" * 72)
    print(f"T-0559 配比 A/B 计划 -> {out}")
    fixed = plan["fixed"]
    print(f"固定量：seed={fixed['seed']} steps={fixed['steps']} seq_len={fixed['seq_len']} "
          f"batch_size={fixed['batch_size']} model={fixed['model_config']}")
    for tag in ("A", "B"):
        g = plan["groups"][tag]
        p = g["params"]
        print(f"[{tag}] decision_repeat={p['decision_repeat']} "
              f"control_weight={p['control_weight']} sft_repeat={p['sft_repeat']} "
              f"err_repeat={p['err_repeat']} steps={p['steps']}")
        print(f"    {g['command']}")
        exp = g.get("expected") or {}
        if exp:
            print(f"    预期控制 token 密度 {exp['control_token_density']:.4%} / "
                  f"决策密度 {exp['decision_token_density']:.4%} / "
                  f"loss 加权控制占比 {exp['loss_weighted_control_share']:.4%} / "
                  f"决策密度达标={exp['decision_density_ok']}")
        else:
            print(f"    统计不可用：{(g.get('data_stats') or {}).get('reason')}")
    print("判定：" + plan["eval"]["rule"][-1])
    for w in plan["warnings"]:
        print(f"[警告] {w}")
    print("=" * 72)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="T-0559 LightPrism 数据配比 A/B 配置生成（压回决策密度）")
    p.add_argument("--out", default="", help="输出 JSON（默认 reports/ab_config_<日期>.json）")
    p.add_argument("--a-decision-repeat", type=int, default=A_DECISION_REPEAT)
    p.add_argument("--a-control-weight", type=float, default=A_CONTROL_WEIGHT)
    p.add_argument("--b-decision-repeat", type=int, default=BASELINE_DECISION_REPEAT)
    p.add_argument("--b-control-weight", type=float, default=BASELINE_CONTROL_WEIGHT)
    p.add_argument("--sft-repeat", type=int, default=DEFAULT_SFT_REPEAT)
    p.add_argument("--err-repeat", type=int, default=DEFAULT_ERR_REPEAT)
    p.add_argument("--translate-repeat", type=int, default=DEFAULT_TRANSLATE_REPEAT)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--config", default=DEFAULT_MODEL_CONFIG, help="模型配置 JSON")
    p.add_argument("--no-stats", action="store_true",
                   help="跳过 prepare_data() 统计（只出 argv，最快）")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    plan = build_plan(
        a_decision_repeat=args.a_decision_repeat,
        a_control_weight=args.a_control_weight,
        b_decision_repeat=args.b_decision_repeat,
        b_control_weight=args.b_control_weight,
        sft_repeat=args.sft_repeat,
        err_repeat=args.err_repeat,
        translate_repeat=args.translate_repeat,
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        seed=args.seed,
        config=args.config,
        with_stats=not args.no_stats,
        say=lambda msg: print(msg, flush=True),
    )
    out = write_plan(args.out or default_out_path(), plan)
    print_summary(plan, out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
