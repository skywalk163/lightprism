# -*- coding: utf-8 -*-
"""T-0559 配比 A/B 配置的回归测试。

覆盖卡面的三条要求：

1. A/B 两组**只有** ``decision_repeat`` 与 ``control_weight`` 不同，其余参数逐字相同
   （步数尤其不许混进配比变量）；
2. A 组（``decision_repeat=15 / control_weight=2.0``）的决策 token 密度压到 2% 以内，
   且控制 / 决策密度都低于 B 组；
3. 两组的 argv 能被 ``demo/train_demo.py`` 的 argparse 原样吃下 —— 同时验证
   ``train_demo.py`` 的默认值没有被本卡改动（A/B 全靠命令行覆盖）。

统计口径走的是 ``DemoTrainer.prepare_data()``，一次 prepare 约十几秒，
所以 A/B 两份计划在模块级 fixture 里只算一次，各用例共用。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AB_SCRIPT = ROOT / "scripts" / "ab_config.py"
TRAIN_MODULE = ROOT / "src" / "lightprism" / "demo" / "train_demo.py"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_ab_config():
    spec = importlib.util.spec_from_file_location("lp_ab_config", AB_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lp_ab_config"] = mod
    spec.loader.exec_module(mod)
    return mod


ab = _load_ab_config()


@pytest.fixture(scope="module")
def plan():
    """默认参数下的 A/B 计划（含真实 token 统计）。"""
    return ab.build_plan()


@pytest.fixture(scope="module")
def parser():
    from lightprism.demo.train_demo import build_arg_parser

    return build_arg_parser()


# ---- 1. 只在一个配比变量上分叉 -------------------------------------------
def test_groups_differ_only_in_two_variables(plan, parser):
    a = plan["groups"]["A"]
    b = plan["groups"]["B"]

    diff = {k for k in a["params"] if a["params"][k] != b["params"][k]}
    assert diff == {"decision_repeat", "control_weight"}, f"意外的分叉参数：{diff}"

    # argv 层面也逐字比较：掩掉两个变量的取值后必须完全相同。
    def masked(argv, tags):
        out, skip = [], False
        for tok in argv:
            if skip:
                skip = False
                out.append("<VAR>")
                continue
            if tok in tags:
                out.append(tok)
                skip = True
                continue
            out.append(tok)
        return out

    tags = {"--decision-repeat", "--control-weight"}
    assert masked(a["argv"], tags) == masked(b["argv"], tags)

    # 步数差异不许混进配比变量。
    na, nb = parser.parse_args(a["argv"][3:]), parser.parse_args(b["argv"][3:])
    assert na.steps == nb.steps == 2000
    assert na.seed == nb.seed == 20261112
    assert na.seq_len == nb.seq_len == 512
    assert na.batch_size == nb.batch_size == 4
    assert na.sft_repeat == nb.sft_repeat == 2
    assert na.err_repeat == nb.err_repeat == 5


# ---- 2. A 组把决策密度压回 2% 以内 ---------------------------------------
def test_group_a_pulls_decision_density_below_target(plan):
    a = plan["groups"]["A"]["expected"]
    b = plan["groups"]["B"]["expected"]

    assert a["decision_token_density"] <= ab.DECISION_DENSITY_TARGET
    assert a["decision_density_ok"] is True
    # 相对 B 组必须是实打实的下降，不是持平。
    assert a["decision_token_density"] < b["decision_token_density"]
    assert a["control_token_density"] < b["control_token_density"]
    assert a["loss_weighted_control_share"] < b["loss_weighted_control_share"]


def test_group_b_reproduces_300m_2000_baseline(plan):
    """B 组必须还是 300m_2000 的那套配比：决策密度 ≈ 2.04%（实测 2.0398%）。"""
    b = plan["groups"]["B"]
    assert b["params"]["decision_repeat"] == 30
    assert b["params"]["control_weight"] == 3.0
    stats = b["data_stats"]
    assert stats["available"] is True
    assert stats["decision_token_density"] == pytest.approx(0.0204, abs=0.0005)
    assert stats["decision_density_ok"] is False  # 超了 2% 的线，正是要修的地方


# ---- 3. 配置能被 demo/train_demo.py 的 argparse 原样吃下 -----------------
def test_argv_parsable_by_train_demo(plan, parser):
    for tag, want in (("A", (15, 2.0)), ("B", (30, 3.0))):
        argv = plan["groups"][tag]["argv"]
        assert argv[:3] == ["python", "-m", "lightprism.demo.train_demo"]
        ns = parser.parse_args(argv[3:])  # 未登记参数会抛 SystemExit
        assert ns.decision_repeat == want[0]
        assert ns.control_weight == want[1]
        assert ns.config == "configs/300m.json"
        assert ns.steps == 2000


def test_demo_defaults_untouched(parser):
    """红线：demo/train_demo.py 的默认值一个都没改，A/B 只走命令行覆盖。"""
    ns = parser.parse_args([])
    assert ns.decision_repeat == 30
    assert ns.control_weight == 3.0
    assert ns.sft_repeat == 2
    assert ns.err_repeat == 5
    assert ns.steps == 50


def test_script_source_does_not_patch_demo(tmp_path):
    """脚本自己也不许往 demo/train_demo.py 里写默认值（只允许命令行覆盖）。"""
    src = AB_SCRIPT.read_text(encoding="utf-8")
    assert "train_demo.py" in src  # 只作为入口路径出现
    for bad in ("add_argument(\"--decision-repeat\", default=15",
                "add_argument(\"--control-weight\", default=2.0"):
        assert bad not in src


# ---- 4. 判定口径：不看 val loss，只引 T-0558 指标 ------------------------
def test_eval_rule_uses_t0558_metrics_not_val_loss(plan):
    ev = plan["eval"]
    keys = {m["key"] for m in ev["metrics"]}
    assert keys == {"unconstrained_structure_legal_rate", "repeat_rate",
                    "semantic_accuracy", "control_token_density"}
    assert ev["primary_metric"] == "control_token_density"
    rule = " ".join(ev["rule"])
    assert "val loss" in rule and "不算数" in rule
    # 判定规则里不许把 val loss 当判据
    assert "val_loss" not in json.dumps(ev["metrics"])


# ---- 5. 落盘 -------------------------------------------------------------
def test_write_plan_roundtrip(plan, tmp_path):
    out = ab.write_plan(tmp_path / "ab_config_test.json", plan)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["task"] == "T-0559"
    assert set(loaded["groups"]) == {"A", "B"}
    for tag in ("A", "B"):
        assert loaded["groups"][tag]["argv"]
        assert loaded["groups"][tag]["data_stats"]["available"] is True
    assert loaded["checks"]["unexpected_diffs"] == []
    assert loaded["checks"]["steps_identical"] is True


def test_default_out_path_is_dated():
    p = ab.default_out_path("20261129")
    assert p.name == "ab_config_20261129.json"
    assert p.parent.name == "reports"
