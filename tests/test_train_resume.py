# -*- coding: utf-8 -*-
"""T-0575：断点续训的口径测试。

覆盖卡面第 2 条：

1. checkpoint 存 model / optimizer / scheduler（步数 → lr）/ RNG / 数据游标；
2. ``--resume`` 接着跑，**lr 与数据顺序都不重置**；
3. 同 seed 对照：不中断 8 步 vs 跑到一半断掉再续到 8，逐步 loss 差 ≤1e-4；
4. 只保留 best-1 + last-1，不落盘杂七杂八的中间 checkpoint；
5. 多卡不可用必须报错退出，不许静默退回单卡。

全部用 ``configs/demo-3m.json`` 同构微缩模型（dim=32 / L=1）在 CPU 上跑，
不烧卡，也不需要 data/unified 全量。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lightprism.demo.train_demo import (
    DemoTrainConfig,
    DemoTrainer,
    cosine_lr,
)
from lightprism.train import DistInfo, dist_env, init_distributed

torch = pytest.importorskip("torch", reason="续训需要 torch")

#: 与 demo-3m 同构的微缩模型：结构一致、规模小到 CPU 秒级。
TINY_MODEL = {
    "vocab_size": 4096, "dim": 32, "n_layers": 1, "n_heads": 2, "max_seq": 64,
    "ffn_mult": 2.0, "qk_norm": True, "tie_embedding": True,
}

_TASKS = [
    {
        "task": "把两个数相加并打印",
        "steps": [{"code": "设 甲 为 1\n设 乙 为 2\n打印(甲 加 乙)。", "validation": "PASS"}],
        "meta": {"format": "json", "category": "json"},
    },
    {
        "task": "判断列表里最大值",
        "steps": [{"code": "设 甲 为 [3,9,2]\n打印(甲[1])。", "validation": "PASS"}],
        "meta": {"format": "json", "category": "json"},
    },
    {
        "task": "读 JSON 的字段",
        "steps": [{"code": "设 甲 为 1\n打印(甲)。", "validation": "WARN=NON_CANONICAL"}],
        "meta": {"format": "json", "category": "json"},
    },
]


def _write_tasks(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "json_tasks.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in _TASKS) + "\n",
        encoding="utf-8",
    )
    return data_dir


def _cfg(tmp_path: Path, out: Path, *, steps: int, max_steps: int = 0,
         resume: str = "") -> DemoTrainConfig:
    data_dir = tmp_path / "data"
    if not data_dir.is_dir():
        _write_tasks(tmp_path)
    return DemoTrainConfig(
        steps=steps,
        seq_len=64,
        batch_size=1,
        grad_accum=1,
        base_lr=3e-4,
        warmup=0,
        log_every=1,
        eval_every=0,
        seed=1234,
        # 指向不存在的 light 仓：只用 tmp 里的 3 条 SFT，语料为空也可跑
        light_root=str(tmp_path / "no_such_light"),
        data_dir=str(data_dir),
        out_dir=str(out),
        sft_repeat=1,
        translate_repeat=1,
        decision_repeat=1,
        err_repeat=1,
        device="cpu",
        amp="off",
        model=dict(TINY_MODEL),
        loss_mask=True,
        resume=resume,
        max_steps_this_run=max_steps,
        keep_best=1,
        keep_last=1,
    )


def _run(tmp_path: Path, out: Path, *, steps: int, max_steps: int = 0,
         resume: str = "") -> DemoTrainer:
    trainer = DemoTrainer(_cfg(tmp_path, out, steps=steps, max_steps=max_steps,
                               resume=resume))
    trainer.train()
    trainer.save()
    return trainer


# ---- 1. checkpoint 内容 --------------------------------------------------
def test_checkpoint_has_model_optim_step_rng_and_cursor(tmp_path: Path):
    out = tmp_path / "run"
    trainer = _run(tmp_path, out, steps=4, max_steps=4)
    assert trainer.step_count == 4

    payload = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    for key in ("model", "optim", "step", "rng", "data_cursor", "train_config",
                "model_config", "tokenizer_layout"):
        assert key in payload, f"checkpoint 缺 {key}"
    assert payload["step"] == 4
    # 数据游标：batch=1、grad_accum=1 → 4 步正好读过 4 块
    assert payload["data_cursor"]["pos"] == 4
    assert payload["data_cursor"]["epoch"] == 0
    assert payload["rng"].get("torch") is not None
    # optimizer 状态非空：否则续训等于换了个优化器
    state = payload["optim"]["state"]
    assert state and all("exp_avg" in v for v in state.values())


# ---- 2. 续训逐步对齐（同 seed 对照）------------------------------------
def test_resume_matches_uninterrupted_run(tmp_path: Path):
    full = _run(tmp_path, tmp_path / "full", steps=8)
    interrupted = _run(tmp_path, tmp_path / "split", steps=8, max_steps=4)
    assert interrupted.step_count == 4

    resumed = _run(tmp_path, tmp_path / "split", steps=8, resume="auto")
    assert resumed.step_count == 8, "续训没有跑到目标步数"

    full_loss = [r["loss"] for r in full.history]
    resumed_loss = [r["loss"] for r in resumed.history]
    assert len(full_loss) == len(resumed_loss) == 8
    for step in range(4, 8):
        assert abs(full_loss[step] - resumed_loss[step]) <= 1e-4, (
            f"step {step + 1} loss 漂移：{full_loss[step]} vs {resumed_loss[step]}")


def test_resume_does_not_reset_lr_schedule(tmp_path: Path):
    full = _run(tmp_path, tmp_path / "lr_full", steps=8)
    _run(tmp_path, tmp_path / "lr_split", steps=8, max_steps=4)
    resumed = _run(tmp_path, tmp_path / "lr_split", steps=8, resume="auto")

    warmup = max(3, 8 // 50)
    for step in (4, 5, 6, 7):
        expect = cosine_lr(step, 8, 3e-4, warmup)
        # history 里的 lr 保留 8 位小数，用 1e-4 相对误差对齐即可
        assert resumed.history[step]["lr"] == pytest.approx(expect, rel=1e-4)
        assert full.history[step]["lr"] == pytest.approx(expect, rel=1e-4)
    # 半步处 lr 已过峰值，不是重新 warmup 的小值
    assert resumed.history[4]["lr"] < resumed.history[3]["lr"]


def test_resume_restores_data_cursor(tmp_path: Path):
    out = tmp_path / "cursor"
    _run(tmp_path, out, steps=8, max_steps=3)
    payload = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    cursor = payload["data_cursor"]
    assert cursor == {"epoch": 0, "pos": 3}

    resumed = _run(tmp_path, out, steps=8, resume=str(out / "last.pt"))
    # 续训读的第一批必须紧跟游标：步数从 3 继续，游标只增不减
    assert resumed.cursor["pos"] >= cursor["pos"]
    assert [r["step"] for r in resumed.history] == list(range(1, 9))


# ---- 3. checkpoint 保留策略 --------------------------------------------
def test_only_best_and_last_checkpoints_are_kept(tmp_path: Path):
    out = tmp_path / "retain"
    _run(tmp_path, out, steps=4)
    names = {p.name for p in out.iterdir() if p.is_file()}
    assert "model.pt" in names and "last.pt" in names
    # 没有 step_*.pt / 中间快照
    assert not [n for n in names if n.startswith("step_")]
    assert not [n for n in names if n.endswith(".pt.tmp")]
    # 4 步 × 3.4M 级别的中间文件不该存在：目录里只有成品 + 日志 + 环境指纹
    assert names <= {"model.pt", "last.pt", "best.pt", "train_log.json", "env.json"}


def test_env_json_captures_git_and_runtime(tmp_path: Path):
    out = tmp_path / "env"
    _run(tmp_path, out, steps=2)
    env = json.loads((out / "env.json").read_text(encoding="utf-8"))
    for key in ("git", "torch", "job_id", "world_size", "plan"):
        assert key in env
    assert env["world_size"] == 1


# ---- 4. 错误路径 -------------------------------------------------------
def test_missing_resume_checkpoint_exits(tmp_path: Path):
    trainer = DemoTrainer(_cfg(tmp_path, tmp_path / "missing", steps=2,
                               resume=str(tmp_path / "nope.pt")))
    with pytest.raises(SystemExit) as exc:
        trainer.train()
    assert "checkpoint" in str(exc.value)


def test_dist_env_parses_torchrun_vars(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert dist_env() == (2, 4, 1)

    for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    assert dist_env() == (0, 1, 0)


def test_single_card_path_stays_single(monkeypatch):
    for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    info = init_distributed(torch, None)
    assert isinstance(info, DistInfo)
    assert info.enabled is False and info.world_size == 1


def test_multi_card_without_dist_support_exits_loudly(monkeypatch):
    """多卡不可用必须报错退出——不许静默退回单卡再声称「多卡跑过」。"""
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.distributed, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        init_distributed(torch, None)
    message = str(exc.value)
    assert "不允许静默退回单卡" in message
    assert "WORLD_SIZE=8" in message


def test_no_resume_flag_means_fresh_start(tmp_path: Path):
    trainer = _run(tmp_path, tmp_path / "fresh", steps=2)
    assert trainer.history[0]["step"] == 1
    payload = torch.load(tmp_path / "fresh" / "last.pt", map_location="cpu",
                         weights_only=False)
    assert payload["step"] == 2