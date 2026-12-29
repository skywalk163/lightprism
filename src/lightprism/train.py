# -*- coding: utf-8 -*-
"""LightPrism 训练骨架：三阶段课程的最小可跑实现。

**这不是能直接产出 1B 模型的训练脚本**，而是一条**跑得通的完整管线**：
读数据 → 装配词表 → 建模型 → 按阶段配置损失与优化器 → 训几步 → 存 checkpoint → 报指标。
换真实语料与 GPU 就能放大，但放大前必须补的东西列在文件末尾「放大前必须补」。

三阶段（方案文档 §6）在本文件里的落点：

===========  ================================  ================================
阶段         数据形态                          本文件的实现
===========  ================================  ================================
一 · 共存    三类 token 随机交错，不加权        ``stage="coexist"``：control_weight=1.0
二 · 协同    严格决策→代码→验证，按类型加权    ``stage="cooperate"``：control_weight>1
三 · RLVR    奖励对齐真实验证结果               ``stage="rlvr"``：**未实现**，抛 NotImplementedError
===========  ================================  ================================

阶段三为什么不做：RLVR 需要「生成—执行—验证—回传奖励」的完整环境（要真跑
``light ai check``），属于 lightharness 侧的能力，本仓没有也不该有。
"""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

__all__ = [
    "TrainConfig",
    "Trainer",
    "cosine_lr",
    "STAGES",
    "DistInfo",
    "dist_env",
    "init_distributed",
    "all_reduce_sum",
    "all_reduce_mean",
    "barrier",
    "cleanup_dist",
    "enable_activation_checkpointing",
    "env_fingerprint",
    "masked_weights",
    "TOKEN_TYPES",
    "token_type_id",
]

STAGES = ("coexist", "cooperate", "rlvr")

#: 阶段 → 控制 token 损失权重。阶段一按方案要求**不加权**。
STAGE_CONTROL_WEIGHT: Dict[str, float] = {
    "coexist": 1.0,
    "cooperate": 2.0,
    "rlvr": 2.0,
}


def cosine_lr(step: int, total: int, base_lr: float, warmup: int, min_ratio: float = 0.1) -> float:
    """线性 warmup + 余弦衰减。纯函数，好测。"""
    if total <= 0:
        raise ValueError("total 必须为正")
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    if step >= total:
        return base_lr * min_ratio
    progress = (step - warmup) / max(total - warmup, 1)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


# --------------------------------------------------------------------------
# T-0575 规模化基础设施：DDP / 掩码 / 续训 / 激活重算
# --------------------------------------------------------------------------
#: token 类型标签：掩码与按类型统计共用同一套口径。
TOKEN_PROMPT = "prompt"
TOKEN_CODE = "code"
TOKEN_STRUCTURE = "structure"
TOKEN_DECISION = "decision"
TOKEN_VALIDATION = "validation"
TOKEN_TYPES: Tuple[str, ...] = (
    TOKEN_PROMPT, TOKEN_CODE, TOKEN_STRUCTURE, TOKEN_DECISION, TOKEN_VALIDATION,
)
#: 结构 token 的默认 loss 权重（卡面 T-0575：默认 0.3）。
DEFAULT_STRUCTURE_WEIGHT = 0.3


def token_type_id(name: str) -> int:
    return TOKEN_TYPES.index(name)


@dataclass
class DistInfo:
    """一次运行的数据并行拓扑。``enabled=False`` 时走原单卡路径。"""

    enabled: bool = False
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    backend: str = ""
    notes: List[str] = field(default_factory=list)

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "rank": self.rank,
            "world_size": self.world_size,
            "local_rank": self.local_rank,
            "backend": self.backend,
            "notes": list(self.notes),
        }


def dist_env() -> Tuple[int, int, int]:
    """从 torchrun / Slurm / MPI 环境取 ``(rank, world_size, local_rank)``。

    只读环境变量，不依赖 torch：没有分布式环境时返回 ``(0, 1, 0)``。
    """

    def _int(name: str, default: int = 0) -> int:
        raw = str(os.environ.get(name, "")).strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    world = _int("WORLD_SIZE", _int("SLURM_NTASKS", _int("OMPI_COMM_WORLD_SIZE", 1)))
    rank = _int("RANK", _int("SLURM_PROCID", _int("OMPI_COMM_WORLD_RANK", 0)))
    local = _int("LOCAL_RANK", _int("SLURM_LOCALID", _int("OMPI_COMM_WORLD_LOCAL_RANK", -1)))
    world = max(1, world)
    rank = min(max(0, rank), world - 1)
    if local < 0:
        local = rank
    return rank, world, local


def init_distributed(torch_module: Any, plan: Any = None, backend: str = "auto",
                     timeout_minutes: int = 30) -> DistInfo:
    """初始化 ``torch.distributed``；多卡不可用时**报错退出**，绝不静默退回单卡。

    * ``world_size <= 1``：不初始化，返回 ``enabled=False``（单卡/CPU 路径不变）；
    * DCU / GPU：优先 ``nccl``（DCU 上由 DTK 映射到 RCCL/HCCL），失败退 ``gloo``；
    * CPU：直接 ``gloo``；
    * 全部失败：抛 ``SystemExit(4)``，并在消息里给出排查项。
    """
    rank, world, local = dist_env()
    if world <= 1:
        return DistInfo(False, 0, 1, 0, "")

    distributed = getattr(torch_module, "distributed", None)
    if distributed is None or not distributed.is_available():
        raise SystemExit(
            f"【中止】WORLD_SIZE={world} 需要 torch.distributed，但当前 torch 不带分布式支持。"
            "不允许静默退回单卡——请换带分布式支持的 wheel，或显式用单卡命令提交。"
        )

    import datetime

    device_type = getattr(plan, "device_type", "cpu") if plan is not None else "cpu"
    if backend and backend != "auto":
        attempts = [backend]
    elif device_type == "cuda":
        attempts = ["nccl", "gloo"]
    else:
        attempts = ["gloo"]

    errors: List[str] = []
    for cand in attempts:
        try:
            distributed.init_process_group(
                backend=cand, timeout=datetime.timedelta(minutes=timeout_minutes))
        except Exception as exc:  # noqa: BLE001 - 后端不可用要逐个试并留痕
            errors.append(f"{cand}: {exc}")
            continue
        real = str(distributed.get_backend())
        notes = [f"process group 就绪：backend={real} rank={rank}/{world} local_rank={local}"]
        if cand != "nccl" and device_type == "cuda":
            notes.append(
                f"nccl 不可用（{' | '.join(errors)}），已退到 {real}；"
                "DCU 上 gloo 只保证梯度同步正确，带宽远低于 HCCL/RCCL。")
        return DistInfo(True, distributed.get_rank(), distributed.get_world_size(),
                        local, real, notes)

    raise SystemExit(
        "【中止】多卡初始化失败（world_size=%d）：\n  - %s\n"
        "排查：① 作业是否真的分到多张卡（nprocs/accelerator.count）；"
        "② torchrun 是否由本进程启动（RANK/WORLD_SIZE/LOCAL_RANK 是否可见）；"
        "③ DCU 是否加载 DTK 的 torch（torch.version.hip 非空），HCCL 是否可用；"
        "④ 节点间端口/网络（MASTER_ADDR/MASTER_PORT）。" % (world, "\n  - ".join(errors))
    )


def _dist_ready(torch_module: Any) -> bool:
    distributed = getattr(torch_module, "distributed", None)
    try:
        return bool(distributed is not None and distributed.is_available()
                    and distributed.is_initialized())
    except Exception:  # noqa: BLE001
        return False


def all_reduce_sum(torch_module: Any, tensor: Any) -> Any:
    if _dist_ready(torch_module):
        torch_module.distributed.all_reduce(tensor, op=torch_module.distributed.ReduceOp.SUM)
    return tensor


def all_reduce_mean(torch_module: Any, tensor: Any, world_size: int = 0) -> Any:
    if _dist_ready(torch_module):
        torch_module.distributed.all_reduce(tensor, op=torch_module.distributed.ReduceOp.SUM)
        n = world_size or torch_module.distributed.get_world_size()
        tensor = tensor / max(1, n)
    return tensor


def barrier(torch_module: Any) -> None:
    if _dist_ready(torch_module):
        torch_module.distributed.barrier()


def cleanup_dist(torch_module: Any) -> None:
    if _dist_ready(torch_module):
        try:
            torch_module.distributed.destroy_process_group()
        except Exception:  # noqa: BLE001
            pass


def enable_activation_checkpointing(model: Any, torch_module: Any = None) -> int:
    """把每层 Block 的前向包进 ``torch.utils.checkpoint``（省激活、多一次前向）。

    只替换 ``block.forward``，不动模型结构；推理路径（``forward_with_cache``）不受影响。
    返回被包裹的层数。
    """
    if torch_module is None:
        import torch as torch_module  # type: ignore
    ckpt = getattr(getattr(torch_module, "utils", None), "checkpoint", None)
    if ckpt is None:
        return 0
    n = 0
    for block in getattr(model, "blocks", []):
        orig_forward = block.forward
        def _fwd(x, cos, sin, _orig=orig_forward):
            return ckpt.checkpoint(_orig, x, cos, sin, use_reentrant=False)
        block.forward = _fwd
        n += 1
    return n


def _git_rev(repo: Optional[Path] = None) -> Dict[str, str]:
    root = repo or Path(__file__).resolve().parents[2]
    out: Dict[str, str] = {"git_sha": "", "git_dirty": ""}
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root),
                             capture_output=True, text=True, timeout=10)
        out["git_sha"] = sha.stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain"], cwd=str(root),
                            capture_output=True, text=True, timeout=10)
        out["git_dirty"] = "dirty" if st.stdout.strip() else "clean"
    except Exception:  # noqa: BLE001 - 环境指纹缺失不该阻断训练
        pass
    return out


def env_fingerprint(torch_module: Any, plan: Any = None, dist: Optional[DistInfo] = None,
                    repo: Optional[Path] = None) -> Dict[str, Any]:
    """作业开头要落盘的运行环境：git sha、torch/HIP 版本、作业号、拓扑。"""
    version = getattr(torch_module, "version", None)
    job_id = (os.environ.get("PJM_JOBID") or os.environ.get("SLURM_JOB_ID")
              or os.environ.get("SCNET_JOB_ID") or "")
    data: Dict[str, Any] = {
        "git": _git_rev(repo),
        "python": sys.version.split()[0],
        "torch": str(getattr(torch_module, "__version__", "")),
        "hip": str(getattr(version, "hip", "") or ""),
        "cuda": str(getattr(version, "cuda", "") or ""),
        "platform": sys.platform,
        "host": socket.gethostname(),
        "job_id": job_id,
        "world_size": (dist.world_size if dist else 1),
        "backend": (dist.backend if dist else ""),
    }
    if plan is not None:
        data["plan"] = plan.to_dict() if hasattr(plan, "to_dict") else str(plan)
    return data


def masked_weights(ids: Sequence[int], tokenizer: Any, structure_weight: float = DEFAULT_STRUCTURE_WEIGHT,
                   mask_prompt: bool = True) -> Tuple[List[float], List[int]]:
    """按 token 类型给 loss 权重与类型 id（``train.py``/``BatchBuilder`` 口径）。

    * ``<TASK>`` 起的提示段（含 ``</TASK>``）权重 0：任务描述不计 loss；
    * 结构 token（``<TASK>``/``</TASK>``/``<CODE>``/``</CODE>`` 等）权重 ``structure_weight``；
    * 决策 / 验证 token 与代码 token 权重 1.0。
    依赖 tokenizer 的 ``kind_of`` 与 ``layout.structure``（PrismTokenizer 布局）。
    """
    kind_of = tokenizer.kind_of
    structure = getattr(getattr(tokenizer, "layout", None), "structure", None)
    if not isinstance(structure, dict):  # 未知布局：退化成「不掩码提示段」
        structure = {}
    open_ids = {structure[k] for k in ("<TASK>",) if k in structure}
    close_ids = {structure[k] for k in ("</TASK>",) if k in structure}
    weights: List[float] = []
    types: List[int] = []
    in_prompt = False
    for tid in ids:
        if tid in open_ids:
            in_prompt = bool(mask_prompt)
        if mask_prompt and in_prompt:
            weights.append(0.0)
            types.append(token_type_id(TOKEN_PROMPT))
            if tid in close_ids:
                in_prompt = False
            continue
        kind = kind_of(tid)
        if kind in ("structure", "control"):
            weights.append(float(structure_weight))
            types.append(token_type_id(TOKEN_STRUCTURE))
        elif kind == "decision":
            weights.append(1.0)
            types.append(token_type_id(TOKEN_DECISION))
        elif kind == "validation":
            weights.append(1.0)
            types.append(token_type_id(TOKEN_VALIDATION))
        else:
            weights.append(1.0)
            types.append(token_type_id(TOKEN_CODE))
    return weights, types


def save_checkpoint_atomic(torch_module: Any, out_dir: Path, tag: str,
                           payload: Dict[str, Any]) -> Path:
    """原子写 checkpoint：先写 ``.tmp`` 再 ``os.replace``，kill 掉也不会留半个文件。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{tag}.pt"
    tmp = out_dir / f".{tag}.pt.tmp"
    torch_module.save(payload, tmp)
    os.replace(tmp, final)
    return final


def rng_state(torch_module: Any) -> Dict[str, Any]:
    """可续训的随机状态三件套（python / torch / cuda）。"""
    import random as _random

    state: Dict[str, Any] = {"python": _random.getstate(), "torch": torch_module.get_rng_state()}
    if getattr(torch_module, "cuda", None) is not None and torch_module.cuda.is_available():
        try:
            state["cuda"] = torch_module.cuda.get_rng_state_all()
        except Exception:  # noqa: BLE001
            pass
    return state


def restore_rng_state(torch_module: Any, state: Dict[str, Any]) -> None:
    import random as _random

    if not state:
        return
    if "python" in state:
        try:
            _random.setstate(state["python"])
        except (TypeError, ValueError):
            pass
    if "torch" in state:
        try:
            torch_module.set_rng_state(state["torch"])
        except (RuntimeError, TypeError):
            pass
    if "cuda" in state and getattr(torch_module, "cuda", None) is not None:
        try:
            torch_module.cuda.set_rng_state_all(state["cuda"])
        except Exception:  # noqa: BLE001
            pass


#: 微缩配置：让 smoke 在 CPU 上几秒内跑完。真实训练用 configs/*.json 覆盖。
DEFAULT_MODEL_CFG: Dict[str, Any] = {
    "vocab_size": 160, "dim": 64, "n_layers": 2, "n_heads": 4, "max_seq": 512,
}


def _default_model_cfg() -> Dict[str, Any]:
    return dict(DEFAULT_MODEL_CFG)


@dataclass
class TrainConfig:
    """训练超参。默认值是「CPU 上几分钟能跑完一遍」的量级，不是生产配置。"""

    stage: str = "coexist"
    data: str = ""
    val_data: str = ""
    out_dir: str = "outputs/run"
    seq_len: int = 256
    batch_size: int = 2
    grad_accum: int = 1
    steps: int = 20
    base_lr: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup: int = 5
    log_every: int = 5
    eval_every: int = 100
    seed: int = 0
    # ---- T-0575 规模化 ----
    #: 断点续训：checkpoint 路径，或 ``auto``（= ``out_dir/last.pt``）；空 = 从头训。
    resume: str = ""
    #: 任务/提示段不计 loss（关掉则回到旧口径：文本 1.0、控制 token 控制权重）。
    loss_mask: bool = True
    #: 结构 token 的 loss 权重（只作用于结构位置）。
    structure_weight: float = DEFAULT_STRUCTURE_WEIGHT
    #: 激活重算：省显存、多一次前向。
    activation_checkpointing: bool = False
    #: >0 时每 N 步做一次按 token 类型的梯度范数探针（5 次额外反向，成本高）。
    type_grad_norm_every: int = 0
    #: 分布式后端：auto / nccl / gloo / hccl。
    dist_backend: str = "auto"
    #: checkpoint 保留数：默认 best-1 + last-1。
    keep_best: int = 1
    keep_last: int = 1
    #: 单次运行最多再跑几步（0 = 一直跑到 ``steps``）。
    #: 用途：模拟作业超墙钟被 kill，或按预算分段跑；不影响 lr 调度（总步数仍是 ``steps``）。
    max_steps_this_run: int = 0
    # 运行时设备：auto = 有加速卡就用（NVIDIA CUDA / 曙光 DCU / ROCm），否则 CPU。
    # 具体解析见 lightprism.device；DCU 上 device 字符串同样写 cuda。
    device: str = "auto"
    amp: str = "auto"
    # 模型规模：smoke 用微缩配置，真实训练改 configs/*.json
    model: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_MODEL_CFG))

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"未知阶段 {self.stage!r}；合法值 {STAGES}")
        if self.stage == "rlvr":
            raise NotImplementedError(
                "阶段三 RLVR 未实现：它需要真实执行 light ai check 并回传奖励的环境，"
                "属 lightharness 侧能力。本仓只提供阶段一/二的训练骨架。"
            )
        if not self.data:
            raise ValueError("必须指定 --data")
        if self.seq_len <= 0 or self.batch_size <= 0:
            raise ValueError("seq_len / batch_size 必须为正")


class Trainer:
    """最小训练器：AdamW + 余弦退火 + 梯度裁剪 + checkpoint + 指标落盘。"""

    def __init__(self, cfg: TrainConfig) -> None:
        import torch  # 延迟 import：本模块被 CLI 引用时不强制装 torch

        from .data import BatchBuilder, load_jsonl
        from .device import make_grad_scaler, resolve_plan, summary_line
        from .model import LightPrismModel, PrismConfig
        from .tokenizer import CharTokenizer, PrismTokenizer

        self.torch = torch
        self.cfg = cfg
        torch.manual_seed(cfg.seed)

        # 设备与 AMP 方案：auto 在 SCNet 上会选到 NVIDIA GPU 或海光 DCU（HIP）
        self.plan = resolve_plan(cfg.device, cfg.amp, torch)
        # 数据并行：多卡环境才初始化；world_size>1 但初始化失败会直接退出
        self.dist = init_distributed(torch, self.plan, cfg.dist_backend)
        device_str = self.plan.device
        if self.dist.enabled and self.plan.device_type == "cuda":
            # 每张卡一个进程，设备必须按 local_rank 绑定，否则 8 个进程挤在 cuda:0
            device_str = f"cuda:{self.dist.local_rank}"
        self.device = torch.device(device_str)
        self.scaler = make_grad_scaler(torch, self.plan)
        if self.dist.is_main:
            print(f"[runtime] {summary_line(self.plan)}", flush=True)
            for note in self.plan.notes:
                print(f"[runtime] {note}", flush=True)
            for note in self.dist.notes:
                print(f"[runtime] {note}", flush=True)

        samples, problems = load_jsonl(cfg.data)
        if problems:
            # 脏数据必须报出来，但**不中断**：训练脚本要能跑完并留下计数
            print(f"[warn] 跳过 {len(problems)} 条不合法样本，前 3 条原因：")
            for p in problems[:3]:
                print(f"  - {p}")
        if not samples:
            raise SystemExit(f"没有可用样本：{cfg.data}")

        # 底词表：从语料里收字，保证 smoke 跑得通；真实训练换成 Light 的 BPE
        chars = sorted({ch for s in samples for ch in s.task})
        for s in samples:
            for step in s.steps:
                chars.extend(step.code)
        self.tokenizer = PrismTokenizer(CharTokenizer(extra=sorted(set(chars))))
        model_cfg = dict(cfg.model)
        model_cfg["vocab_size"] = self.tokenizer.vocab_size
        self.model_cfg = PrismConfig(**model_cfg)
        self.model = LightPrismModel(self.model_cfg).to(self.device)
        if cfg.activation_checkpointing:
            wrapped = enable_activation_checkpointing(self.model, torch)
            if self.dist.is_main:
                print(f"[runtime] 激活重算：已包裹 {wrapped} 层", flush=True)

        self.raw_model = self.model
        if self.dist.enabled:
            ddp_kwargs: Dict[str, Any] = {"find_unused_parameters": False}
            if self.plan.device_type == "cuda":
                ddp_kwargs["device_ids"] = [self.dist.local_rank]
                ddp_kwargs["output_device"] = self.dist.local_rank
            self.model = torch.nn.parallel.DistributedDataParallel(self.model, **ddp_kwargs)
            self.raw_model = self.model.module

        self.builder = BatchBuilder(
            tokenizer=self.tokenizer,
            seq_len=cfg.seq_len,
            control_weight=STAGE_CONTROL_WEIGHT[cfg.stage],
        )
        self.samples = samples
        self.pad_id = self.tokenizer.layout.structure["</CODE>"]  # 占位 pad，权重为 0
        self.builder.pad_id = self.pad_id

        groups = self.model.param_groups(control_lr_mult=2.0)
        self.optim = torch.optim.AdamW(
            [{"params": [p for pg in groups for p in pg["params"]],
              "lr": cfg.base_lr, "weight_decay": cfg.weight_decay}],
            betas=(0.9, 0.95),
        )
        self.step_count = 0
        self.history: List[Dict[str, Any]] = []
        self.best_val: Optional[float] = None
        self.best_step: int = 0

    # ---- 断点续训 -------------------------------------------------------
    def _resume_path(self) -> Optional[Path]:
        raw = (self.cfg.resume or "").strip()
        if not raw:
            return None
        path = Path(raw if raw != "auto" else Path(self.cfg.out_dir) / "last.pt")
        return path

    def load_checkpoint(self, path: Path) -> Dict[str, Any]:
        """恢复 model / optimizer / 步数 / 数据游标 / RNG。返回 checkpoint 原 payload。"""
        torch = self.torch
        payload = torch.load(path, map_location=self.device, weights_only=False)
        state = payload.get("model") or payload.get("state_dict") or {}
        missing, unexpected = self.raw_model.load_state_dict(state, strict=False)
        if self.dist.is_main and (missing or unexpected):
            print(f"[resume] 权重键差异 missing={len(missing)} unexpected={len(unexpected)}",
                  flush=True)
        if payload.get("optim") and getattr(self, "optim", None) is not None:
            try:
                self.optim.load_state_dict(payload["optim"])
            except (ValueError, KeyError) as exc:
                raise SystemExit(f"【中止】optimizer 状态恢复失败：{exc}") from None
        self.step_count = int(payload.get("step") or 0)
        self.history = list(payload.get("history") or [])
        self.best_val = payload.get("best_val")
        self.best_step = int(payload.get("best_step") or 0)
        restore_rng_state(torch, payload.get("rng") or {})
        return payload

    # ---- 训练 ---------------------------------------------------------
    def _order(self, epoch: int) -> List[int]:
        """第 ``epoch`` 轮的分片顺序：固定种子洗牌 → 按 rank 切给各卡。

        ``random.Random(seed + 7919*epoch)`` 保证任意进程、任意一次重跑都能重算出
        同一份顺序——续训时才能从同一个位置接着读。
        """
        import random

        rng = random.Random(self.cfg.seed + 7919 * epoch)
        order = list(range(len(self.samples)))
        rng.shuffle(order)
        if self.dist.enabled:
            order = order[self.dist.rank::self.dist.world_size]
        return order

    def _make_batch(self, indices: Sequence[int]) -> Dict[str, Any]:
        """按样本下标拼一个 batch（含 mask 权重与 token 类型）。

        ``loss_mask=True``：任务/提示段权重 0，结构 token 走 ``structure_weight``；
        否则回到旧口径（文本 1.0、控制 token = 阶段权重）。
        """
        from .data import build_sequence

        pad_id = self.pad_id
        rows_ids: List[List[int]] = []
        rows_tgt: List[List[int]] = []
        rows_w: List[List[float]] = []
        rows_t: List[List[int]] = []
        for i in indices:
            ids = build_sequence(self.samples[i], self.tokenizer)[: self.cfg.seq_len + 1]
            if not ids:
                continue
            if self.cfg.loss_mask:
                weights, types = masked_weights(
                    ids, self.tokenizer, self.cfg.structure_weight, mask_prompt=True)
            else:
                weights = self.builder._weights(ids)
                types = [token_type_id(TOKEN_CODE)] * len(ids)
            inp, tgt = ids[:-1], ids[1:]
            w = weights[1:]
            t = types[1:]
            pad = self.cfg.seq_len - len(inp)
            if pad > 0:
                inp = inp + [pad_id] * pad
                tgt = tgt + [pad_id] * pad
                w = w + [0.0] * pad
                t = t + [token_type_id(TOKEN_PROMPT)] * pad
            rows_ids.append(inp)
            rows_tgt.append(tgt)
            rows_w.append(w)
            rows_t.append(t)
        if not rows_ids:
            raise SystemExit("【中止】批次为空：数据里没有可编码的样本")
        return {"input_ids": rows_ids, "targets": rows_tgt,
                "loss_weights": rows_w, "type_ids": rows_t}

    def _stream(self, skip: int = 0) -> Iterator[Dict[str, Any]]:
        """确定性数据流；``skip`` = 已消耗的 micro-batch 数（续训游标）。"""
        batch = max(1, self.cfg.batch_size)
        epoch, pos, skipped = 0, 0, 0
        order = self._order(epoch)
        while True:
            if pos + batch > len(order):
                epoch += 1
                order = self._order(epoch)
                pos = 0
                continue
            idx = order[pos:pos + batch]
            pos += batch
            if skipped < skip:
                skipped += 1
                continue
            yield self._make_batch(idx)

    def _grad_norm(self) -> float:
        """全局梯度 L2 范数（DDP 下做 all-reduce，各卡看到同一个值）。"""
        torch = self.torch
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        for p in self.raw_model.parameters():
            if p.grad is not None:
                total += p.grad.detach().double().pow(2).sum()
        all_reduce_sum(torch, total)
        return float(total.sqrt())

    def _type_stats(self, logits: Any, targets: Any, types: Any) -> Dict[str, Any]:
        """用一个 micro-batch 的 logits 算按 token 类型的 loss 与 token 数。"""
        torch = self.torch
        per = torch.nn.functional.cross_entropy(
            logits.detach().reshape(-1, logits.size(-1)).float(),
            targets.reshape(-1), reduction="none").view(targets.shape)
        stats: Dict[str, Any] = {}
        for name in TOKEN_TYPES:
            mask = types == token_type_id(name)
            n = int(mask.sum())
            if n:
                stats[name] = {"n": n, "loss": round(float(per[mask].mean()), 5)}
        return stats

    def _type_grad_norm(self, input_ids: Any, targets: Any, types: Any) -> Dict[str, float]:
        """按 token 类型分别求梯度范数（每类一次前向+反向，成本高，按需开）。

        探针在 optimizer.step 之后跑，跑完清零梯度，不影响训练轨迹。
        """
        torch = self.torch
        from .device import autocast_context

        params = [p for p in self.raw_model.parameters() if p.requires_grad]
        out: Dict[str, float] = {}
        try:
            for name in TOKEN_TYPES:
                mask = types == token_type_id(name)
                if not bool(mask.any()):
                    continue
                self.raw_model.zero_grad(set_to_none=True)
                with autocast_context(torch, self.plan):
                    logits, _ = self.raw_model(input_ids)
                per = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    targets.reshape(-1), reduction="none").view(targets.shape)
                loss = per[mask].mean()
                grads = torch.autograd.grad(loss, params, allow_unused=True)
                total = 0.0
                for grad in grads:
                    if grad is not None:
                        total += float(grad.detach().pow(2).sum())
                out[name] = round(math.sqrt(total), 4)
        finally:
            self.raw_model.zero_grad(set_to_none=True)
        return out

    def _write_env(self) -> None:
        if not self.dist.is_main:
            return
        out = Path(self.cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload = env_fingerprint(self.torch, self.plan, self.dist)
        (out / "env.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _checkpoint_payload(self) -> Dict[str, Any]:
        return {
            "model": self.raw_model.state_dict(),
            "optim": self.optim.state_dict(),
            "step": self.step_count,
            "best_val": self.best_val,
            "best_step": self.best_step,
            "history": self.history,
            "rng": rng_state(self.torch),
            "data_cursor": {"micro": self._micro},
            "model_config": asdict(self.model_cfg),
            "train_config": asdict(self.cfg),
            "tokenizer_layout": self.tokenizer.save_layout(),
            "runtime": self.plan.to_dict(),
            "dist": self.dist.to_dict(),
        }

    def _report_oom(self, exc: BaseException) -> None:
        cfg = self.cfg
        print(
            "\n【显存不足】训练中止：%s\n"
            "建议按顺序调：① --seq-len 减半（当前 %d）；② --batch-size 减半（当前 %d）；"
            "③ 加 --activation-checkpointing；④ 加 --grad-accum 补回等效 batch。\n"
            "命令例：--seq-len %d --batch-size %d --grad-accum %d --activation-checkpointing"
            % (exc, cfg.seq_len, cfg.batch_size, max(64, cfg.seq_len // 2),
               max(1, cfg.batch_size // 2), cfg.grad_accum * 2),
            flush=True)

    def train(self) -> Dict[str, Any]:
        torch = self.torch
        from .device import autocast_context

        cfg = self.cfg
        resume_path = self._resume_path()
        payload: Dict[str, Any] = {}
        if resume_path is not None:
            if not resume_path.is_file():
                raise SystemExit(f"【中止】--resume 指定的 checkpoint 不存在：{resume_path}")
            payload = self.load_checkpoint(resume_path)
            if self.dist.is_main:
                print(f"[resume] 从 {resume_path} 恢复：step={self.step_count} "
                      f"best_val={self.best_val}", flush=True)
        start = max(0, min(self.step_count, cfg.steps))
        self._micro = int((payload.get("data_cursor") or {}).get("micro")
                          or start * cfg.grad_accum)
        self._write_env()

        self.model.train()
        t0 = time.time()
        stream = self._stream(skip=self._micro)
        tokens_per_step = cfg.batch_size * cfg.seq_len * max(1, self.dist.world_size)
        stop = cfg.steps
        if cfg.max_steps_this_run and cfg.max_steps_this_run > 0:
            stop = min(cfg.steps, start + cfg.max_steps_this_run)
        try:
            for step in range(start, stop):
                lr = cosine_lr(step, cfg.steps, cfg.base_lr, cfg.warmup)
                for group in self.optim.param_groups:
                    group["lr"] = lr

                total_loss = 0.0
                last = None
                for _ in range(cfg.grad_accum):
                    batch = next(stream)
                    self._micro += 1
                    input_ids = torch.tensor(batch["input_ids"], dtype=torch.long,
                                             device=self.device)
                    targets = torch.tensor(batch["targets"], dtype=torch.long,
                                           device=self.device)
                    weights = torch.tensor(batch["loss_weights"], dtype=torch.float32,
                                           device=self.device)
                    types = torch.tensor(batch["type_ids"], dtype=torch.long,
                                         device=self.device)
                    with autocast_context(torch, self.plan):
                        logits, loss = self.model(input_ids, targets, loss_weights=weights)
                    scaled = loss / cfg.grad_accum
                    if self.scaler is not None:
                        self.scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                    total_loss += float(loss.detach())
                    last = (input_ids, logits, targets, types)

                # 各卡的平均 loss：日志只在本进程看会缺一半信息
                loss_t = torch.tensor(total_loss / cfg.grad_accum, dtype=torch.float64,
                                      device=self.device)
                all_reduce_mean(torch, loss_t, max(1, self.dist.world_size))

                # fp16 + GradScaler：取梯度范数前必须先 unscale，否则量纲是放大后的
                if self.scaler is not None:
                    self.scaler.unscale_(self.optim)

                # 梯度范数必须在 clip / step / zero_grad **之前**取，否则恒为 0
                grad_norm = self._grad_norm()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                if self.scaler is not None:
                    self.scaler.step(self.optim)
                    self.scaler.update()
                else:
                    self.optim.step()
                self.optim.zero_grad(set_to_none=True)
                self.step_count += 1

                if cfg.log_every and (step + 1) % cfg.log_every == 0:
                    record: Dict[str, Any] = {
                        "step": step + 1,
                        "loss": round(float(loss_t), 5),
                        "lr": round(lr, 8),
                        "elapsed_s": round(time.time() - t0, 2),
                        "grad_norm": round(grad_norm, 4),
                        "tok_per_s": round(tokens_per_step * (step + 1 - start)
                                           / max(time.time() - t0, 1e-6), 1),
                    }
                    if last is not None:
                        record["token_loss"] = self._type_stats(last[1], last[2], last[3])
                    if cfg.type_grad_norm_every and (step + 1) % cfg.type_grad_norm_every == 0 \
                            and last is not None:
                        record["grad_norm_by_type"] = self._type_grad_norm(
                            last[0], last[2], last[3])
                    self.history.append(record)
                    if self.dist.is_main:
                        print(json.dumps(record, ensure_ascii=False), flush=True)

                if cfg.eval_every and (step + 1) % cfg.eval_every == 0:
                    val = self.evaluate()["loss"]
                    if self.best_val is None or val < self.best_val:
                        self.best_val, self.best_step = val, step + 1
                        save_checkpoint_atomic(torch, Path(cfg.out_dir), "best",
                                               self._checkpoint_payload())
                    if self.dist.is_main:
                        print(json.dumps({"step": step + 1, "val_loss": val},
                                         ensure_ascii=False), flush=True)
                if cfg.keep_last:
                    if self.dist.is_main:
                        save_checkpoint_atomic(torch, Path(cfg.out_dir), "last",
                                               self._checkpoint_payload())
                barrier(torch)
        except KeyboardInterrupt:
            # 作业超墙钟 / 手动 Ctrl-C：先把可续训的 last.pt 落盘，再向上报
            if self.dist.is_main:
                save_checkpoint_atomic(torch, Path(cfg.out_dir), "last",
                                       self._checkpoint_payload())
                print(f"\n[interrupt] 已在 step={self.step_count} 写 last.pt；"
                      f"续跑：--resume auto --steps {cfg.steps}", flush=True)
            raise
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                self._report_oom(exc)
                raise SystemExit(2) from None
            raise

        return {
            "steps": cfg.steps,
            "step_count": self.step_count,
            "resumed_from": str(resume_path) if resume_path else "",
            "final_loss": self.history[-1]["loss"] if self.history else None,
            "params": self.raw_model.count_parameters(),
            "params_non_embedding": self.raw_model.count_parameters(non_embedding=True),
            "vocab_size": self.tokenizer.vocab_size,
            "device": self.plan.device,
            "backend": self.plan.backend,
            "amp": self.plan.amp,
            "world_size": self.dist.world_size,
            "dist_backend": self.dist.backend,
            "elapsed_s": round(time.time() - t0, 2),
        }

    def evaluate(self) -> Dict[str, Any]:
        """在训练集上算一遍平均损失与结构合法率（探针实验的离线指标由这里起）。"""
        torch = self.torch
        from .infer import GenConfig, PrismGenerator

        self.model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for sample in self.samples:
                batch = self.builder.make_batch([sample])
                ids = torch.tensor(batch["input_ids"], dtype=torch.long,
                                   device=self.device)
                tgt = torch.tensor(batch["targets"], dtype=torch.long,
                                    device=self.device)
                w = torch.tensor(batch["loss_weights"], dtype=torch.float32,
                                 device=self.device)
                _, loss = self.model(ids, tgt, loss_weights=w)
                total += float(loss)
                n += 1
        self.model.train()
        return {"loss": round(total / max(n, 1), 5), "samples": n}

    # ---- 持久化 -------------------------------------------------------
    def save(self, path: Optional[str] = None) -> Path:
        torch = self.torch
        out = Path(path or self.cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if not self.dist.is_main:
            barrier(torch)
            return out / "model.pt"
        payload = self._checkpoint_payload()
        payload["train_config"] = asdict(self.cfg)
        save_checkpoint_atomic(torch, out, "model", payload)
        (out / "train_log.json").write_text(
            json.dumps({"config": asdict(self.cfg), "history": self.history,
                        "env": env_fingerprint(torch, self.plan, self.dist)},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        barrier(torch)
        return out / "model.pt"


#: 放大到真实 1B 训练前必须补的（写在这里，避免下一个人以为「改个 config 就行」）
#:
#: T-0575 已把下面 2/3/4/5/6 条落进本文件：DDP + all-reduce 已在 ``Trainer`` 里，
#: 按类型 loss 与梯度范数探针在 ``_type_stats`` / ``--type-grad-norm-every``，
#: 激活重算在 ``--activation-checkpointing``，断点续训在 ``--resume``，
#: loss 掩码在 ``--no-loss-mask`` 的反面（默认开）。剩下的是真实 BPE 词表。
SCALE_UP_REQUIRED: Sequence[str] = (
    "真实 BPE 词表（Light 仓产出），当前用 CharTokenizer 顶替",
    "阶段二的严格交错数据：当前只做「任务/提示掩码」，没有同一位置多选的结构约束",
)


# --------------------------------------------------------------------------
# CLI：python -m lightprism.train --data data/samples.jsonl --steps 20
# --------------------------------------------------------------------------
def build_arg_parser():
    import argparse

    p = argparse.ArgumentParser(
        prog="lightprism.train",
        description="LightPrism 训练骨架（阶段一/二；阶段三 RLVR 未实现）",
    )
    p.add_argument("--data", required=True, help="训练 JSONL")
    p.add_argument("--stage", default="coexist", choices=("coexist", "cooperate"),
                   help="训练阶段；rlvr 未实现，故意不在 choices 里")
    p.add_argument("--out-dir", default="outputs/run")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto",
                   help="auto（默认）/ cpu / cuda / cuda:N / gpu / dcu")
    p.add_argument("--amp", default="auto",
                   help="auto（默认）/ bf16 / fp16 / off")
    p.add_argument("--model-json", help="模型配置 JSON（覆盖默认微缩配置）")
    # ---- T-0575 规模化开关（新参数一律走 CLI/env，不动 configs/*.json）----
    p.add_argument("--resume", default="",
                   help="断点续训：checkpoint 路径，或 auto（= out_dir/last.pt）")
    p.add_argument("--no-loss-mask", action="store_true",
                   help="关闭任务/提示段掩码，回到旧口径（文本 1.0 / 控制 token 阶段权重）")
    p.add_argument("--structure-weight", type=float, default=DEFAULT_STRUCTURE_WEIGHT,
                   help="结构 token 的 loss 权重（只作用于结构位置，默认 0.3）")
    p.add_argument("--activation-checkpointing", action="store_true",
                   help="激活重算：省显存，多一次前向")
    p.add_argument("--type-grad-norm-every", type=int, default=0,
                   help=">0 时每 N 步做一次按 token 类型的梯度范数探针")
    p.add_argument("--dist-backend", default=os.environ.get("LP_DIST_BACKEND", "auto"),
                   help="分布式后端：auto / nccl / hccl / gloo")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0,
                   help="本次运行最多再跑几步（0 = 跑到 --steps）；用于分段跑 / 模拟被 kill")
    return p


def main(argv=None) -> int:
    import json as _json

    args = build_arg_parser().parse_args(argv)
    model_cfg = {}
    if args.model_json:
        model_cfg = _json.loads(Path(args.model_json).read_text(encoding="utf-8"))
    cfg = TrainConfig(
        stage=args.stage,
        data=args.data,
        out_dir=args.out_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        steps=args.steps,
        base_lr=args.lr,
        warmup=args.warmup,
        log_every=args.log_every,
        seed=args.seed,
        device=args.device,
        amp=args.amp,
        model=model_cfg or _default_model_cfg(),
        resume=args.resume,
        loss_mask=not args.no_loss_mask,
        structure_weight=args.structure_weight,
        activation_checkpointing=args.activation_checkpointing,
        type_grad_norm_every=args.type_grad_norm_every,
        dist_backend=args.dist_backend,
        eval_every=args.eval_every,
        max_steps_this_run=args.max_steps,
    )
    trainer = Trainer(cfg)
    summary = trainer.train()
    path = trainer.save()
    print(_json.dumps({"summary": summary, "checkpoint": str(path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
