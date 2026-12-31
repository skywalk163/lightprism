# LightPrism ENLighten 低秩+稀疏压缩离线探测（T-1776，2026-12）

- 任务：T-1776（ENLighten 低秩+稀疏压缩离线探测）
- 仓库 / 基线：`lightprism` / `main`（2026-12-31，HEAD `0b7e343`）
- 交付物：`scripts/probe_lowrank_sparse.py`、`tests/test_lowrank_sparse_artifact.py`、本报告、`reports/enlighten_lowrank_sparse_2026-12.json`
- 运行环境：Windows 10 / CPython 3.13（默认解释器无 torch、无 CUDA GPU）
- 结论先行：**`decision = no-go`（`evaluation.status = not_run`，未测；不是压缩本身失败）。**
  本机未找到 MIX2 best 300M checkpoint（期望 sha256 `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`），无 GPU/C500，因此**未测 val_loss 与 G2**，不编造任何质量数字；按预注册门槛“四项实测全部通过才 go”，未测只能记 no-go。

---

## 1. 方法与边界

- **压缩对象**：只对 `blocks.*.attn.qkv.weight`、`blocks.*.attn.proj.weight`、`blocks.*.ffn.w1/w2/w3.weight` 这些 2D 线性权重做离线近似，不改 embedding/RMSNorm/checkpoint 格式/训练主干。
- **低秩**：对权重做 SVD 截断低秩近似（`torch.linalg.svd`），按 `rank_ratio ∈ {0.75, 0.5, 0.25}` 扫描；参数存储按因子 `r*(in+out)` 估算。
- **稀疏**：在低秩重建后的稠密权重上按幅度剪枝 `sparsity ∈ {0, 0.30, 0.50}`（绝对值最小元素置 0）；该稀疏不减少低秩因子参数量（保守口径，只额外报告 nnz）。
- **不写回原 checkpoint**：完整 torch 路径只把压缩后的 `state_dict` 写入临时目录 `compressed.pt` 做评估，原文件只读、校验 sha256；不训练、不做 QAT/重训、不改默认推理/CLI、不改 eval 题面/expect/checker/G2 阈值、不改 TokenSpace。
- **纯标准库自检函数**：`truncate_low_rank`（对称 Jacobi 特征分解的确定性 SVD 截断）、`apply_magnitude_sparsity`（稳定排序）、`compress_weight`、`estimate_linear_storage` 均不依赖 torch，可在本机小张量上验证确定性。

## 2. 预注册门槛（来自任务卡）

| 门槛 | 阈值 |
|---|---:|
| L0 `counts_toward` | ≥ 59/60 |
| L1 `semantic_ok` | ≥ 21/60（相对 MIX2 22/60 最多掉 1 题） |
| val_loss 相对增幅 | ≤ 5% |
| 参数或估算显存降幅 | ≥ 30% |
| 判定 | 四项全部有实测数字且通过才 `go`，否则 `no-go` |

## 3. 实际探测结果

### 3.1 Checkpoint / 环境预检

| 项 | 结果 |
|---|---|
| 期望 checkpoint | `/home/lightprism/exp_work/out/MIX2/best.pt`（或 `/model.pt`、本地候选），sha256 `f0acb520…` |
| 查找结果 | **未找到**（`base_checkpoint.found=false`，`sha_match=false`） |
| torch | 默认 Python 无 torch（`torch_import_error: ModuleNotFoundError`）；CPU torch venv 存在但无 checkpoint/GPU |
| CUDA | 不可用（`cuda_available=false`） |
| 探测执行 | **`evaluation.status = "not_run"`**；val_loss / G2 L0/L1 全部为 `null`，无扫描条目 |

### 3.2 小张量方法自检（纯标准库，已实跑）

| 项 | 结果 |
|---|---|
| 小张量 SVD rank=2 截断（diag(3,2,1)） | 最大绝对误差 **0.0** |
| 3×3 一般矩阵 rank=2 两次结果一致性 | `deterministic = true` |
| 幅度稀疏 `4 元素、sparsity=0.5` | 置零 **2** 个（符合期望 2） |
| 128×128 线性层 rank_ratio=0.25 | 稠密 16,384 → 因子 8,192 参数，降幅 **50.0%** |
| 128×128 线性层 rank_ratio=1.0（稠密基线） | 降幅 0.0%（不出现负降幅） |

自检只证明工具函数确定性与参数估算正确，**不代表 MIX2 压缩后的质量**。

### 3.3 扫描表

本次实际 `scan_results = []`（未加载到 checkpoint）。待 C500/有 checkpoint 环境执行时，脚本会按 `rank_ratio ∈ {0.75,0.5,0.25}` × `sparsity ∈ {0,0.30,0.50}` 扫描，逐条输出：压缩层数、稠密/存储参数量、参数降幅、val_loss 相对增幅、G2 计数与每条 `go/no-go`；其中 G2 需在 C500 用全量驱动补测（脚本对未测 G2 保持 `null`，不伪造）。

## 4. 判定与阶段二接入边界

- **判定：`no-go`（未测）**。理由：缺 MIX2 best checkpoint 与 GPU，未产生任何可对照门槛的实测数字；按预注册规则不能写 `go`。
- **若要转为 go，需在可访问 C500 + MIX2 best（sha `f0acb520…`）的环境补做**：
  1. 校验 checkpoint sha256 后运行 `python scripts/probe_lowrank_sparse.py --ckpt <MIX2 best.pt> --val-text <held-out> --out reports/enlighten_lowrank_sparse_2026-12.json`；
  2. 对候选组合在 G2 L0 60 + L1 60 上跑全量评测并回填 `G2` 计数（不得用 `check_pass` 当语义通过）；
  3. 确认四项门槛全部满足后才可标记 `go`，并另行预注册阶段二训练期约束卡。
- **明确不做**：不做训练期 QAT/重训、不改默认模型/推理路径/checkpoint 格式、不改 eval 题面/expect/checker/G2 阈值、不改 TokenSpace、不碰光学硬件、不提交模型/大文件/密钥。
- 报告与 JSON 一致：`reports/enlighten_lowrank_sparse_2026-12.json` 中 `decision="no-go"`、`evaluation.status="not_run"`、`G2` 全 `null`。

## 5. 复现

```bash
python scripts/probe_lowrank_sparse.py --selftest
python scripts/probe_lowrank_sparse.py --out reports/enlighten_lowrank_sparse_2026-12.json
python -m pytest -q tests/test_lowrank_sparse_artifact.py
```

> AI生成
