# 训练量单变量：2000 → 8000 步，复测能力地板（SCNet）

- 任务：T-0573（依赖 T-0567 的 36 条集、T-0568 的 checker 口径、T-0569 的 B 配置）
- 日期：2026-11-30
- 平台：SCNet 华中一区【A区】，clusterId `20091`，队列 `hx1hdnormal`
- 训练作业：`1287224`（`lp-s8000-train`），DCU×1 / 16 核 / 16 GB，节点 `a02r4n02`，18:27:15 起跑，19:04:12 落盘
- 评测作业：`1287275`（`lp-s8000-eval`），同队列 DCU×1，等待 checkpoint 稳定后 19:04:38 起跑，19:06:51 出产物
- 产物：`lightprism_runs/300m_ab_s8000/train_log.json`、`reports/unconstrained_eval_s8000.json`

## 结论（先给可判定的三句）

1. **地板没有抬起来。** 8000 步在 36 条无约束任务上拿到结构合法 **13/36 = 36.11%**、语义正确 **1/36 = 2.78%**；对照 B 组（2000 步，同配置同评测集）是 17/36 = 47.22%、2/36 = 5.56%。两项都没到基线，按卡面规则判 **fail（无改善）**：结构 13 ≤ 14 且语义 1 ≤ 1。
2. **训练量不是当前限制因素。** 唯一变量只有步数（2000 → 8000，4 倍），数据、配比、`control_weight=3.0`、`decision_repeat=30`、seed 全部原样；语料/控制/决策 token 占比与 B 组逐项一致（见 §2）。更多步数换来的是更低的训练 loss 与更差的验证 loss（2.59 → 2.92），没有转成任务能力。
3. **不该继续在步数/配比上打转。** 建议下一步转数据规模（241 条决策样本、953k 语料 token）或底座规模；本卡不改任何训练代码、judge 门禁与默认值，也不宣称判据①可重跑。

## 1. 单变量控制

| 项 | B 组（2000 步，T-0569/T-0568） | 本卡（8000 步） | 是否变动 |
|---|---|---|---|
| 配置文件 | `configs/300m.json` | `configs/300m.json` | 否 |
| seed | 20261112 | 20261112 | 否 |
| seq_len / batch | 512 / 4 | 512 / 4 | 否 |
| `control_weight` | 3.0 | 3.0 | 否 |
| `decision_repeat` | 30 | 30 | 否 |
| `sft_repeat` / `err_repeat` | 2 / 5 | 2 / 5 | 否 |
| 数据 | `data/unified`（392 文件） | `data/unified`（392 文件） | 否 |
| 语料 token | 953,704 | 953,704 | 否 |
| 训练 token | 2,147,328 | 2,147,328 | 否 |
| 控制 / 决策 token 占比 | 4.33% / 2.04% | 4.33% / 2.04% | 否 |
| **训练步数** | **2000** | **8000** | **唯一变量** |
| 精度 / 设备 | `--amp off`，DCU | `--amp off`，DCU | 否 |

数据侧逐项一致，说明这次比较只有步数一个变量，符合卡面「唯一变量是步数」的要求。

## 2. 训练过程

| 指标 | 数值 |
|---|---|
| 作业号 | 1287224 |
| 起止 | 18:27:15 → 19:04:12（约 36.9 min，末步 `elapsed_s=2178.72`） |
| 步数 / 日志条数 | 8000 / 8000（逐步 history） |
| 最终训练 loss | 0.03741（step 8000） |
| 最终 val loss | **2.91828**（B 组 2000 步为 2.58563） |
| val 曲线最低点 | 约 2.42（step 2900~3500 区间），之后回升 |
| 墙钟 / 资源 | 1 h 墙钟内完成，DCU×1、16 核、16 GB |

> 说明：val loss 只作为过程记录。卡面要求不看 val loss 下结论，判定全部以 §3 的 36 条无约束评测 + 外部 checker 为准。这里恰好相反：训练 loss 一路降到 0.04、val loss 反而从 2.59 升到 2.92，属于典型过拟合信号。

作业侧记录（如实记，不回填）：
- `1287216`、`1287218` 两次 1 秒失败，原因是 DTK 的 `env.sh` 在 `set -u` 下引用未绑定的 `CMAKE_PREFIX_PATH`；改为 `set +u` + 预置该变量后 `1287224` 正常起跑。失败作业没有产出任何 checkpoint，不参与任何统计。

## 3. 36 条无约束评测（唯一判据）

评测口径与 T-0568 完全一致：`data/eval/unconstrained_tasks.json` 36 条（六类各 6 条）、`--max-new-tokens 160`、`constrain_structure=False`、外部 checker（最小 `light` 工具链）判 ok 且 stdout 与固定 `expect` 完全一致才算语义通过。空代码不送 checker，但**留在分母**；模型自吐 `<V:PASS>` 一律计 0。

| 指标 | B 组（2000 步） | 本卡（8000 步） | 变化 |
|---|---:|---:|---|
| 结构合法 | 17/36 = 47.22% | **13/36 = 36.11%** | −4 条 |
| 语义正确 | 2/36 = 5.56% | **1/36 = 2.78%** | −1 条 |
| 空代码 | 19 | **21** | +2 |
| 重复退化 | 15 | 6 | −9 |
| 生成 `<V:PASS>`（计通过 0） | 17（计 0） | 18（计 0） | +1 |
| 控制 token 密度（均值 / 单条最大） | 8.76% / 31.03% | **10.52% / 50.00%** | 均值 +1.76 pt，最大触顶 |
| 决策 token 密度（均值 / 单条最大） | 5.60% / 20.69% | 3.74% / 25.00% | 均值 −1.86 pt |
| checker 状态 | ok | ok（36 条全部走完复核流程） | — |

**密度警告（卡面要求单列）**：控制 token 密度均值 10.52% 未超 15% 阈值，但**单条最大正好 50.00%**，已达到卡面「>50% 需单列警告」的临界线；即存在整条样本一半 token 都在吐控制标记的情况。结合语义仅 1/36，这是「结构标记泛滥但没落到正确程序」的同一现象。

分类别看（通过数 / 6）：8000 步的 1 条语义通过落在文本计数/替换类，其余五类全 0；与 B 组（文本计数/替换 1、列表统计 1）相比没有类别层面的改善，属全面性失败而非某一类拖累。

## 4. 判定

卡面规则（先定后跑）：

1. pass（地板抬起）：结构 ≥ 17/36 **且** 语义 ≥ 2/36 → 本卡 13/36 与 1/36，**不满足**。
2. partial：结构 ≥ 17/36 但语义 < 2/36，或结构 15~16/36 → 本卡结构 13/36，**不满足**。
3. fail（无改善）：结构 ≤ 14/36 且语义 ≤ 1/36 → **命中**。

**判定：fail（无改善）。**

结论：把训练量从 2000 步加到 8000 步（4 倍）没有抬起能力地板；结构合法率反而下降 11.1 个百分点，语义通过从 2 条掉到 1 条。**「更多训练步数」不是当前能力上限的限制因素**，判据①在 8000 步 checkpoint 上同样不可判别，不建议再在步数或配比上继续试验。

## 5. 局限与已知问题

1. **样本量小**：n=36，单条差异（例如语义 1 vs 2）在统计上不可区分；能站得住的是「没有改善」这个方向，而不是精确的百分点。
2. **单一 seed**：只跑了 seed=20261112 一组，没有多 seed 方差；结论按卡面口径为单次对照。
3. **checker 覆盖**：非空代码段才送 checker；空代码 21 条按不通过留在分母，这是卡面规定的口径。
4. **160 token 截断**：多数样本在 160 token 处截断，属能力上限的一部分，未计为 checker 失败。
5. **控制密度触顶**：单条最大 50.00%，已在 §3 单列；密度指标只描述 token 组成，不代表语义正确。
6. **checkpoint 归档**：`lightprism_runs/300m_ab_s8000/model.pt`（1,029,511,058 B）与 `train_log.json` 按既有口径本地归档（`.gitignore`），**本地有、远端无**；本卡不改 LFS/releases。
7. **未覆盖的旧产物**：`300m_2000`、`300m_ab_a`、`300m_ab_b`、`300m_ab_a2` 一律未改动，`verify_ab_outputs.py` 检查通过。

## 6. 复现

```bash
# 训练（作业 1287224 的实际命令，节选）
set +u
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH-}"
source /public/software/compiler/dtk-26.04/env.sh
cd /work1/share/ac7sc1ejvp/lightprism
export LP_PYTHON=/public/home/skywalk/venv-lp/bin/python
export LP_PRESET=300m LP_STEPS=8000 LP_DEVICE=cuda:0 LP_AMP=off
export LP_OUT=/work1/share/ac7sc1ejvp/lp_out/s8000
export LP_EXTRA="--decision-repeat 30 --control-weight 3.0"
bash scripts/scnet_run.sh train

# 评测（作业 1287275 的实际命令，节选）
cd /work1/share/ac7sc1ejvp/lightprism
export PYTHONPATH=src:/public/home/skywalk/lp_s8000/light/src
/public/home/skywalk/venv-lp/bin/python -m lightprism.demo.eval_unconstrained \
  --ckpt /work1/share/ac7sc1ejvp/lp_out/s8000/model.pt \
  --label scnet_s8000 --out-dir /public/home/skywalk/lp_s8000/out \
  --tasks-file /public/home/skywalk/unconstrained_tasks.json \
  --max-new-tokens 160 --no-constrained-baseline \
  --light-root /public/home/skywalk/lp_s8000/light --device cuda:0 --checker-timeout 60
```

## 7. 交付清单

| 文件 | 说明 |
|---|---|
| `lightprism_runs/300m_ab_s8000/train_log.json` | 8000 步逐步日志（config / dataset / history[8000]），本地归档 |
| `lightprism_runs/300m_ab_s8000/model.pt` | 8000 步 checkpoint，本地归档（本地有、远端无） |
| `reports/unconstrained_eval_s8000.json` | SCNet 原始评测产物（36 条，checker ok） |
| `reports/训练量_SCNet_8000步.md` | 本报告 |

本卡只跑不改：`train_openi.py` 的 judge 门禁、`demo/train_demo.py` 默认值、`verify_ab_outputs.py` 均未改动。
