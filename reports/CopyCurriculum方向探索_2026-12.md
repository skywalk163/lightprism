# CopyCurriculum 方向探索：复制课程预训练 + C3 全量微调（T-1726，G2 PASS）

## 结论（先看这里）

- **找到有效方向**：先目标族聚焦训练、扩大唯一样本都**不能**让模型复制题面操作数（L1 semantic 0/60、1/60）；改为**先用 39,000 条简单复制课程安装“题面操作数→代码字面量”复制能力（COPYCUR 306 步 + COPYCUR2 306 步 = 612 步），再从 COPYCUR2 在 C3 全量数据上微调 306 步（COPYFT）**。
- **COPYFT 全量 G2 评测通过**：L0 `counts_toward` = **60/60**（truncated 0），L1 `semantic_ok` = **15/60（25.0%）**，L1 `check_pass` = **52/60**，timeout 0，truncated 0；**G2 `pass=true`**（L0≥51/60 且 L1 semantic≥15/60）。输出模型 sha256 `86b4ce3f6e823d698132e77d0d53419300918fcf9b178f909c9178fb428c2170`。
- 这是项目内首次 L1 `semantic_ok` 非零且达到 G2 门槛（此前 C 数据/COPYLOSS/LITERALWEIGHT/C2DATA/C3DATA 均 0/60）。按预注册红线：本结果只证明方向有效，**不自动解锁 T-0580**，由 owner 决定后续复核与解锁。

## 实验路线与结果（C500 同驱动 306 步/段，底座 step=3663 `model_fp16_nop.pt` sha `c5ec3971…`）

| 实验 | 数据 | 初始化 | loss（首→末，均值，末50） | L0 | L1 check_pass | L1 semantic | G2 |
|---|---|---|---:|---:|---:|---:|---:|
| C3TONLY | 目标族 4 族全量 5,887 行（C3 行） | base | 3.16334→0.19016 / 0.40553 / 0.19210 | 60/60 | 58/60 | 0/60 | FAIL |
| C3TLARGE | 目标族唯一大样本 12,500 行（F01/F07/F04 各 4,000 + F11 500） | base | 3.00207→0.17313 / 0.37227 / 0.19915 | 59/60 | 57/60 | 1/60 | FAIL |
| COPYCUR | 复制课程 39,000 行（list/scalar/triple 各 13,000） | base | 3.44096→0.32109 / 0.53814 / 0.37003 | – | – | 探针 0/7 真值，但已出现近似数字 | – |
| COPYCUR2 | 复制课程 39,000 行（续训 306 步） | COPYCUR(step 3969) | 0.31844→0.22898 / 0.23521 / 0.21922 | – | – | 探针 5/7 完全正确，2/7 仅单数字误差 | – |
| **COPYFT** | **C3 全量 35,325 行** | **COPYCUR2(step 4275)** | **3.90322→0.16046 / 0.42604 / 0.16105** | **60/60** | **52/60** | **15/60** | **PASS** |

训练命令（COPYFT，C500 智能体环境、MetaX C500 64GB、AMP bf16）：

```
/opt/conda/bin/python -m lightprism.demo.train_demo --config configs/300m.json --steps 4581 \
  --seq-len 1024 --batch-size 4 --grad-accum 16 \
  --data-dir /home/lightprism/c3data_work/data/c3data \
  --out-dir /home/lightprism/exp_work/out/COPYFT \
  --resume /home/lightprism/exp_work/out/COPYCUR2/model.pt \
  --prompt-style task --structure-weight 0.3 --no-loss-mask \
  --literal-loss-weight 1.0 --copy-loss-weight 1.0 \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 --keep-best 0 --keep-last 1
```

## COPYFT 逐组结果

| L1 组 | semantic_ok | check_pass | 说明 |
|---|---:|---:|---|
| L1-01 | 3/5 | 5/5 | 3 题精确复制题面列表；2 题列表/最大值仍偏（92/30/62 vs 65/24/41；113/60/53 vs 72/32/40） |
| L1-04（非目标） | 4/5 | 4/5 | 复制能力迁移成功，4 题与 expect 完全一致；1 题 NameError `数列` |
| L1-05 | 3/5 | 5/5 | 3 题分数/标签/及格数全对；2 题近失（分数略偏，如 70/50/10） |
| L1-09 | 0/5 | 5/5 | **接近成功**：输出顺序整体正确但多/错一个首项（如 L1-09-01 输出 `5,16,31,9,38,9,...` vs 期望 `16,31,9,38,9,...`），系统性 off-by-one/首项错误，是下一轮最易修的点 |
| L1-10 | 5/5 | 5/5 | 5 题全部复制 N 并算出正确 sum/次数/0/2 倍值 |
| 其余组 | 0 | – | 合计 15/60 |

## 复制课程（COPYCUR/COPYCUR2）设计与探针

- 数据：`build_copy_curriculum.py` 生成 39,000 条唯一简单任务（无 L1 题面/expect 注入）：
  - `list`（13,000）：给定随机列表（4–7 个 2..80），代码 `设 样本 为 [...]` + `遍历 项 在 样本：打印 项`；
  - `scalar`（13,000）：给定整数 N（2..120），代码把 N 原样赋给 `累加和`/`次数` 并打印两行；
  - `triple`（13,000）：给定三个分数（0..100），代码写入 `分数表` 并逐行打印。
- 数据 sha256 `4c4e096710eaaa7c953fbafcfb1028a633ef9f382668a94877e3e219a5784f8e`，39,000 行全部经 InProcChecker 校验 stdout 一致。
- 探针（7 条合成复制题，非 eval）：
  - COPYCUR：数字近似但常错（如 `[7,23,41,12,9]` → `[56,46,56,59,19,19]`；`72,35,88` → `73,38,88`）；
  - COPYCUR2：**5/7 完全精确**（列表 `[7,23,41,12,9]` 原样复制；`61,19,94` 原样复制；37/84 标量均原样复制；`[31,44,8,19,62,5]` 原样复制）；仅 2/7 单数字滑误（`3→38`、`35→39`）。证明“复制能力”可作为独立课程安装，并能迁移到代码生成。
- 对照说明：目标族聚焦训练 C3TONLY（5,887 行，约 14 轮）与 C3TLARGE（12,500 唯一行，约 6 轮）loss 都降到 0.17–0.19，但 semantic 仍 0/60、1/60（L1-05-01 只是生成分数全<60 的巧合），说明**单纯增加目标族曝光只会强化记忆而非学会复制**。复制课程把监督信号集中在题面数字→输出字面量，612 步后复制能力出现，再全量微调即可把复制+代码骨架结合。

## 关键机制与下一步建议

1. **核心瓶颈已被定位并打通**：模型不是不能复制，而是全量/目标族数据中复制信号太稀疏（目标操作数只占少量 token），模型先记忆模板。复制课程（39k 简单复制任务、612 步）先安装复制回路，再 306 步 C3 全量微调保留 L0 60/60 并达到 L1 semantic 15/60。
2. **下一步冲更高 margin（建议）**：
   - **L1-09 修正**：当前 5 题输出仅首项/倒序边界错，可在复制课程中加入“倒序打印列表 + 首项”的简单模板（不改 eval 题面/expect），再微调，预期 +5；
   - **L1-01/L1-05 稳健性**：当前 3/5 精确 + 2/5 近失，可在复制课程加入“最大值/阈值比较”变体或继续 COPYFT 第二阶段（COPYFT2 306 步）观察；
   - 进一步把复制课程与 C3 数据**混采**（如 20–30% 复制样本 + C3 全量）单阶段训练，避免灾难性遗忘并减轻两阶段成本；
   - 保持 L0≥51/60 与 G2 阈值不变，所有新方向单独预注册。
3. 不自动解锁 T-0580；不伪造 PASS；不写 token/密钥；不提交数据/模型大文件。

## 产物与验证

- 评测 JSON：`reports/t1358_copyft_g2_eval_2026-12.json`；训练日志包：`reports/t1358_copyft_train.log`；汇总 JSON：`reports/copy_direction_summary_2026-12.json`。
- 脚本：`scripts/build_copy_curriculum.py`、`scripts/probe_copy.py`、`scripts/verify_copyft.py`。
- 验证：`python scripts/verify_copyft.py --selftest`、`python -m pytest -q tests/test_copy_direction_artifacts.py`。
- 红线：L0/L1 题面、expect、checker、守卫、G2 阈值均未改；未把 eval 题面/expect/reference 注入训练；COPYFT 为 C3 数据 + 复制课程初始化；未写 token/密钥。