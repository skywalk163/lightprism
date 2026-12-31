# 下一单变量训练预注册：PAIRCAUSAL（T-1773，2026-12）

- 任务：T-1773（因果修复单变量训练预注册，零训练）
- 前置依据：T-1770 三面板诊断（`reports/diag_l1_breakdown_2026-12.json`）与 T-1772 配对修复数据审计（`reports/repair_pairs_audit_2026-12.json`）
- 性质：**先定后跑**的预注册卡；本卡不训练、不产出结果。后续由 T-1774 严格执行。
- 当前诊断背景（只作背景，不改预注册）：T-1770 归因首项为 `probe_power_insufficient`（T-1769 审计：FIX n=10 low_power、多数类 ≥90%、FIX Wilson 宽 27.8pp）；面板 1a/3 在无 checkpoint 环境记 unavailable。PAIRCAUSAL 按系列计划验证「缺编辑级监督」单变量，其余变量保持不变。

## 1. 唯一变量

在 **MIX2 数据配方**（79,311 行，sha256 `b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259`）基础上，**仅追加** T-1772 冻结的 4,500 条配对 pre/post 修复训练样本（只追加一遍）：

- 追加训练数据：`translation_pairs_train.jsonl`，4,500 行，sha256 `ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2`（T-1772 审计 JSON：`reports/repair_pairs_audit_2026-12.json`）。
- 留出评测数据：`eval_pairs.jsonl`，500 行，sha256 `15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b`（不进入训练，仅用于留出 500 条 edit-level F1）。
- Token 占比（T-1772 审计口径：子词 token 估算，`vocab_4096.json` 最长匹配 + 控制 token 各 1）：追加训练 token 估算 **1,731,972**；占追加后总 token（MIX2 10.38M + 1.731972M）的 **14.30%**（目标 5%–15%，命中）；相对 MIX2 单独为 16.69%。
- 除追加上述 4,500 条外，**其余全部不变**：数据配比/采样权重基线=MIX2、验证集=同 MIX2 尾部 holdout 32 行、损失权重、序列长度、优化器/学习率调度、模型结构、评测题面/expect/checker/G2 阈值、`TokenSpace` 均不变。**不叠加第二变量**。

## 2. 初始化与超参（写死，T-1774 执行时校验 sha）

- 初始化：`/home/lightprism/exp_work/out/MIX2/best.pt`，step **4900**，sha256 `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`。
- 加载后**清空 `best_val/best_step` 另存 reset**（沿用 T-1745 修复：`scripts/mixed_train.py` 在 `--init` 时写 `<name>_init_reset.pt`，把 `best_val=None`、`best_step=0`，避免新验证集永远打不破旧 best 导致 best.pt 不落盘）。
- 训练命令超参（固定，不改默认行为）：

```text
--steps 306 --seq-len 1024 --batch-size 4 --grad-accum 16
--lr 3e-4 --warmup 0 --seed 20261112 --no-loss-mask
--literal-loss-weight 1.0 --copy-loss-weight 1.0 --structure-weight 0.3
--prompt-style task --device cuda --amp auto --activation-checkpointing
--eval-every 25 --keep-best 1 --keep-last 1
--init /home/lightprism/exp_work/out/MIX2/best.pt
```

- 数据/决策/初始化 sha256 占位（T-1774 执行时现场校验并写回摘要）：
  - MIX2 数据 sha256：`b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259`（79,311 行）
  - 追加配对训练 sha256：`ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2`（4,500 行）
  - 决策文件 `decisions.jsonl` sha256：`c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668`
  - 初始化 checkpoint sha256：`f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`
- 训练预算约 306 步（从 step 4900 起算，到 5206）；按 MIX2 实测锚点（306 步 ≈ 44 分钟 C500）预计约 44 分钟 + 全量 G2 评测约 4.4 分钟；实际耗时以 T-1774 日志为准。
- `decisions`/验证码不得改写；训练中不修改 T-1772 数据、不改 MIX2 原文件；输出目录 `/home/lightprism/exp_work/out/PAIRCAUSAL`。

## 3. 评测协议

1. **全量 G2**：`data/eval/ladder` **L0 60 + L1 60**，贪心解码、`max_new_tokens=480`、`constrain_structure=true`、`max_same_token_run=0`（与 MIX2 完全同口径；不改题面/expect/checker/G2 阈值）。
2. **三面板诊断**：在训练后最佳 checkpoint 上用 T-1768 `scripts/diag_l1_breakdown.py` / T-1770 复跑三面板（1a teacher-forced、1b 自由生成、2 验证校准、3 修复 edit-F1）；低样本点标 `low_power`，`unknown` 不写成 pass。
3. **留出配对评测**：T-1772 的 500 条 `eval_pairs.jsonl`（模板族 c4，绝不进训练）上测 **edit-level F1**（micro/macro，按 T-1768 面板 3 口径），并与 MIX2 基线对比。
4. **checker 复核**：所有生成代码经真实 checker 复核；统计空代码数、截断数、决策 token 密度；`check_pass` 不等于语义通过。
5. **区间**：所有比例带 **Wilson 95%** 区间；`val_loss` 只记录，不作判定依据；`ERR<50` 的校准指标仅作方向参考。
6. 报告需写清 checkpoint sha256（best/last）、数据/init sha、逐项与 MIX2 对照、平台与耗时。

## 4. 预注册判定（先定后跑，不可临场改阈值）

### 安全门（硬门）

- **G2 必须 PASS**：L0 `counts_toward` **≥51/60** 且 L1 semantic **≥15/60**；否则直接 **fail**（无论其他指标多好）。

### 三档判定

| 判定 | 条件（全部满足才取最高档；按顺序判定） | 后续动作 |
|---|---|---|
| **pass** | G2 PASS **且** L1 semantic **≥25/60**（比 MIX2 22/60 至少 +3 题）**且** L1 `check_pass` **≥52/60** **且** 留出 500 配对评测 edit-level F1 比 MIX2 基线提升 **≥5pp（+5pp）** **且** 验证校准 ECE 恶化 **≤0.02** | 如实记录；可另开复验卡跑第二 seed，不自动解锁 950M |
| **partial** | G2 PASS 但未全部达到 pass 条件（其中 L1 semantic **20–24/60**） | 如实记录；**不自动加第二变量、不自动解锁 950M** |
| **fail** | G2 失守（L0 <51/60 或 L1 semantic <15/60）**或** L1 semantic **<20/60** | 回滚 MIX2；先写失败归因，再登记下一单变量 |

补充口径：

- 单 seed 先跑（`--seed 20261112`）；若判定 pass，另开复验卡跑第二 seed，不在本卡追加。
- **不修改** G2 门槛/题面/expect/checker；不把 `val_loss` 当语义判据；不把 `check_pass` 当语义通过。
- 若训练崩溃/未落盘 best checkpoint，按失败如实记录，不补写结果。
- 预留 T-1774 摘要占位（执行后填写）：`reports/paircausal_summary_2026-12.json`、`reports/t1358_paircausal_g2_eval_2026-12.json`、`reports/PAIRCAUSAL真训_2026-12.md`；本卡未写任何结果。

> AI生成
