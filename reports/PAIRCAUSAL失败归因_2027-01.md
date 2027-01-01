# PAIRCAUSAL 2027-01b 失败归因（T-1837，2027-01）

- 任务：T-1837（PAIRCAUSAL 2027-01b 失败归因与下一单变量预注册；**零训练**，不改模型/训练器/G2/题面/checker/TokenSpace）
- 输入：T-1819 `reports/PAIRCAUSAL真训_2027-01b.md`、`reports/paircausal_summary_2027-01b.json`、`reports/t1358_paircausal_g2_eval_2027-01b.json`、`reports/t1358_paircausal_train_2027-01b.log`；MIX2 基线 `reports/diag_l1_breakdown_2027-01.json`
- 机器可读：`reports/pairfix_attribution_2027-01.json`
- 预注册（本卡同时产出，先定后跑，不训练）：`reports/下一单变量训练预注册_PAIRCAUSAL_MASKDEC_2027-01.md`

**结论**：T-1819（PAIRCAUSAL，2027-01b）按预注册判定 **`verdict=fail`**（安全门通过，但 L1 semantic 17/60 < 20/60），已按预注册**回滚 MIX2 best 300M**、**不自动解锁 950M**。归因定位为：唯一变量是在 MIX2 79,311 行后追加的 4,500 条配对修复行，它们向训练注入 **18,000 个决策 token**（`<D:EDIT=PATCH>` 9,000、`<D:RETRY=YES>` 4,500、`<D:NEXT=EDIT>` 4,500）与 **9,000 个验证 token**（`<V:ERR=CHECKER_FAIL>` 3,600、`<V:ERR=RUNTIME>` 900、`<V:PASS>` 4,500），合计 **27,000 个**固定决策/验证监督位置；而 MIX2 79,311 行原本是 **0 个决策 token**、验证全为 `<V:PASS>`（79,311）。这些固定偏置标签（尤其是 EDIT/RETRY/NEXT 及 `RETRY=YES`）与 1a 决策准确率下降、2 验证校准恶化、3/留出过度编辑的方向完全一致。下一单变量为 **`PAIRCAUSAL_MASKDEC`**：只把这 27,000 个决策/验证 token 的 loss weight 置 0，其余不变（详见预注册）。

## 1. T-1819 失败事实（2027-01b）

| 项 | 实际值 | 对照/判定 |
|---|---|---|
| 训练 | 306 步（step 4900→5206，history 306 步 4901..5206），best step **5150**，best_val_loss 0.17637；best sha `ed9cbdf067c2e75b82fa4d77775f4f1c2c3dacd79cd5cf0a37513195bf905535` | init slim `MIX2_best.pt` file sha `fcacc0cb…` / source `f0acb520…` / step 4900，已清空 best_val/best_step 另存 reset |
| G2 安全门 | L0 counts_toward **60/60**；L1 semantic **17/60**（≥15 通过） | 安全门 `pass=True` |
| G2 其他 | L1 check_pass 53/60；L0/L1 truncated 0；L1 semantic Wilson 95% 18.5%–40.8% | — |
| 预注册 fail 条件 | L1 semantic 17 < 20/60 | **命中 → `fail`**；不得写成 pass/partial |
| pass 条件 | L1 semantic ≥25（17，未达）；check_pass ≥52（53，达）；留出 500 edit-F1 提升 ≥5pp（+2.58pp，未达）；ECE 恶化 ≤0.02（+0.1328，未达） | 未达 pass |
| 1a teacher-forced | n=2492，micro acc **0.719502**（0.866774→0.719502），macro **0.751599**，minority recall 0.2741，verdict `fail_zero_signal` | 低于多数类基线 0.866774 |
| 1b 自由生成 | decision token **0** / 总 token 5710；密度 0.0；精确匹配率 null | 决策密度仍 0 |
| 2 验证校准 | ECE **0.7328**（baseline 0.6）、Brier 1.4656（baseline 1.2）、盲 PASS **22/22**、失败召回 0.0、PASS precision 0.2667 | ECE 恶化 **+0.1328** > 0.02 |
| 3 修复 smoke（60 条） | micro F1 **0.034068**（→ 0.0341）、macro F1 0.0241；pred ops **930** vs gold **68**（matched 17，精确匹配 0.0%） | 过度编辑明显 |
| 留出 500 edit-F1 | PAIRCAUSAL micro **0.027589** / macro 0.015235 vs MIX2 micro **0.001815** / macro 0.0008；delta **+2.58pp** | 未达 +5pp；pred ops 5,272 vs gold 600（卡面记录） |
| 最终判定 | **`verdict=fail`**；`rollback=rollback_mix2_best`；`unlock_950m=false` | eval/checker/G2 阈值/TokenSpace 均未改 |

## 2. Token 偏置量化（配对行 vs MIX2 vs SFT）

| 来源 | 行数 | decision token | validation token | 依据 |
|---|---:|---:|---:|---|
| 配对修复训练行（追加） | 4,500 | **18,000** | **9,000** | 本地冻结 `translation_pairs_train.jsonl` 重算，sha256 `ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2`（匹配 T-1772/T-1819，bytes 14,594,848，sample_id 唯一 4,500） |
| MIX2 冻结行 | 79,311 | **0** | **79,311** | T-1819 训练日志 dataset 总量减去配对与 SFT 推导（见下），0 decision / 每行 1 个 `<V:PASS>`；file sha `b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259` |
| SFT 序列 | 363 | 0 | 363 | 仓库 `data/sft/train_sequences.jsonl` 363 行逐行重算：每行 1 个 `<V:PASS>`、0 个 `<D:>` |
| 合并训练视图（T-1819 实际） | 83,811 | **18,000** | **88,674** | `reports/t1358_paircausal_train_2027-01b.log`：`raw_decision_tokens=18000`、`raw_validation_tokens=88674`、`sample_counts={sft:363, light_only:79311, pair:4500}`；merged sha `ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839` |

配对行 token 明细（合计 27,000）：

- 决策 token 18,000：`<D:EDIT=PATCH>` **9,000**、`<D:RETRY=YES>` **4,500**、`<D:NEXT=EDIT>` **4,500**（配对行内无其他 `<D:>` 选项）。
- 验证 token 9,000：`<V:ERR=CHECKER_FAIL>` **3,600**、`<V:ERR=RUNTIME>` **900**、`<V:PASS>` **4,500**。
- 占比：训练视图全部 **18,000 决策 token 的 100%** 来自追加的配对行（MIX2+SFT 为 0）；验证监督中配对行 9,000 / 88,674 = **10.15%**（MIX2 自身 79,311 个 `<V:PASS>` 仍在，**未改动**）；27,000 占 raw sample tokens 11,436,752 的约 0.24%（日志 `raw_decision_ratio=0.001574`）。

推导与本地可得性（诚实说明）：

1. 4,500 配对行本地可读且 sha256 逐字节匹配，18,000 / 9,000 为**逐行逐标记重算**。
2. MIX2 79,311 行 94MB 合并文件本机**不可得**（未在仓库/本机磁盘），故：
   - decision：18,000（训练日志总量）− 18,000（pair）− 0（sft）= **0**；
   - validation：88,674（训练日志总量）− 9,000（pair）− 363（sft）= **79,311**，与 79,311 行逐一对应；
   - 全部为 `<V:PASS>`：MIX2 构建链（`build_aligned_only_stageb` / `build_c3_low_entropy` / `build_copy_curriculum` / `build_repair_copy*` / `build_mix2`）只以 checker 通过的行构建或硬编码 `<V:PASS>`；且 363 SFT 行同为每行 1 个 `<V:PASS>`。

## 3. 与 T-1819 诊断 / 评测退化的对照

### 3.1 面板 1a teacher-forced 分点（n=2492，7 点）

| 决策点 | n | MIX2 correct / acc | PAIRCAUSAL correct / acc | Δ (pp) |
|---|---:|---:|---:|---:|
| EDIT | 402 | 322 / 0.800995 | 261 / **0.649254** | **−15.17** |
| RETRY | 402 | 354 / 0.880597 | 48 / **0.119403** | **−76.12** |
| SAFE | 402 | 402 / 1.0 | 402 / 1.0 | 0.00 |
| FIX | 80 | 80 / 1.0 | 80 / 1.0 | 0.00 |
| NEXT | 402 | 316 / 0.786070 | 316 / 0.786070 | 0.00 |
| CTX | 402 | 314 / 0.781095 | 314 / 0.781095 | 0.00 |
| PLAN | 402 | 372 / 0.925373 | 372 / 0.925373 | 0.00 |
| **合计** | **2492** | 2160 / 0.866774 | **1793 / 0.719502** | **−14.73** |

- 一致性复算：7 点 correct 合计 1793 = summary `accuracy_micro`(0.719502) × 2492 的四舍五入；7 点 accuracy 均值 = `accuracy_macro` 0.7515991471；与 T-1819 `paircausal_summary_2027-01b.json#panels.1a` 完全一致。MIX2 列取自 `reports/diag_l1_breakdown_2027-01.json#panels.1a_decision_teacher_forced`（本卡只读复用）。
- **RETRY 机制核对**：探针 gold 中 RETRY 少数类 `YES` support 恰为 **48**、多数类 `NO` 354；PAIRCAUSAL 的 RETRY 命中数 48/402，准确率 0.119403 **正好等于全量预测 YES 的命中率**——与配对行固定 `<D:RETRY=YES>`（4,500 个）偏置一致。MIX2 原本 0.880597 = 全量预测 NO（多数类）。
- **EDIT 机制核对**：准确率 0.800995→0.649254（−15.17pp），对应配对行固定 `<D:EDIT=PATCH>` 9,000 个的 PATCH 偏置；SAFE/FIX（均 1.0）与 NEXT/CTX/PLAN 不变，说明退化集中在被配对行强监督的 EDIT/RETRY 两个点。
- 1a 总体判定仍 `fail_zero_signal`（0.7195 < 多数类 0.8668，minority recall 0.2741）。**PAIRCAUSAL 分点值来自 T-1819 C500 三面板输出（T-1837 卡面记录），本卡用 summary 聚合值与 correct 总数复算校验一致**。

### 3.2 面板 1b / 2 / 3 与留出 500

| 指标 | MIX2 基线 | PAIRCAUSAL 2027-01b | 变化 | 解读 |
|---|---:|---:|---:|---|
| 1b decision token / total / density | 0 / 4784 / 0.0 | 0 / 5710 / 0.0 | total +926，density 0 | 决策密度仍 0；决策监督增加未转化为合法决策输出 |
| 2 ECE / Brier | 0.6 / 1.2 | **0.7328** / 1.4656 | **+0.1328** / +0.2656 | 校准恶化 > 0.02 上限 |
| 2 盲 PASS / failure_total | 18/18（18） | **22/22**（22） | +4 | 失败样本仍全被判 PASS，failure_recall 0.0；与配对行 4,500 条 `<V:ERR=…>`→`<V:PASS>` 双验证监督一致 |
| 2 PASS precision | 0.4 | 0.2667 | −0.1333 | pass_recall 仍 1.0 |
| 3 smoke micro F1 | 0.0 | **0.0341**（0.034068） | +3.41pp | 远低于可用修复能力 |
| 3 pred ops / gold ops / matched | 354 / 68 / 0 | **930 / 68 / 17** | +576 / +17 | 预测操作数是 gold 的约 14 倍：过度编辑 |
| 留出 500 micro F1 | 0.001815 | **0.027589** | **+2.58pp** | < +5pp，pass 未达 |
| 留出 500 macro F1 | 0.0008 | 0.015235 | +1.44pp | precision 0.015364 / recall 0.135 |
| 留出 500 pred ops / gold ops | — | 5,272 / 600（卡面记录） | — | 过度编辑明显（仓库 summary 仅存 F1/P/R） |

**归因链**：唯一变化是追加 4,500 条配对行 → 注入 18,000 决策 token + 9,000 验证 token 的固定标签（100% 的决策监督、10.15% 的验证监督）→ 1a 的 EDIT/RETRY 决策点被固定 `PATCH`/`YES` 标签带偏（RETRY 精确等于恒预测 YES 的 48/402）、2 的验证校准恶化且盲 PASS 22/22（双验证监督使失败样本仍被监督为 PASS）、3/留出 500 出现大量多余编辑（pred ops 930 vs 68；5,272 vs 600）→ L1 semantic 22→17 触发 `<20` 的 fail 线。1b 密度仍 0 说明配对行并未教会合法决策 token 的生成，只是带偏了 teacher-forced 决策与验证分布。

## 4. 排除数据 / provenance / 步数错误

| 检查项 | 值 | 结果 |
|---|---|---|
| 合并数据 | 83,811 行，sha256 `ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839` | 与 T-1819 一致（`data.merged_sha256`、训练日志首行） |
| MIX2 前 79,311 行 | sha256 `b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259` | 与 T-1819/T-1818 重放审计一致 |
| 追加 4,500 行 | sha256 `ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2`（本地重算一致，bytes 14,594,848） | 一致 |
| 留出 500 | sha256 `15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b`，500 行 | 一致，未进训练 |
| decisions | sha256 `c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668`，241 行 | 一致；训练视图不暴露（仅校验/诊断） |
| init checkpoint | slim file sha `fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860`，source_sha256 `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`，step 4900，slim=True | 一致，已清空 best_val/best_step 另存 reset |
| 训练步数 | requested 306 = completed 306；base 4900 → target 5206；history 306 步（4901..5206）；best step 5150；best_val_loss 0.17637；loss 0.59309→0.17232（min 0.15383 / mean 0.18969） | 正常完成；**非步数不足或训练失败** |
| 评测口径 | `eval_unchanged=true`、`checker_unchanged=true`、`g2_thresholds_unchanged=true`、`tokenspace_unchanged=true`；G2 L0 60/60 | 未改阈值/题面/checker |

**结论**：数据 sha、init provenance、训练步数均一致；可排除「数据缺失/换数据/步数不足/初始化错误/评测口径漂移」。T-1819 是单变量（仅追加 4,500 配对行）的合法 fail。

## 5. 下一步单变量：PAIRCAUSAL_MASKDEC（先定后跑，本卡不训练）

预注册全文：`reports/下一单变量训练预注册_PAIRCAUSAL_MASKDEC_2027-01.md`（唯一变量 `PAIRCAUSAL_MASKDEC`）；实现卡 T-1838（`scripts/pairfix_mask.py`、`scripts/mixed_train.py` 的 `PAIRCAUSAL_MASKDEC=1` 开关、`scripts/run_paircausal_maskdec_c500.sh` 输出后缀 `2027-01c`）。

- 数据/初始化/步数/超参/评测协议/判定阈值与 T-1773/T-1819 **完全相同**：83,811 行（`ebeca4d0…`）、slim init（`fcacc0cb…`，step 4900 reset）、306 步、G2 L0 60+L1 60、三面板、留出 500 edit-F1。
- **唯一改动**：仅对 4,500 条配对修复行的 **decision 与 validation token 的 loss weight 置 0**，恰为 **18,000 + 9,000 = 27,000** 个位置；不删改输入/上下文；其余 token 与 MIX2 79,311 行（含其 79,311 个 `<V:PASS>` 监督）完全不变。
- 判定不变：安全门 L0≥51/60 且 L1 semantic≥15/60；pass = 安全门 + G2 pass + semantic≥25/60 + check_pass≥52/60 + 留出 F1 +5pp + ECE 恶化≤0.02；partial = G2 pass 且 semantic 20–24；fail = 安全门失守或 semantic<20/60；fail 回滚 MIX2、不自动解锁 950M。

## 6. 诚实边界

- **零训练、零 C500 调用（本卡未训练）**；本卡只写 T-1837 paths 内 4 个文件，不改业务代码/数据/训练器/G2/题面/checker/TokenSpace。
- 4,500 配对行本地 sha 逐字节匹配并逐 token 重算；**MIX2 79,311 行 94MB 文件本机不可得**：79,311 行 / 0 decision / 79,311 `<V:PASS>` 由 T-1819 训练日志总量（18,000 decision、88,674 validation）减去可重算的 pair（18,000/9,000）与 SFT（0/363）推导，并用 builders 只产出 checker 通过行的语义核对；未伪造逐行计数。
- T-1819 1a 分点中 PAIRCAUSAL 的 EDIT/RETRY 数值来自 C500 三面板输出（卡面记录）；本卡以 `correct`（261/402、48/402）复算，合计 1793 与 summary 的 micro/macro/n 完全一致；其余 5 点与 MIX2 相同，已在 JSON 标注来源。
- 留出 500 的 `pred ops 5,272 / gold 600` 不在仓库 summary（summary 仅存 F1/P/R），按卡面记录并标注 `pred_ops_source`；其余指标与 summary 一致。
- 归因是**只读复算 + 机制一致性**（诊断性），不是因果消融证明；因果验证由后续 `PAIRCAUSAL_MASKDEC` 单变量训练执行（本卡不训练、不写训练结果）。
- 不把 T-1819 的 fail 写成 pass/partial；PAIRCAUSAL 仅作诊断留档、已回滚 MIX2；950M 不自动解锁。
