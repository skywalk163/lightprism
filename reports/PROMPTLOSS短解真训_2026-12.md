# PROMPTLOSS 单变量真训报告（T-1544）

**任务**：T-1544 · LightPrism PROMPTLOSS 单变量真训（G2 前置；ALIGN100 数据 + `--no-loss-mask`）
**预注册**：`reports/下一单变量训练预注册_PROMPTLOSS_2026-12.md`（T-1543 产出；唯一变量＝训练 loss 掩码 prompt 权重 0→1，即 `--no-loss-mask`）
**数据**：沿用 T-1541 ALIGN100 Stage B（`reports/ALIGN100数据构建审计_2026-12.md`，main `1ac7ae6`），不重建
**平台**：OpenI C500 容器，1×MetaX C500 64GB（单卡先导，不外推其他平台）
**结论**：**主判据未通过（G2 fail）**：L0 `counts_toward=57/60` 达标；L1 `semantic_ok=0/60` 未达 15/60，`g2.pass=false`。如实记失败，不追加训练、不改阈值、不解锁 T-0580。

## 1. 数据与训练前预检

- 训练数据：`/home/lightprism/align100_work/data/align100/translation_tasks.jsonl`（与 T-1541 完全同一文件，未重建/未修改）
  - 35,325 行全对齐短解（simple 17,662 + multi 17,663，long_rows=0，7,920 唯一，24 族各 1,471/1,472，min_reuse=4/max_reuse=5）
  - sha256 `cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620`（43,815,346 B）
  - `decisions.jsonl` 241 行 sha256 `c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668`
  - 长池 0（ALIGN100 已移除 T-1490 的 26,494 脱钩长池行）
- base 权重：`/home/lightprism/t1358_data/model_fp16_nop.pt`，step=3663，sha256 `c5ec3971bba8981716944e17aafaf27e688e07de125ac77c98ecff819cda055c`
- 预检全部通过：data/decisions/base sha、35,325 行、base step=3663、183 tensors。

## 2. 训练配置与实际结果

与 T-1542/ALIGN100 完全一致，**唯一追加 `--no-loss-mask`**（`loss_mask=False`，prompt token 权重 1.0）：

| 项 | 值 |
|---|---|
| 模型配置 | `configs/300m.json` |
| 续训 | step 3663 → 3969，306 optimizer step，20,054,016 token（seq 1024 × batch 4 × grad_accum 16） |
| 优化/正则 | lr 3e-4，warmup 0，structure_weight 0.3，activation checkpointing，bf16 |
| 采样/风格 | seed 20261112，`--prompt-style task` |
| **唯一变量** | **`--no-loss-mask`**（`loss_mask=False`；T-1542 默认 `loss_mask=True` prompt 权重 0） |
| 设备 | 1×MetaX C500 64GB，cuda:0，AMP bf16 |
| 训练时间 | start `2026-12-30T02:37:45+08:00`，end `2026-12-30T03:22:01+08:00`，wall elapsed **2656.4 s** |
| rc / 输出 | rc=0；`/home/lightprism/promptloss_work/out/PROMPTLOSS/model.pt` |
| 模型 sha256 | `e47c7bba817fc50ecc7fc9bb73554caba72db2967b0ef8021897a88f4d465059` |

**Loss**（新增 306 步，step 3664–3969；`--no-loss-mask` 下全部 4,096 token 计入 `token_loss.code`，不与 T-1542 的 0.11985 直接可比）：
- 首步 step 3664 loss **3.34971**（token_loss.code 3.50377）→ 末步 step 3969 loss **0.21925**（code 0.19057）
- 306 步均值 **0.58256**，最小 0.21752，最大 3.34971；末 50 步均值 **0.25037**
- 数据集统计：`sample_counts={'sft':363, 'light_only':35325, 'decision':241}`（无 `light` 长池）；`sample_tokens=5,394,328`，`train_blocks=5,267`；306 step 共抽 19,584 block（≈3.72 轮）
- 训练日志：`reports/t1358_promptloss_train.log`（含 `--no-loss-mask`/T-1544/PROMPTLOSS、meta、耗时、模型 sha、命令与原始日志）

## 3. 全量 G2 评测（同驱动）

与 T-1358/T-1485/T-1486/T-1490/T-1542 相同驱动：C500 加载 `PROMPTLOSS/model.pt`；`max_new_tokens=480`、贪心、`constrain_structure=True`、`max_same_token_run=0`、`InProcChecker(light src)` + `_norm_stdout(stdout)==_norm_stdout(expect)`；驱动层 10s SIGALRM 超时保护。评测耗时 **270.3 s**。逐题 JSON：`reports/t1358_promptloss_g2_eval_2026-12.json`（task=T-1544）。

### 3.1 主判据（预注册固定，不得改动）

| 主判据 | 目标 | PROMPTLOSS 实测 | 结果 |
|---|---:|---:|---|
| L1 语义 `semantic_ok` | **≥15/60** | **0/60**（0.0%） | **未达** |
| L0 结构 `counts_toward` | **≥51/60** | **57/60**（95.0%） | **达标** |
| G2 综合 | 两项同时满足 | `L0_pass=true, L1_pass=false, pass=false` | **FAIL** |

### 3.2 汇总与五臂对照（同一 C500 驱动）

| 指标 | T-1358 基线 | SYN50 | SYN25-C | ALIGN100 | **PROMPTLOSS** |
|---|---:|---:|---:|---:|---:|
| L0 `counts_toward` | 51/60 | 51/60 | 47/60 | 60/60 | **57/60** |
| L0 `truncated` | 9 | 9 | 13 | 0 | **3** |
| L0 `loop_ge100` | 4 | 1 | 3 | 0 | **0** |
| L0 `empty_code` | 0 | 0 | 0 | 0 | **0** |
| L0 `blank_ratio_mean` | 0.4847 | 0.4355 | 0.4780 | 0.4298 | **0.4235** |
| L1 `semantic_ok` | 0/60 | 0/60 | 0/60 | 0/60 | **0/60** |
| L1 `check_pass` | 44 | 45 | 30 | 39 | **45** |
| L1 `truncated` | 2 | 15 | 5 | 0 | **0** |
| L1 `check_timeout` | 0 | 5 | 0 | 0 | **1** |
| L1 `counts_toward` | 58 | 45 | 55 | 60 | **60** |
| L1 `blank_ratio_mean` | 0.4312 | 0.4236 | 0.4360 | 0.4536 | **0.4328** |
| L1 输出含 `段落` | 0 | 0 | 25 | 10 | **13** |
| L1 输出含 `遍历` | 5（坏形式） | 0 | 21 | 18 | **18** |

### 3.3 L0 结构结果

- `counts_toward=57/60`、`truncated=3`（`L0-08-03/04/05`）、`loop_ge100=0`、`empty_code=0`、`blank_ratio_mean=0.4235`；L0 输出含 `段落` 5 题、`遍历` 0 题。
- 相对 T-1542（L0 60/60）略降 3 题（均在 L0-08 截断），仍高于 51/60 门槛；整体结构保持良好。

## 4. L1 60/60 归因摘要（辅助诊断）

**总览**：`semantic_ok=0/60`、`check_pass=45/60`、`truncated=0`、`check_timeout=1`、`empty_code=0`；`check_pass=false` 15 题：`NameError` 9、`TypeError` 4、`ParseError` 1、`_Timeout`（checker exceeded 10s）1（均留分母，超时记 `check_pass=false`/`semantic_ok=false`）。45 道可跑题仍全部语义错。

| 分组 | 类别 | cp/5 | 错误 | `段落` | `遍历` | 代表输出/说明 |
|---|---|---|---:|---:|---:|---|
| L1-01 | 列表遍历 | 5 | — | 0 | 3 | 模板输出 `297/79/218` 等（题面 [6,15,24,3,17] 需 65/24/41） |
| L1-02 | 列表遍历 | 5 | — | 0 | 0 | 常量 `1`（题面缺操作数；需 19/21/24/64） |
| L1-03 | 循环 | 5 | — | 0 | 0 | 循环模板 `计数/10..`（题面需 `剩余/6..1/21/2..12/42/结束`） |
| L1-04 | 列表遍历 | 4 | ParseError 1 | 0 | 5 | 模板输出 `76/6/1/82`（题面 [20,23,28,21,4,3] 需 28/2/1/30） |
| L1-05 | 条件分支 | 0 | _Timeout 1 + NameError 4 | 3 | 0 | 4 题 NameError（`折算`/`串` 未定义）；1 题 checker 超时 10s |
| L1-06 | 列表遍历 | 5 | — | 0 | 0 | 常量 `144/132`（题面缺操作数） |
| L1-07 | 字符串 | 0 | NameError 5 | 0 | 0 | `词` 未定义 |
| L1-08 | 函数 | 5 | — | 5 | 0 | **接近但仍错**：输出 `92/92/0/后者大/184/368` 或 `96/92/4/前者大/188/376`；题面 30/12 需 `84/84/0/后大/168/336`（两参数相加乘2 结构学会，但用模板操作数、比较词为「前者大/后者大」非「后大」） |
| L1-09 | 列表遍历 | 5 | — | 0 | 5 | 模板输出 `216/40/40/4/...`（题面 [9,38,9,31,16] 需 16/31/9/38/9/103/.../9） |
| L1-10 | 循环 | 5 | — | 0 | 5 | 模板输出 `68/3/3/71`（题面 1..13 需 91/13/0/182/26） |
| L1-11 | 列表遍历 | 1 | TypeError 4 | 0 | 0 | 1 题常量 `30`；4 题 `int` 不可下标 |
| L1-12 | 列表遍历 | 5 | — | 5 | 0 | 模板 `阿/118/阿/110/阿/52/140`（非题面绑定） |

**关键诊断：**
1. **没有语义通过**：45 道可跑题全部 `semantic_ok=false`，L1 语义仍 0/60，远低于 15/60。
2. **局部接近**：L1-08（两参数相加再乘 2）已学会完整函数定义+两次调用+比较+输出结构，输出 `92/92/0/后者大/184/368` 与期望 `84/84/0/后大/168/336` 仅差操作数（30/12）与比较词（「后大」vs「后者大」）；但其他 11 组仍复现训练池模板（L1-09 固定 `[60,60,60,...]` 类模板、L1-12 `阿/118...` 等）。
3. **prompt loss 不是充分变量**：`--no-loss-mask` 后 `check_pass` 39→45、`段落` 10→13、`遍历` 18 保持、L1-08 结构更接近，但 L1 semantic 仍 0/60；且 L0 略降 60→57（L0-08 3 题截断），说明仅把 prompt token 纳入 loss 不能解决参数绑定，模型仍倾向模板记忆。
4. **可达上限未变**：L1-02/06/12 缺操作数题 15 题只读上限 45/60；45 道可答题全语义错，不是上限问题。

## 5. 判定与边界（如实记录）

- **主判据判定：FAIL**。L0 `counts_toward=57/60 ≥ 51`（达标）；L1 `semantic_ok=0/60 < 15`（未达）；G2 `pass=false`。按预注册，**「训练 loss 掩码 prompt 权重 0→1（`--no-loss-mask`）」这一单变量未达主判据**。
- 结果如实记录：不调阈值、不改题面/checker/守卫、不追加第二次训练、不追加第二变量、不重挑 seed；未解锁 T-0580；L1-05 超时 1 题已留 60 分母。
- 已遵守红线：仅此一次 C500 306 步训练；仅追加 `--no-loss-mask` 一个训练开关；数据沿用 T-1541 ALIGN100 未重建/未改动；未改 base/步数/lr/warmup/seed/结构权重/配置/词表/渲染模板/训练器/评测驱动；未修改 T-1358/T-1484–T-1543 既有产物；模型/数据大文件不提交 git；容器不落 OpenI token。
- 平台边界：仅 1×MetaX C500 64GB 单卡先导，不外推其他平台。
- 下一步由 owner **另开新卡重新预注册**（本卡不自动启动追加训练）；后续方向可基于本卡证据考虑其他单变量（如输出监督/目标函数/容量等），未预注册不得开跑。

## 6. 产物清单

- `reports/PROMPTLOSS短解真训_2026-12.md`（本文件）
- `reports/t1358_promptloss_g2_eval_2026-12.json`（逐题 L0+L1 60+60、summary、g2）
- `reports/t1358_promptloss_train.log`（训练命令/时间/loss/模型 sha/原始日志）
- `scripts/verify_promptloss.py`、`tests/test_verify_promptloss.py`（纯 CPU 复核）