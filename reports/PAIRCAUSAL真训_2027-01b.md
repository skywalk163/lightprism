# LightPrism PAIRCAUSAL 306 步 C500 真训与全量评测（T-1819，2027-01b）

- 任务：T-1819（LightPrism 合并 MIX2+PAIRCAUSAL 数据并重跑 306 步 C500 真训）
- 机器可读：`reports/paircausal_summary_2027-01b.json`、`reports/t1358_paircausal_g2_eval_2027-01b.json`、训练日志 `reports/t1358_paircausal_train_2027-01b.log`
- 平台：OpenI DEBUG task **986609**（spec 333，METAX C500 64GB 单卡，2 积分/h），torch `2.8.0+metax3.3.0.2`，CUDA 可用；创建后约 10s 进入 RUNNING，任务总时长 **01:56:20**、消耗 **3.80 积分**（19 个计费周期）；完成后已 `stop`（STOPPED）并 `delete`（DELETED）；训练/评测均真实加载权重执行
- 结论：**verdict=fail**。G2 安全门通过（L0 counts_toward **60/60**、L1 semantic **17/60** ≥15），但预注册 fail 条件「L1 semantic < 20/60」命中；同时未达 pass 条件（semantic<25、ECE 恶化 0.1328>0.02）。按预注册**回滚 MIX2 best 300M**，PAIRCAUSAL 仅留作诊断，**不自动解锁 950M**。

## 1. 输入与初始化 provenance

| 项 | 实际值 |
|---|---|
| 合并训练数据 `translation_tasks.jsonl` | 83,811 行，`sha256=ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839`；前 79,311 行 = MIX2 `sha256=b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259`，追加 4,500 行 = `sha256=ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2` |
| 留出评测 `eval_pairs.jsonl` | 500 行，`sha256=15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b`（未进入训练） |
| `decisions.jsonl`（校验/诊断用） | 241 行，`sha256=c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668`；训练目录不暴露（MIX2 配方无 decisions 样本） |
| 初始化 slim `MIX2_best.pt` | 文件 `sha256=fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860`，`source_sha256=f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`，step 4900，slim=True；已校验并清空 `best_val/best_step` 另存 reset |
| 数据打包统计 | sft=363、light_only=79,311、pair=4,500；raw_sample_tokens=11,436,752（MIX2 9,763,280 + 配对 1,673,472；配对占 14.63%） |

> 运行期适配（不改训练器/模型源码）：① T-1773 命令写 `--steps 306`，train_demo 的 `--steps` 为总目标步数，`mixed_train.py --additional-steps` 将其解释为从 step 4900 追加 306 步（总目标 5206，history 306 步 4901..5206）；② 4,500 配对行带预验证多段 `sequence_marked`，由 `mixed_train.py` 生成的运行期 shim 逐字训练；③ MIX2 尾部 32 条验证样本保留在渲染序列末尾，避免被追加行顶掉；④ T-1775 新增 `block_selector` 关键字使 `train.py` 激活重算包装不兼容，shim 在运行期透传该关键字，保持 `--activation-checkpointing` 开启，未修改 `src/`。

## 2. 训练结果（306 步，step 4900 → 5206）

- 训练器耗时：**2811.11s**（mixed_train 包装总耗时 2884.0s）
- loss：first `0.59309` / last `0.17232` / min `0.15383` / mean `0.18969`
- val_loss 最优：**0.17637 @ step 5150**（MIX2 基线 best_val 0.17617 @ step 4900）
- best checkpoint：`/workspace/lp/exp_work/out/PAIRCAUSAL/best.pt`，sha256 `ed9cbdf067c2e75b82fa4d77775f4f1c2c3dacd79cd5cf0a37513195bf905535`
- last checkpoint：`/workspace/lp/exp_work/out/PAIRCAUSAL/model.pt`，sha256 `d7a9b7e1dd7cb54edeced22e6dae4750ade2422a0da6c88d4300a6980e4e7c18`

## 3. 全量 G2（L0 60 + L1 60，与 MIX2 同口径）

| 指标 | PAIRCAUSAL 2027-01b | MIX2 基线 | 判定/说明 |
|---|---:|---:|---|
| L0 counts_toward | 60/60（100.0% (Wilson 95% 94.0%–100.0%)） | 60/60 | 安全门 ≥51，通过 |
| L0 truncated / empty_code | 0 / 0 | 0 / 0 | — |
| L1 semantic_ok | 17/60（28.3% (Wilson 95% 18.5%–40.8%)） | 22/60 | 安全门 ≥15 通过；pass 需 ≥25，未达；<20 触发 fail |
| L1 check_pass | 53/60（88.3% (Wilson 95% 77.8%–94.2%)） | 59/60 | pass 需 ≥52，通过（但 check_pass 不等于语义通过） |
| L1 truncated | 0 | 0 | — |

- G2 安全门：`pass=True`；整体预注册判定：**`fail`**（命中 fail 条件：`L1_semantic_ok=17 < 20`）。
- 全量 G2 评测耗时 288.7s；逐题行见 `reports/t1358_paircausal_g2_eval_2027-01b.json`。

## 4. 三面板诊断（PAIRCAUSAL best，C500 真机）

| 面板 | 指标 | PAIRCAUSAL | MIX2 基线（T-1804） | 说明 |
|---|---|---:|---:|---|
| 1a teacher-forced | n / micro acc / macro acc | 2492 / 0.7195 / 0.7516 | 2492 / 0.866774 / 0.901 | 多数类基线 micro 0.8668、macro 0.8820；minority recall micro 0.2741；verdict `fail_zero_signal` |
| 1b free generation | 30 题 decision token / 总 token / 密度 | 0 / 5710 / 0.0 | 0 / 4784 / 0.0 | 合法决策精确匹配率 `None` |
| 2 验证校准 | n / ECE / Brier(multi) | 30 / 0.7328 / 1.4656 | 30 / 0.6 / 1.2 | ECE 恶化 +0.1328（pass 需 ≤0.02，未达）；盲 PASS 22/22；失败召回 0.0；PASS precision 0.2667、recall 1.0000；ERR=22（仅方向参考） |
| 3 修复 smoke（60 条） | micro P / R / F1；macro F1 | 0.0183 / 0.2500 / 0.0341；0.0241 | 0 / 0 / 0.0；0.0 | normalized exact-match 0.0%；pred ops 930 vs gold 68（matched 17，过度编辑明显） |

- 三面板全部 `measured`；诊断耗时 326.3s；checkpoint sha256 `ed9cbdf067c2e75b82fa4d77775f4f1c2c3dacd79cd5cf0a37513195bf905535`。
- 归因：相对 MIX2，追加 4,500 配对修复样本后 1a 决策准确率显著下降（0.8668→0.7195）、ECE 恶化（0.6→0.7328）、L1 semantic 22→17；修复 edit-F1 仅从 0 微弱升至 0.0341，仍远未形成有效修复能力。判定按预注册为 fail，需回滚 MIX2，不叠加第二变量。

## 5. 留出 500 条 `eval_pairs.jsonl` edit-level F1 对照

| 模型 | best/ckpt sha256 | micro P | micro R | micro F1 | macro F1 | 备注 |
|---|---|---:|---:|---:|---:|---|
| PAIRCAUSAL best | `ed9cbdf067c2e75b82fa4d77775f4f1c2c3dacd79cd5cf0a37513195bf905535` | 0.0154 | 0.1350 | **0.0276** | 0.0152 | n=500，耗时 1612.1s |
| MIX2 slim 基线 | `fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860` | 0.0011 | 0.0050 | **0.0018** | 0.0008 | n=500，耗时 1041.9s |
| 差值（PAIRCAUSAL−MIX2） | — | — | — | **+2.58 pp** | +1.44 pp | pass 需 micro F1 提升 ≥5pp，未达 |

逐族（micro F1 / macro F1）：

| 族 | n | PAIRCAUSAL micro | PAIRCAUSAL macro | MIX2 micro | MIX2 macro |
|---|---:|---:|---:|---:|---:|
| L1-01 | 100 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| L1-05 | 100 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| L1-09 | 100 | 0.0750 | 0.0762 | 0.0038 | 0.0040 |
| L1-10 | 100 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| RUNTIME-INDEX | 100 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 6. 预注册判定与后续动作

| 判定档 | 条件 | 本次 |
|---|---|---|
| 安全门 | L0 counts_toward ≥51/60 且 L1 semantic ≥15/60 | **通过**（60/60；17/60） |
| pass | 安全门 + L1 semantic ≥25 + L1 check_pass ≥52 + 留出 F1 提升 ≥5pp + ECE 恶化 ≤0.02 | 未达（semantic 17<25） |
| partial | 安全门通过但未全达 pass，且 L1 semantic 20–24 | 不适用（17<20） |
| fail | 安全门失守或 L1 semantic <20/60 | **命中**（17/60 <20） |

- **最终判定：`fail`**；按预注册**回滚 MIX2 best 300M**（保留为基线，PAIRCAUSAL best/last 仅作诊断留档，不作基线）。
- 不自动加第二变量、不自动解锁 950M；后续若再试需另开单变量预注册卡。
- 评测题面/expect/checker/G2 阈值/TokenSpace 均未修改；`val_loss` 仅记录不作语义判据；`check_pass` 不等于语义通过。
- 完成后已停止并删除 C500 任务 986609（积分/等待记录见 `reports/lightprism-unblock小结_2027-01b.md`）。
