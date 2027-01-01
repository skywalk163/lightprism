# LightPrism PAIRCAUSAL 306 步 C500 真训与全量评测（T-1805，2027-01）

- 任务：T-1805（PAIRCAUSAL 306 步 C500 真训与全量评测）
- 结论：**blocked**（training_executed=false，steps_completed=0，verdict=blocked；不等于 pass/partial/fail）
- 预注册：`reports/下一单变量训练预注册_PAIRCAUSAL_2026-12.md`（阈值/题面/checker/G2 均未改）
- 机器可读：`reports/paircausal_summary_2027-01.json`、`reports/t1358_paircausal_g2_eval_2027-01.json`、训练日志 `reports/t1358_paircausal_train_2027-01.log`
- 入口脚本：`scripts/run_paircausal_c500.sh`（校验→训练→全量 G2→三面板；输入缺失或 sha 不匹配直接 blocked 退出）

## 1. 已满足的前置条件（真实证据）

| 项 | 实测 | 证据 |
|---|---|---|
| C500 环境 | OpenI DEBUG task **986357** RUNNING（METAX C500 64GB，20 CPU / 50GB RAM，2 积分/h）；`torch 2.8.0+metax3.3.0.2`、`torch.cuda.is_available()=True` | `reports/C500环境与数据准备_2027-01.md` / `reports/c500_bootstrap_2027-01.json` |
| 初始化权重 | weights-only slim `MIX2_best.pt`：文件 sha256 `fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860`（522,904,267 B），元数据 `source_sha256=f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`、`step=4900`、`best_val=0.17617`、`slim=True`；已上传 C500 并校验 | `reports/c500_bootstrap_2027-01.json` |
| 配对训练数据（追加 4,500） | 由 T-1772 冻结生成器以同 seed（20261231）复现：`translation_pairs_train.jsonl` 4,500 行，sha256 `ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2` **完全一致**；审计 gates 全过 | `G:\t\lp_c500\repair_pairs\audit.json`（复现）；已上传 OpenI 数据集 `skywalk163/lp-paircausal-20270101` |
| 留出评测数据（500） | 同生成器复现 `eval_pairs.jsonl` 500 行，sha256 `15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b` **完全一致** | 同上 |

## 2. 阻塞项：MIX2 冻结训练数据（79,311 行）不可得

预注册唯一变量是「MIX2 数据配方（79,311 行，sha256 `b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259`）**仅追加** 4,500 条配对训练」，合并应为 83,811 行 `translation_tasks.jsonl`。现状（2027-01-01 实测）：

- 本机仓库 `G:\dswork\lightprism` 无该数据（大文件不入库；`data/` 最大仅 2.4MB）；
- fb98 `workbuddy@192.168.0.88`：`/home/workbuddy/dswork/repair_pairs_causal` 与 `/home/workbuddy/dswork` 均不存在；`/home/skywalk/dswork/lightprism` 镜像无 `exp_data/`；
- OpenI `skywalk163` 名下 10 个数据集中没有 MIX2 数据集（仅 `lp-t1358-short25-data2` 等旧数据集）；
- 新 C500 容器（DEBUG 986357）为全新文件系统，`/home/lightprism` 不存在——旧容器（982396 期间）内的 MIX2 数据随容器销毁丢失，销毁前只转存了 slim 权重；
- 因此**无法**合成 83,811 行合并文件；按预注册不得用其它数据替代，故未启动训练（`steps_completed=0`），`merged_rows_actual=null`、`merged_sha256=null`。

## 3. 未执行项（如实登记）

- 306 步 PAIRCAUSAL 训练：**未执行**（`training_executed=false`，无 best/last checkpoint、无 train_log）；
- 全量 G2（L0 60 + L1 60）：**未执行**，`reports/t1358_paircausal_g2_eval_2027-01.json` 中 `counts`/`g2.*` 均为 null；
- 三面板（T-1804 脚本在 PAIRCAUSAL best 上）：not_run_blocked；
- 留出 500 edit-level F1：未执行（数据已复现但无模型输出）；
- 不自动解锁 950M；回滚口径保持 MIX2 best；不改 `data/eval/ladder/*`、不改 TokenSpace/G2 阈值/checker。

## 4. 解除阻塞的下一步（单变量）

1. 把历史 MIX2 冻结数据找回或按冻结配方重建：需要 MIX2 组件（C3 35,291 行 sha `eb4fcf4b…`、copy_curriculum 12,000 行 `4c4e0967…`、repair_copy 19,988 行 `9de2cd15…`、repair_copy2 11,988 行 `2f09629a…`）→ 按 `scripts/build_mix2.py`（seed 20261233，尾部 32 行 holdout）重放并核对 sha `b73d6167…`；组件数据同样需从零重建或从存档找回。
2. 数据齐备后：把 MIX2 + 4,500 匹配合并成 83,811 行，记录合并 sha，上传 OpenI 数据集并挂载到 C500；
3. 运行 `bash scripts/run_paircausal_c500.sh`（校验组件 sha → `mixed_train.py` 306 步 → 全量 G2 → 三面板 → 留出 500 edit-F1），按预注册三档判定；fail 则回滚 MIX2。

> AI生成
