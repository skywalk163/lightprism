# PAIRCAUSAL 因果修复单变量真训与全量评测（T-1774，2026-12）

- 任务：T-1774（在 C500 真训 PAIRCAUSAL 306 步并全量 G2/三面板/配对 F1 评测）
- 预注册：`reports/下一单变量训练预注册_PAIRCAUSAL_2026-12.md`（唯一变量、init/数据 sha、306 步超参、G2 与 pass/partial/fail 门槛）
- **verdict=blocked（status=blocked，training_executed=false，steps_completed=0）** —— 如实记录，不能写成 pass/partial/fail。
- 摘要 JSON：`reports/paircausal_summary_2026-12.json`；评测 JSON：`reports/t1358_paircausal_g2_eval_2026-12.json`；日志：`reports/t1358_paircausal_train.log`

## 1. 预注册数据与初始化校验（本环境状态）

| 项目 | 值 | 校验 |
|---|---|---|
| MIX2 数据 | 79,311 行，sha256 `b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259` | 由 T-1772/T-1774 引用；本环境无 C500 数据目录 |
| T-1772 配对训练 | 4,500 行，sha256 `ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2` | T-1772 审计通过；token 占比 14.30% |
| 初始化 checkpoint | `/home/lightprism/exp_work/out/MIX2/best.pt`，期望 sha `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`（step 4900） | **文件不存在**，无法校验/加载，reset best_val/best_step 未执行 |
| C500 GPU | 需要 CUDA（预注册 `--device cuda`） | 本环境为 Linux CPU x86_64，无 CUDA GPU，C500/OpenI notebook 不可达 |

## 2. 训练执行结果

**未启动训练。** 预检即失败（缺 MIX2 best.pt 与 C500 GPU），未运行 `scripts/mixed_train.py`，未产生 best/last checkpoint、loss/val_loss 或 trainer 耗时；不伪造任何训练日志。详见 `reports/t1358_paircausal_train.log`：

- `BLOCKED: 未启动训练——缺少 MIX2 best.pt（sha 校验无法完成）与 C500 GPU 环境；未伪造训练日志/loss/checkpoint。`
- `status BLOCKED (training_executed=false, steps_completed=0, verdict=blocked)`

`scripts/mixed_train.py` 已核对：`--init` 时会清空 `best_val/best_step` 另存 reset（T-1745 修复逻辑存在），本卡未改默认训练行为。

## 3. 全量 G2 / 三面板 / 配对评测

| 项目 | 结果 | 说明 |
|---|---|---|
| G2 L0 60 + L1 60 | **未测（blocked）** | `L0_counts_toward=null / L1_semantic_ok=null / L1_check_pass=null`，不编造 PASS |
| 三面板（T-1768） | **未测（unavailable）** | 无 PAIRCAUSAL checkpoint，无法复跑 1a/1b/2/3 |
| 留出 500 条配对 edit-level F1 | **未测（n=0）** | 无生成结果；data sha 已冻结为 `15f8f877…` |
| 空代码/截断/密度统计 | **未测** | 无生成序列 |
| 与 MIX2 对照 | 仅引用既有 MIX2 基线：L0 60/60、L1 semantic 22/60、check_pass 59/60（`reports/mix2_summary_2026-12.json`） | 非 PAIRCAUSAL 结果，仅作未来对照锚点 |

## 4. 预注册判定

- 安全门：未执行（G2 未测）；不满足「G2 PASS」前提。
- 判定：**blocked**（不是 pass/partial/fail；未产生可判定数据）。
- 处置：**保持 MIX2 best 300M 为基线**；不追加第二变量；**不自动解锁 950M（unlock_950m=false）**。
- 下一步（需可访问 C500 GPU + MIX2 best.pt 的环境重跑）：
  1. 校验 init sha `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7` 与 MIX2 数据 sha `b73d6167…`、配对训练 sha `ea8cef1a…`；
  2. 从 MIX2 best.pt step 4900 reset 后按预注册 306 步运行 `scripts/mixed_train.py`；
  3. 对 best checkpoint 跑 L0 60 + L1 60 全量 G2、三面板与留出 500 edit-F1；
  4. 按预注册门槛判 pass/partial/fail；fail 则写归因并回滚 MIX2。

## 5. 边界（未改项）

- 未改 `data/eval/ladder/*`、checker、G2 阈值、题面/expect、TokenSpace。
- 不把 `check_pass` 当语义通过，不把 `val_loss` 当判据，不伪造 PASS。
- 未写 token/密钥；未提交模型或大 JSON 数据文件；仅记录 C500 路径与 sha256 占位。

> AI生成
