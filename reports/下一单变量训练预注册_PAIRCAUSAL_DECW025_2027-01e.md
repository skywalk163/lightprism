# 下一单变量训练预注册：PAIRCAUSAL_DECW025（2027-01e）

- 任务：T-1886（文档/预注册冻结；**未启动训练、未启动 C500**）
- 系列：lightprism-decide；唯一变量：PAIRCAUSAL_DECW025
- 目的：在 T-1839/PAIRCAUSAL_MASKDEC（配对行 decision/validation weight 全部置 0，L1 sem 21/60、ECE 0.700、1b 密度 0）之后，检验“完全遮掉是否过度”：只把 4,500 条配对行的 decision/validation token loss weight 从 0 恢复为 0.25，其余全部冻结不变。

## 1. 数据冻结

| 数据 | 行数 | sha256 |
|---|---:|---|
| 合并训练数据（MIX2 79,311 + 配对 4,500） | 83,811 | `ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839` |
| MIX2 冻结训练 | 79,311 | `b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259` |
| 配对训练（追加在末尾） | 4,500 | `ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2` |
| eval_pairs 留出 500 | 500 | `15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b` |
| decisions 探针 | 241 | `c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668` |

任一 sha 不符即 blocked，不启动训练、不伪造数字。

## 2. 初始化

- 文件：`MIX2_best.pt`（weights-only fp16 slim）
- file sha256：`fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860`
- source_sha256：`f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`
- step：4900；best_val：0.17617

## 3. 超参加冻

306 步（4900→5206）、seq_len 1024、batch_size 4、grad_accum 16、lr 3e-4、warmup 0、seed 20261112、no-loss-mask、literal_loss_weight 1.0、copy_loss_weight 1.0、structure_weight 0.3、prompt_style=task、amp auto、activation-checkpointing、eval_every 25、keep-best 1、keep-last 1。与 T-1839/T-1819 完全一致。

## 4. 唯一变量：PAIRCAUSAL_DECW025

- 环境开关：`PAIRCAUSAL_DECW=0.25`（默认关闭；与 `PAIRCAUSAL_MASKDEC` 互斥）。
- 只作用于 `is_pair_repair_sequence` 的 4,500 条配对行：
  - `decision` token loss weight 从 0 改为 **0.25**（18,000 个位置）；
  - `validation` token loss weight 从 0 改为 **0.25**（9,000 个位置）；
  - 合计 27,000 个位置，运行期统计冻结为
    `pair_rows_seen=4500, masked_decision_tokens=18000, masked_validation_tokens=9000, weighted_total=27000, weight=0.25, expected_ok=True`。
- 其余 token 保持 1.0；MIX2 79,311 行保持 1.0；不改输入序列、数据行顺序、阈值、checker、题面、TokenSpace；不叠加第二变量（不改用 v2 数据、不换 init、不改步数、不改阈值）。

## 5. 验收与判定

- 安全门：L0 ≥ 51/60 且 L1 sem ≥ 15/60（并在报告中同时给出 L1 check_pass，pass 判据要求 check_pass ≥ 52/60）。
- 判定顺序：
  - **fail**：安全门失守（L0<51/60 或 L1 sem<15/60）或 L1 sem<20/60；fail 回滚 MIX2，不自动解锁 950M。
  - **pass**：安全门满足 + L1 sem ≥ 25/60 + check_pass ≥ 52/60 + 留出 500 edit F1 相对 MIX2 提升 ≥ 5pp + ECE 恶化 ≤ 0.02。
  - 以上都不满足：**partial**。
- 不自动解锁 950M；不得把 check_pass 当语义通过。

## 6. 产物与权重保全

- 所有新产物后缀 **2027-01e**，不覆盖 `2027-01` / `2027-01b` / `2027-01c`。
- 计划产物：`reports/PAIRCAUSAL_DECW025真训_2027-01e.md`、`reports/paircausal_decw025_summary_2027-01e.json`、`reports/t1358_paircausal_decw025_g2_eval_2027-01e.json`、`reports/t1358_paircausal_decw025_train_2027-01e.log`、`tests/test_paircausal_decw025_2027_01e.py`（及本地留档的 `diag_l1_breakdown_2027-01e.json`、`heldout_500_2027-01e.json`）。
- 训练完成后**先**导出 `best_slim.pt`（weights-only fp16，约 522MB），按 ≤100MB 分片并记录 sha256/source_sha256/step；下载到本机 `G:\t\judge1_weights\slim\` 并尝试上传 OpenI 模型，**之后**才 `openi task stop` + `openi task delete`。
- 参照 T-1839（PAIRCAUSAL_MASKDEC，2027-01c）：p1a acc 0.8668、L1 sem 21/60、ECE 0.700、1b 密度 0、smoke edit-F1 0.0374。
