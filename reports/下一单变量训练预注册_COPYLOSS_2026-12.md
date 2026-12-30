# 下一单变量训练预注册：COPYLOSS（C 数据，题面内字面量 5.0×，T-1700）

## 0. 前置依据

- **T-1600 审计（已合入）**：严格题面可达 20/60（L1-01/05/09/10）；L1-03/04/07/08/11 输出/标签欠定，L1-02/06/12 缺操作数。
- **T-1603 C 数据（已合入，pass）**：修复 `列表倒序求和加总和`（L1-09 顺序）与 `评级分档条件函数`（L1-05 标签），其余 22 族不变；sha256 `b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef`。
- **T-1605 CDATA（已合入，G2 FAIL）**：C 数据 306 步（`--no-loss-mask`、literal-weight 1.0）：L0 60/60、L1 semantic 0/60、check_pass 46/60、timeout 0。C 数据修复组 L1-05 与 L1-09 均 check_pass 5/5，但输出固定记忆模板常量（L1-05 及格/及格/及格/3；L1-09 `[64,4,40,44,40,60,68]` 等），未使用题面操作数；L1-01 0/5 NameError、L1-10 3/5、L1-11 3/5。
- **T-1602 LITERALWEIGHT 5.0×（已合入，G2 FAIL）**：权重作用于**全部**代码区数字/字符串字面量，模板自身常量也等量放大，未促成题面→代码复制。

## 1. 唯一变量（预先写死）

训练器新增 `--copy-loss-weight 5.0`（默认 1.0=旧行为不变）：

1. 从每条训练序列提取所有 `<TASK>…</TASK>` 内文本作为 prompt 文本；
2. 在 `<CODE>…</CODE>` 代码区内识别数字字面量 `\d+(?:\.\d+)?`（完整字面量串）与单/双引号字符串字面量（取引号内完整内容；支持反斜杠转义；未闭合到行尾/代码区末尾）；
3. **仅当该完整字面量串非空且作为子串出现在 prompt 文本中时**，标记该字面量字符区间；与标记区间有重叠的**文本 token** loss 权重设为 `copy_loss_weight`（本次 **5.0**）；
4. 控制 token 仍按 `--control-weight 0.35`；其余文本 token（含未出现在题面的模板常量）权重保持 1.0；
5. 仅作用于输出目标 token 权重（沿用现有 token-level `loss_weights` 路径与 `pack_stream_masked` targets 错位对齐）；不改 tokenizer/序列/模型/优化器/数据。
6. `--copy-loss-weight 1.0` 时与现状逐字节等价；train_meta 写入 `copy_loss_weight`、`copy_literal_tokens`、`copy_literal_token_ratio`。

## 2. 固定基线（全部不变）

| 项 | 值 |
|---|---|
| 数据 | C 数据 `/home/lightprism/cdata_work/data/cdata/translation_tasks.jsonl`，sha256 `b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef`（35,325 行；decisions 241 行 sha `c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668`） |
| 底座 | `/home/lightprism/t1358_data/model_fp16_nop.pt`，step=3663，sha256 `c5ec3971bba8981716944e17aafaf27e688e07de125ac77c98ecff819cda055c` |
| 步数/token | 306 步（step 3663→3969），40,108,032 token |
| 超参 | `--seq-len 1024 --batch-size 4 --grad-accum 16 --lr 3e-4 --warmup 0 --seed 20261112 --prompt-style task --structure-weight 0.3 --no-loss-mask --literal-loss-weight 1.0 --copy-loss-weight 5.0 --device cuda --amp auto --activation-checkpointing --log-every 25 --eval-every 0 --keep-best 0 --keep-last 1` |
| 对照基线 | T-1605 CDATA（L0 60/60、L1 semantic 0/60、check_pass 46/60、G2 FAIL） |
| 评测 | 60 L0 + 60 L1，题面/expect/checker/守卫/G2 阈值不变：L0 `counts_toward` ≥51/60 且 L1 `semantic_ok` ≥15/60 |
| 输出 | `/home/lightprism/copyloss_work/out/COPYLOSS/`（model.pt、train_log.json、meta、done）；评测 JSON/报告/归因合入 `reports/` |

## 3. 预注册判据与预测

- **主判据（G2）**：`L0 counts_toward ≥51/60` 且 `L1 semantic_ok ≥15/60` 记 PASS；否则 FAIL，不改阈值。
- **机制假设**：只对“完整字面量文本确实出现在题面”的 token 加权，模板自身常量不放大，梯度集中在需要从 `<TASK>` 复制的操作数/字符串上；预期在 C 数据已修复的 L1-01/05/09/10/11 目标组中提升题面操作数复制率并出现 semantic 命中。
- **辅助判据**：L0 counts_toward、L1 check_pass、L1 semantic_ok、trunc/timeout、loss 曲线/末 50 均值、wall time、目标组命中、操作数复制证据、`copy_literal_tokens` 占比。
- **失败处置**：G2 未过 → 按真实结果 FAIL；不追加第二变量/不调阈值/不补步数；完整归因后再决定下一步。

## 4. 红线

- 本卡仅写预注册报告：零训练、不改代码/数据/评测。
- 不改题面/expect/checker/守卫/G2 阈值；不把 L1 题面/expect 注入训练；不启动/解锁 T-0580；不写 token/密钥。
- 单变量原则：仅新增 `--copy-loss-weight 5.0`；C 数据、底座、步数、token 预算、seed、其余超参、评测驱动全部固定。

## 5. 交付

- `reports/下一单变量训练预注册_COPYLOSS_2026-12.md`。

## 6. 验收

- 报告存在且包含 C 数据 sha `b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef`、`--copy-loss-weight 5.0`、`306`；后续训练卡在本预注册合入后创建执行。