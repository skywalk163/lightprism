# 下一单变量训练预注册：操作数/字面量加权 loss（LITERALWEIGHT，T-1601）

## 0. 前置依据

- **T-1600 审计（已合入）**：L1 60 题中仅 4 组 20 题可由题面唯一推导（L1-01/05/09/10）；`underspecified_output_or_label` 5 组 25 题（L1-03/04/07/08/11）；`missing_operand` 3 组 15 题（L1-02/06/12）。严格 prompt 上限 20/60。
- **T-1488 训练族对齐**：真正与期望 stdout 同构的只有 L1-01（`列表求和与最大差`）和 L1-10（`区间累加与校验函数`）；L1-11（`列表最小与最大`）输出与 expect 同构但题面欠定；L1-05 为 `label_mismatch`（甲/乙/丙档 vs 优秀/及格/不及格）；L1-09 为 `order_mismatch`（训练先总和再倒序，L1 先倒序再总和）；训练族同构上限 **15/60（L1-01+10+11）**。
- **T-1546 机制线索**：STEPS612 的 L1-08-01 已正确使用题面 30/12（`折算(12,30)`/`折算(30,12)`），输出 `84/84/0/后者大/168/336`，与期望 `84/84/0/后大/168/336` 只差比较词；说明 copy 回路已出现，但 loss 被模板 token 主导、操作数/字面量 token 梯度弱。

## 1. 唯一变量（预先写死）

训练器新增 `--literal-loss-weight 5.0`（默认 1.0，旧行为不变）：

- 在训练序列 `<CODE>…</CODE>` 代码区间内，所有与以下字符区间有重叠的**文本 token**，其 loss 权重设为 **5.0**：
  - 数字字面量：`\d+(?:\.\d+)?`；
  - 引号字符串字面量：`"..."` / `'...'`（含转义与首尾引号本身）。
- 控制 token 仍按 `--control-weight 0.35`；其余文本 token 权重保持 1.0。
- 沿用现有 token-level `loss_weights` 路径：`pack_stream` / `pack_stream_masked` 把 targets 错位一位，权重随 target 对齐，最终进入模型加权交叉熵。
- 仅训练目标 token 权重变化；不改词表、不改序列长度、不改数据、不改模型结构、不改优化器。

## 2. 固定基线（全部保持不变）

| 项 | 值 |
|---|---|
| 数据 | ALIGN100 `translation_tasks.jsonl`，sha256 `cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620`（43,815,346 B；simple 17,662 / multi 17,663 / long 0；7,920 唯一；24 族 1,471/1,472；decisions sha `c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668`） |
| 底座 | `/home/lightprism/t1358_data/model_fp16_nop.pt`，step=3663，sha256 `c5ec3971bba8981716944e17aafaf27e688e07de125ac77c98ecff819cda055c` |
| 训练步数 | 306 步（step 3663→3969），40,108,032 token |
| 超参 | `--seq-len 1024 --batch-size 4 --grad-accum 16 --lr 3e-4 --warmup 0 --seed 20261112 --prompt-style task --structure-weight 0.3 --no-loss-mask --device cuda --amp auto --activation-checkpointing --log-every 25 --eval-every 0 --keep-best 0 --keep-last 1` |
| 对照基线 | T-1544 PROMPTLOSS（ALIGN100 + `--no-loss-mask`，306 步，G2 FAIL：L0 57/60、L1 semantic 0/60） |
| 评测 | 与 T-1544/T-1546 完全相同的 60 道 L0 + 60 道 L1 题面 / expect / checker / 守卫 / G2 阈值；L0 `counts_toward` ≥ 51/60 且 L1 `semantic_ok` ≥ 15/60 |
| 输出 | 容器 `/home/lightprism/literalweight_work/out/LITERALW/`（model.pt、train_log.json、meta、done）；评测 JSON 与报告合入 lightprism `reports/` |

## 3. 预注册主判据与辅助判据

- **主判据（G2）**：`L0 counts_toward ≥ 51/60` 且 `L1 semantic_ok ≥ 15/60` 才记 PASS；任一不满足记 FAIL，不修改阈值。
- **机制假设**：5× 操作数/字面量权重提高数字/字符串 token 的梯度，在已出现的 copy 回路上更稳定复制题面操作数；优先观察 T-1600 标出的训练族同构组 **L1-01、L1-10、L1-11** 是否率先命中。若 L1-05/L1-09 仍因标签/输出顺序不一致失败，归因为训练族模板不对齐（留给后续 C 数据卡），不修改评测。
- **辅助判据**：L0 pass / `counts_toward`、L1 `check_pass`、L1 `semantic_ok`、trunc / timeout 数、训练 loss 曲线与末 50 步 loss、wall time、literal token 命中数与加权占比（meta 字段 `literal_loss_weight`、`literal_tokens`、`literal_token_ratio`）。
- **预注册失败处置**：G2 未过或验收失败 → 按真实结果判 FAIL；不临时追加“再加权/改阈值/补步数”；先做完整 60/60 归因（L0/L1 明细、目标组命中、操作数复制率），再决定下一个单变量。

## 4. 红线

- 本卡仅写预注册报告：零训练、不改代码/数据/评测。
- 不改题面 / expect / checker / 守卫 / G2 阈值；不把 L1 eval 题面/expect/reference 注入训练数据。
- 不启动 / 不解锁 T-0580。
- 不写任何 OpenI token / session cookie / 密钥。
- 单变量原则：本次只允许 `--literal-loss-weight 5.0` 与基线不同；数据、底座、步数、token 预算、seed、配置、评测驱动全部固定。

## 5. 交付

- `reports/下一单变量训练预注册_LITERALWEIGHT_2026-12.md`（本报告）。

## 6. 验收

- 报告存在且包含 `5.0` 与 ALIGN100 数据 sha；后续训练卡必须在本预注册合入后创建与执行。