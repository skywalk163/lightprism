# LITERALWEIGHT 短解真训（T-1602，306 步，G2 FAIL）

## 结论

- 按 T-1601 预注册执行唯一变量 **`--literal-loss-weight 5.0`**（`<CODE>` 代码区数字/引号字符串字面量 token loss 权重 5.0，控制 token 0.35、其余文本 1.0），其余数据/底座/步数/种子/配置/评测全部固定。
- 结果：L0 `counts_toward` = **58/60**（truncated 2：`L0-08-02`、`L0-08-05`）；L1 `semantic_ok` = **0/60**（`check_pass` = **41/60**，timeout 2）；**G2 FAIL**（L0 ≥51/60 通过，L1 ≥15/60 未达）。
- 预注册失败处置：不临时追加第二变量、不改题面/阈值/步数；下一步按 T-1600 审计结论做 C 数据卡（修 L1-05 标签、L1-09 输出顺序，并按可达族补齐训练族结构）。

## 预注册与固定基线

- 预注册：`reports/下一单变量训练预注册_LITERALWEIGHT_2026-12.md`（T-1601）。
- 数据：ALIGN100 `translation_tasks.jsonl`，sha256 `cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620`（35,325 行；simple 17,662 / multi 17,663 / long 0）。
- 底座：`/home/lightprism/t1358_data/model_fp16_nop.pt`，step=3663，sha256 `c5ec3971bba8981716944e17aafaf27e688e07de125ac77c98ecff819cda055c`。
- 训练命令（C500 OpenI 智能体环境，MetaX C500 64GB，CUDA/MetaX backend，AMP bf16）：
  ```
  /opt/conda/bin/python -m lightprism.demo.train_demo --config configs/300m.json --steps 3969 \
    --seq-len 1024 --batch-size 4 --grad-accum 16 \
    --data-dir /home/lightprism/align100_work/data/align100 \
    --out-dir /home/lightprism/literalweight_work/out/LITERALW \
    --resume /home/lightprism/t1358_data/model_fp16_nop.pt \
    --prompt-style task --structure-weight 0.3 --no-loss-mask --literal-loss-weight 5.0 \
    --device cuda --amp auto --activation-checkpointing \
    --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 --keep-best 0 --keep-last 1
  ```
- 训练器改动（唯一变量）：`src/lightprism/demo/train_demo.py` 新增 `--literal-loss-weight`（默认 1.0=旧行为）；对 `<CODE>...</CODE>` 内数字 `\d+(?:\.\d+)?` 与单/双引号字符串字面量重叠的文本 token 加权；meta 记录 `literal_loss_weight=5.0`、`literal_tokens=433,803`、`literal_token_ratio=0.080418`（8.04%）。

## 训练过程摘要

| 项 | 值 |
|---|---:|
| 步数 | 306（step 3664 → 3969；底座 step=3663） |
| token 数 | 20,054,016（batch 4 × seq 1024 × grad_accum 16 × 306） |
| loss（step 3664 → 3969） | 3.41926 → 0.27163 |
| 306 步 loss 均值 / 末 50 步均值 | 0.75836 / 0.34317 |
| loss 最小 / 最大 | 0.27039 / 3.41926 |
| 训练耗时 | 2765.1s（驱动总耗时 2812.5s；start 15:06:20 end 15:53:15） |
| 模型参数 / 显存峰值 | 257,207,808 / 5628.6 MB |
| 输出模型 sha256 | `0f439546a88236924838132b1e967f9a1996c3189707601965566c8c083db833` |
| 样本计数 | sft 363 / light_only 35,325 / decision 241；train_blocks 5,267 |

## 全量 G2 评测结果（60 L0 + 60 L1，预算 480，check_timeout 10s）

| 指标 | T-1602 LITERALWEIGHT | T-1544 PROMPTLOSS（对照） |
|---|---:|---:|
| L0 counts_toward | **58/60** | 57/60 |
| L0 truncated | 2（L0-08-02、L0-08-05） | 3 |
| L1 counts_toward | 60/60 | 60/60 |
| L1 check_pass | **41/60** | 45/60 |
| L1 semantic_ok | **0/60** | 0/60 |
| L1 truncated / timeout | 0 / 2 | 0 / 1 |
| G2 | **FAIL**（L1_pass=False） | FAIL |

- 逐题归因：`semantic_ok=0`、`check_pass_template_constant=41`、`name_error=17`、`type_error=0`、`parse_error=0`、`checker_timeout=2`、`other=0`（合计 60）。
- L1 12 组逐组（semantic/check_pass）：L1-01 0/2、L1-02 0/5、L1-03 0/5、L1-04 0/2、L1-05 0/1、L1-06 0/0、L1-07 0/3、L1-08 0/5、L1-09 0/5、L1-10 0/5、L1-11 0/3、L1-12 0/5。
- L1 `blank_ratio_mean=0.4326`；L0 `blank_ratio_mean=0.424`；loop_ge100=0、empty_code=0。

## 目标组与机制观察

- T-1600 审计把训练族输出与期望同构的组标为 **L1-01、L1-10、L1-11**（15/60 上限）；本次三组 `semantic_ok` 仍全为 0：
  - L1-01：2/5 check_pass，但生成列表是训练模板随机数（如 `[24, 49, 49, 48, 45, 45]`），未复制题面 `[6, 15, 24, 3, 17]`；另 3 题 NameError（`清单`/`样本` 未定义）。
  - L1-10：5/5 check_pass，但代码是训练池中的条件模板（如 `设 值 为 14 ... 打印 值 加 1`），输出 15/13/14 等单行，不是 1..N 累加与校验 5 行。
  - L1-11：3/5 check_pass，代码为无关模板（`设 总 为 20 ...` 等），未复制题面列表。
- L1-08：5/5 check_pass 但 `semantic_ok=0`；本次生成使用训练模板随机操作数（如 L1-08-01 `折算(20, 14)`，非题面 30/12），比较词为“前者大/后者大”；相对 T-1546 STEPS612 的 L1-08-01 曾正确复制 30/12，本次 5× 字面量加权没有保留该复制行为。
- 机制判断：5× 字面量权重对**代码区所有数字/字符串 token**（包括模板自身的随机数字与固定标签）等量放大，模型仍优先固化训练族模板而不是从 `<TASK>` 复制到 `<CODE>`；copy 回路需要的是题面→代码的操作数选择/复制监督，而不是单纯提高代码字面量 token 的 loss 权重。未命中预注册主判据，不追加第二变量。

## 产物与验证

- 评测 JSON：`reports/t1358_literalweight_g2_eval_2026-12.json`（model sha `0f439546a88236924838132b1e967f9a1996c3189707601965566c8c083db833`，data sha `cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620`，L0/L1 各 60 行，G2 重算一致）。
- 训练日志包：`reports/t1358_literalweight_train.log`（含驱动日志、meta、C500 训练原始日志与评测驱动日志；命令含 `--literal-loss-weight 5.0` 与 `--no-loss-mask`）。
- 归因：`scripts/attr_literalweight.py`、`reports/t1358_literalweight_attribution_2026-12.json`、`reports/LITERALWEIGHT失败归因_2026-12.md`。
- 复核：`scripts/verify_literalweight.py --selftest`、`python -m pytest -q tests/test_literal_weight.py`、`python scripts/attr_literalweight.py --selftest`。
- 红线：不改题面/expect/checker/守卫/G2 阈值；未把 L1 题面/expect 注入训练；未启动/解锁 T-0580；未写 token/密钥。