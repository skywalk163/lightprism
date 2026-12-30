# COPYLOSS 短解真训（T-1701，306 步，G2 FAIL）

## 结论

- 按 T-1700 预注册执行唯一变量：**`--copy-loss-weight 5.0`**（只对 `<CODE>` 中完整字面量文本确实出现在 `<TASK>` 题面的数字/字符串 token 加权 5.0×；模板常量保持 1.0；控制 token 0.35）；C 数据/底座/306 步/seed/其余超参/评测全部固定，`--literal-loss-weight 1.0`、`--no-loss-mask`。
- 结果：L0 `counts_toward` = **58/60**（truncated 2：`L0-08-04`、`L0-08-05`）；L1 `semantic_ok` = **0/60**（`check_pass` = **42/60**，timeout 0，truncated 0）；**G2 FAIL**（L0 ≥51/60 通过，L1 ≥15/60 未达）。
- 预注册失败处置：按真实结果 FAIL，不追加第二变量、不调阈值/补步数；先完整归因，再决定下一步。

## 预注册与固定基线

- 预注册：`reports/下一单变量训练预注册_COPYLOSS_2026-12.md`（T-1700）。
- 数据：C 数据 `/home/lightprism/cdata_work/data/cdata/translation_tasks.jsonl`，35,325 行，sha256 `b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef`；decisions 241 行 sha256 `c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668`。
- 底座：`/home/lightprism/t1358_data/model_fp16_nop.pt`，step=3663，sha256 `c5ec3971bba8981716944e17aafaf27e688e07de125ac77c98ecff819cda055c`。
- 训练命令（C500 OpenI 智能体环境，MetaX C500 64GB，AMP bf16）：
  ```
  /opt/conda/bin/python -m lightprism.demo.train_demo --config configs/300m.json --steps 3969 \
    --seq-len 1024 --batch-size 4 --grad-accum 16 \
    --data-dir /home/lightprism/cdata_work/data/cdata \
    --out-dir /home/lightprism/copyloss_work/out/COPYLOSS \
    --resume /home/lightprism/t1358_data/model_fp16_nop.pt \
    --prompt-style task --structure-weight 0.3 --no-loss-mask \
    --literal-loss-weight 1.0 --copy-loss-weight 5.0 \
    --device cuda --amp auto --activation-checkpointing \
    --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 --keep-best 0 --keep-last 1
  ```
- 训练器实现：新增 `--copy-loss-weight`（默认 1.0=旧行为）；`<TASK>…</TASK>` 提取题面，`<CODE>…</CODE>` 内数字字面量按独立数字边界、引号字符串按引号内完整内容判断是否出现在题面，仅命中者加权；meta 记录 `copy_loss_weight=5.0`、`copy_literal_tokens=334,255`、`copy_literal_token_ratio=0.061376`（6.14%）。

## 训练过程摘要

| 项 | 值 |
|---|---:|
| 步数 | 306（step 3664 → 3969；底座 step=3663） |
| token 数 | 20,054,016（batch 4 × seq 1024 × grad_accum 16 × 306） |
| loss（step 3664 → 3969） | 3.52021 → 0.32161 |
| 306 步 loss 均值 / 末 50 步均值 | 0.76735 / 0.34047 |
| loss 最小 / 最大 | 0.26782 / 3.52021 |
| 训练耗时 | 2656.8s（trainer）；驱动总耗时 2721.5s（end 20:00:59） |
| 输出模型 sha256 | `621dd35909e822d9a30fe575a205753368a0d1d6d7d8a3b5884ae8dcf1fd766e` |

## 全量 G2 评测结果（60 L0 + 60 L1，预算 480，check_timeout 10s）

| 指标 | T-1701 COPYLOSS | T-1605 CDATA（对照） | T-1602 LITERALWEIGHT（对照） |
|---|---:|---:|---:|
| L0 counts_toward | **58/60** | 60/60 | 58/60 |
| L0 truncated | 2 | 0 | 2 |
| L1 counts_toward | 60/60 | 60/60 | 60/60 |
| L1 check_pass | **42/60** | 46/60 | 41/60 |
| L1 semantic_ok | **0/60** | 0/60 | 0/60 |
| L1 truncated / timeout | 0 / 0 | 0 / 0 | 0 / 2 |
| G2 | **FAIL**（L1_pass=False） | FAIL | FAIL |

- 逐题归因：`semantic_ok=0`、`check_pass_template_constant=42`、`name_error=12`、`type_error=4`、`parse_error=1`、`checker_timeout=0`、`other=1`（IndexError，合计 60）。
- L1 12 组逐组（semantic/check_pass）：L1-01 0/4、L1-02 0/5、L1-03 0/4、L1-04 0/0、L1-05 0/5、L1-06 0/5、L1-07 0/0、L1-08 0/5、L1-09 0/4、L1-10 0/1、L1-11 0/4、L1-12 0/5。
- L0 `blank_ratio_mean=0.4141`；L1 `blank_ratio_mean=0.4296`；loop_ge100=0、empty_code=0。

## 目标组与机制观察

- **L1-05**：`check_pass` 5/5；L1-05-02/03/04 输出标签序列与人数，但 `分数表` 仍是训练模板常量（如 L1-05-02 题面 `95、75、45`，生成 `[96, 54, 88]`；L1-05-03 题面 `55、35、5`，生成 `[54, 54, 68]`），未复制题面操作数，semantic 仍 0。
- **L1-09**：`check_pass` 4/5（1 题 IndexError）；生成的 `清单` 仍是训练模板随机列表（如 `[56,16,39,48,38,48]`），不是题面 `[1,46,48,10,50]` 等，semantic 0。
- **L1-01**：`check_pass` 4/5（1 题 ParseError）；输出模板标量/循环，未处理题面列表；L1-10 1/5、L1-11 4/5；L1-08 5/5 仍用模板值。所有目标组 semantic 均 0。
- 机制判断：COPYLOSS 将 6.14% token 加权，但模型仍选择并复述训练族模板常量，而不是从 `<TASK>` 复制操作数；单纯 token loss 加权（无论全字面量还是题面内字面量）都不足以教会“按题面条件化复制”，且 `copy-check_pass` 较 CDATA 的 46 反而降到 42（L1-01/03/04/09/10 下降）。需要下一阶段从**数据/训练目标结构**入手（例如显式复制监督/多骨架样本/课程或解码约束），不继续在同一权重上微调。

## 归因产物与验证

- 评测 JSON：`reports/t1358_copyloss_g2_eval_2026-12.json`（data sha `b33d779...`，model sha `621dd359...`，L0/L1 各 60 行，G2 重算一致）。
- 训练日志包：`reports/t1358_copyloss_train.log`（含驱动/meta/C500 原始日志/评测日志，含 `--literal-loss-weight 1.0`、`--copy-loss-weight 5.0`、`--no-loss-mask`、`T-1701`、`COPYLOSS`）。
- 归因：`scripts/attr_copyloss.py`、`reports/t1358_copyloss_attribution_2026-12.json`、`reports/COPYLOSS失败归因_2026-12.md`。
- 复核：`scripts/verify_copyloss.py --selftest`、`python -m pytest -q tests/test_copy_loss.py`、`python scripts/attr_copyloss.py --selftest`、`python -m pytest -q tests/test_copyloss_artifacts.py`。
- 红线：不改题面/expect/checker/守卫/G2 阈值；未把 L1 题面/expect 注入训练；未启动/解锁 T-0580；未写 token/密钥。

## 下一步建议（新单变量，另行预注册）

- 暂停继续调 loss 权重（T-1602 全字面量 5× 与 T-1701 题面内字面量 5× 均 semantic 0）。
- 建议先做**训练族多骨架/多常量数据卡**（C2）：为 L1-01/05/09/10 四个全指定组生成**多套不同代码骨架与变量名、且操作数与题面严格一一对应**的训练族；同一题面/骨架族下覆盖更多随机操作数组合，减少模型记忆模板常量的可能，并保持 24 族/行数/复用/decisions 不变。数据卡审计通过后再单独预注册训练。