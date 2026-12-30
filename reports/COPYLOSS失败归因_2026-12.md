# COPYLOSS 失败归因（T-1701，零训练）

## 结论

- 模型 sha256：`621dd35909e822d9a30fe575a205753368a0d1d6d7d8a3b5884ae8dcf1fd766e`；数据 sha256：`b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef`。
- G2：L0 `counts_toward` = **58/60**（truncated 2），L1 `semantic_ok` = **0/60**（check_pass 42，timeout 0，truncated 0）；G2 **FAIL**。
- 逐题归因分类：`semantic_ok`=0、`check_pass_template_constant`=42、`name_error`=12、`type_error`=4、`parse_error`=1、`checker_timeout`=0、`other`=1。
- 目标组：L1-01 semantic=0/5 check_pass=4/5 spec=fully_specified align=match_stdout 数字命中行=4；L1-05 semantic=0/5 check_pass=5/5 spec=fully_specified align=label_mismatch 数字命中行=5；L1-09 semantic=0/5 check_pass=4/5 spec=fully_specified align=order_mismatch 数字命中行=4；L1-10 semantic=0/5 check_pass=1/5 spec=fully_specified align=match_stdout 数字命中行=5；L1-11 semantic=0/5 check_pass=4/5 spec=underspecified_output_or_label align=match_expect_prompt_underspecified 数字命中行=2。
- 若未过 G2：按 T-1700 预注册失败处置，不临时追加第二变量；先完整归因再决定下一单变量。

## L1 逐组归因

| 组 | spec_status | train_alignment | semantic_ok | check_pass | 主要错误 | 数字命中行数 |
|---|---|---|---:|---:|---|---:|
| L1-01 | `fully_specified` | `match_stdout` | 0/5 | 4/5 | ParseError:1 | 4 |
| L1-02 | `missing_operand` | `None` | 0/5 | 5/5 | — | 0 |
| L1-03 | `underspecified_output_or_label` | `None` | 0/5 | 4/5 | NameError:1 | 5 |
| L1-04 | `underspecified_output_or_label` | `None` | 0/5 | 0/5 | NameError:5 | 5 |
| L1-05 | `fully_specified` | `label_mismatch` | 0/5 | 5/5 | — | 5 |
| L1-06 | `missing_operand` | `None` | 0/5 | 5/5 | — | 0 |
| L1-07 | `underspecified_output_or_label` | `None` | 0/5 | 0/5 | NameError:5 | 1 |
| L1-08 | `underspecified_output_or_label` | `None` | 0/5 | 5/5 | — | 5 |
| L1-09 | `fully_specified` | `order_mismatch` | 0/5 | 4/5 | IndexError:1 | 4 |
| L1-10 | `fully_specified` | `match_stdout` | 0/5 | 1/5 | TypeError:4 | 5 |
| L1-11 | `underspecified_output_or_label` | `match_expect_prompt_underspecified` | 0/5 | 4/5 | NameError:1 | 2 |
| L1-12 | `missing_operand` | `None` | 0/5 | 5/5 | — | 0 |

## L0 摘要

- counts_toward 58/60，truncated 2 (L0-08-04, L0-08-05)，loop_ge100 0，empty_code 0，blank_ratio_mean 0.4141。

## 训练日志证据

- 日志存在=True，含 `--literal-loss-weight`/1.0=True，含 `--no-loss-mask`=True，末步=3950，末 loss=0.19297。

## 与 T-1600/T-1603 审计对齐

- T-1600：严格题面可推导上限 20/60；fully_specified=L1-01, L1-05, L1-09, L1-10；underspecified=L1-03, L1-04, L1-07, L1-08, L1-11；missing_operand=L1-02, L1-06, L1-12。
- T-1603：verdict=pass，C 数据 sha=b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef，changed_rows=2943，修复族={'F04': {'family': '列表倒序求和加总和', 'eval_group': 'L1-09', 'verify_pass': 330}, 'F07': {'family': '评级分档条件函数', 'eval_group': 'L1-05', 'verify_pass': 330}}。
- 不改题面/expect/checker/守卫/G2 阈值；不把 L1 题面注入训练；不解锁 T-0580。
