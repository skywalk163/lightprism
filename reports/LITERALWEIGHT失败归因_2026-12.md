# LITERALWEIGHT 失败归因（T-1602，零训练）

## 结论

- 模型 sha256：`0f439546a88236924838132b1e967f9a1996c3189707601965566c8c083db833`；数据 sha256：`cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620`。
- G2：L0 `counts_toward` = **58/60**（truncated 2），L1 `semantic_ok` = **0/60**（check_pass 41，timeout 2，truncated 0）；G2 **FAIL**。
- 逐题归因分类：`semantic_ok`=0、`check_pass_template_constant`=41、`name_error`=17、`type_error`=0、`parse_error`=0、`checker_timeout`=2、`other`=0。
- 目标组（T-1600 训练族同构上限）：L1-01 semantic=0/5 check_pass=2/5 align=match_stdout 数字命中行=3；L1-10 semantic=0/5 check_pass=5/5 align=match_stdout 数字命中行=5；L1-11 semantic=0/5 check_pass=3/5 align=match_expect_prompt_underspecified 数字命中行=0。
- 若未过 G2：按 T-1601 预注册失败处置，不临时追加第二变量；下一步按 T-1600 结论做 C 数据卡（修 L1-05 标签、L1-09 输出顺序、补可达族训练）并单独预注册。

## L1 逐组归因

| 组 | spec_status | train_alignment | semantic_ok | check_pass | 主要错误 | 数字命中行数 |
|---|---|---|---:|---:|---|---:|
| L1-01 | `fully_specified` | `match_stdout` | 0/5 | 2/5 | NameError:3 | 3 |
| L1-02 | `missing_operand` | `None` | 0/5 | 5/5 | — | 0 |
| L1-03 | `underspecified_output_or_label` | `None` | 0/5 | 5/5 | — | 5 |
| L1-04 | `underspecified_output_or_label` | `None` | 0/5 | 2/5 | NameError:3 | 5 |
| L1-05 | `fully_specified` | `label_mismatch` | 0/5 | 1/5 | NameError:2, _Timeout:2 | 3 |
| L1-06 | `missing_operand` | `None` | 0/5 | 0/5 | NameError:5 | 0 |
| L1-07 | `underspecified_output_or_label` | `None` | 0/5 | 3/5 | NameError:2 | 1 |
| L1-08 | `underspecified_output_or_label` | `None` | 0/5 | 5/5 | — | 5 |
| L1-09 | `fully_specified` | `order_mismatch` | 0/5 | 5/5 | — | 4 |
| L1-10 | `fully_specified` | `match_stdout` | 0/5 | 5/5 | — | 5 |
| L1-11 | `underspecified_output_or_label` | `match_expect_prompt_underspecified` | 0/5 | 3/5 | NameError:2 | 0 |
| L1-12 | `missing_operand` | `None` | 0/5 | 5/5 | — | 0 |

## L0 摘要

- counts_toward 58/60，truncated 2 (L0-08-02, L0-08-05)，loop_ge100 0，empty_code 0，blank_ratio_mean 0.424。

## 训练日志证据

- 日志存在=True，含 `--literal-loss-weight`/5.0=True，含 `--no-loss-mask`=True，末步=3950，末 loss=0.1861。

## 与 T-1600 审计对齐

- 严格题面可推导上限 20/60；训练族同构组 L1-01, L1-10, L1-11；fully_specified=L1-01, L1-05, L1-09, L1-10；underspecified=L1-03, L1-04, L1-07, L1-08, L1-11；missing_operand=L1-02, L1-06, L1-12。
- 不改题面/expect/checker/守卫/G2 阈值；不把 L1 题面注入训练；不解锁 T-0580。
