# LightPrism PAIRCAUSAL_MASKDEC 306 步真训与全量评测（T-1839，2027-01c）

- 任务：T-1839（按 T-1837 预注册执行唯一变量 PAIRCAUSAL_MASKDEC；T-1838 实现 mask）
- 机器可读：`reports/paircausal_maskdec_summary_2027-01c.json`、`reports/t1358_paircausal_maskdec_g2_eval_2027-01c.json`、训练日志 `reports/t1358_paircausal_maskdec_train_2027-01c.log`
- 平台：OpenI DEBUG task **987452**（spec 333，C500，DEBUG），torch `2.8.0+metax3.7.1.3`，CUDA 可用；创建后约 6s 进入 RUNNING，任务总时长 **01:46:01**、消耗 **3.4 积分**；完成后已 stop（STOPPED）并 delete（DELETED）
- 结论：**verdict=partial**。G2：L0 counts_toward **60/60**、L1 semantic **21/60**、L1 check_pass **56/60**；三面板：1a micro acc **0.8668**、1b 决策密度 **0.0**、ECE **0.7000**、smoke micro F1 **0.0374**；留出 500 micro F1 **0.0041**（vs MIX2 0.0018，+0.23pp）。不自动解锁 950M。

## 1. 唯一变量与运行期 mask 审计

- 唯一变量 **PAIRCAUSAL_MASKDEC**：只对 4,500 条配对修复行（多 `<CODE>` 块 `sequence_marked`）的决定（decision）/验证（validation）token 置零 loss weight，共 **27,000** 个位置；输入 token 序列、数据和 MIX2 79,311 行监督（含其 79,311 个 `<V:PASS>`）完全不变；其余超参/步数/初始化/阈值/题面/checker/TokenSpace 与 T-1773/T-1819 一致。
- 运行期实际统计（mixed_train meta/log）：`enabled=True`、`pair_rows_seen=4500`、`masked_decision_tokens=18000`、`masked_validation_tokens=9000`、`masked_total=27000`、`expected_ok=True`。
- 输入 provenance：合并数据 83,811 行 `sha256=ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839`（前 79,311 行 MIX2 `b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259`；追加 4,500 行 `ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2`）；留出 500 `eval_pairs.jsonl` `sha256=15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b`；`decisions.jsonl` 241 行 `sha256=c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668`；初始化 slim `MIX2_best.pt` 文件 `sha256=fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860` / `source_sha256=f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7` / step 4900。

## 2. 训练结果（306 步，step 4900 → 5206）

- 训练器耗时 **1861.47s**（wrapper 总耗时 1945.8s）
- loss：first `0.58552` / last `0.17227` / min `0.15386` / mean `0.18900`
- val_loss 最优 **0.17658 @ step 5150**；best `sha256=e02a00ee09c34ac2e602455e39b9dbc20c276411c6c72ad619a201fd42c97d4f`；last `sha256=b0aa85fd276d0d100b2f8f79a394d6b4b2d0ce5ced51b928925b832098825b16`

## 3. 全量 G2（L0 60 + L1 60）

| 指标 | PAIRCAUSAL_MASKDEC 2027-01c | MIX2 基线 | PAIRCAUSAL 2027-01b | 说明 |
|---|---:|---:|---:|---|
| L0 counts_toward | 60/60（100.0% (Wilson 95% 94.0%–100.0%)） | 60/60 | 60/60 | 安全门 ≥51 |
| L1 semantic_ok | 21/60（35.0% (Wilson 95% 24.2%–47.6%)） | 22/60 | 17/60 | 安全门 ≥15；pass 需 ≥25；fail if <20 |
| L1 check_pass | 56/60（93.3% (Wilson 95% 84.1%–97.4%)） | 59/60 | 53/60 | pass 需 ≥52 |

- 预注册判定：**`partial`**（safety_gate_pass=True，pass_conditions={"G2_safety_pass": true, "L1_semantic_ge_25": false, "L1_check_pass_ge_52": true, "edit_f1_improvement_pp_ge_5": false, "ece_worsen_le_0_02": false}）

## 4. 三面板诊断（PAIRCAUSAL_MASKDEC best）

| 面板 | 指标 | PAIRCAUSAL_MASKDEC | PAIRCAUSAL 2027-01b | MIX2 基线 |
|---|---|---:|---:|---:|
| 1a teacher-forced | n / micro acc / macro acc | 2492 / 0.8668 / 0.8820 | 2492 / 0.7195 / 0.7516 | 2492 / 0.866774 / 0.901 |
| 1b free generation | decision token / total token / density | 0 / 4736 / 0.0 | 0 / 5710 / 0.0 | 0 / 4784 / 0.0 |
| 2 验证校准 | n / ECE / Brier(multi) | 30 / 0.7000 / 1.4000 | 30 / 0.7328 / 1.4656 | 30 / 0.6 / 1.2 |
| 3 修复 smoke（60 条） | micro P / R / F1；macro F1 | 0.0202 / 0.2500 / 0.0374；0.0238 | 0.0183 / 0.2500 / 0.0341；0.0241 | 0 / 0 / 0.0；0.0 |

- 1b 合法决策精确匹配率 `None`；2 盲 PASS 21/21、失败召回 0.0、PASS precision 0.3000 / recall 1.0000、ERR=21（仅方向参考）；3 pred ops 840 vs gold 68（matched 17），normalized exact-match 0.0%。
- 1a 分点准确率：{"EDIT": 0.800995, "SAFE": 1.0, "RETRY": 0.880597, "FIX": 1.0, "NEXT": 0.78607, "CTX": 0.781095, "PLAN": 0.925373}；majority micro 0.8668、macro 0.8820；verdict `fail_zero_signal`；minority recall micro 0.0000。
- 三面板 checkpoint `sha256=e02a00ee09c34ac2e602455e39b9dbc20c276411c6c72ad619a201fd42c97d4f`；耗时 285.1s。

## 5. 留出 500 条 `eval_pairs.jsonl` edit-level F1 对照

| 模型 | ckpt sha256 | micro P | micro R | micro F1 | macro F1 |
|---|---|---:|---:|---:|---:|
| PAIRCAUSAL_MASKDEC best | `e02a00ee09c34ac2e602455e39b9dbc20c276411c6c72ad619a201fd42c97d4f` | 0.0024 | 0.0133 | **0.0041** | 0.0015 |
| MIX2 slim 基线（沿用 T-1819 同协议实测） | `fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860` | 0.0011 | 0.0050 | **0.0018** | 0.0008 |
| 差值 | — | — | — | **+0.23 pp** | +0.07 pp |

逐族（PAIRCAUSAL_MASKDEC）：

| 族 | n | micro F1 | macro F1 | exact-match |
|---|---:|---:|---:|---:|
| L1-01 | 100 | 0.0000 | 0.0000 | 0.0% |
| L1-05 | 100 | 0.0000 | 0.0000 | 0.0% |
| L1-09 | 100 | 0.0134 | 0.0076 | 0.0% |
| L1-10 | 100 | 0.0000 | 0.0000 | 0.0% |
| RUNTIME-INDEX | 100 | 0.0000 | 0.0000 | 0.0% |

## 6. 预注册判定与后续动作

- 按预注册判定规则，安全门：L0≥51/60 且 L1 semantic≥15/60 → **通过**；pass 条件逐项：{"G2_safety_pass": true, "L1_semantic_ge_25": false, "L1_check_pass_ge_52": true, "edit_f1_improvement_pp_ge_5": false, "ece_worsen_le_0_02": false}；命中 fail 条件：[]。
- **最终判定：`partial`**；不自动加第二变量、不自动解锁 950M。
- 评测题面/expect/checker/G2 阈值/TokenSpace 均未改；`val_loss` 仅记录；`check_pass` 不等于语义通过。
