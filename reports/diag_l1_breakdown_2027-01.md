# LightPrism MIX2 best 三面板真机诊断与归因判定（T-1804，2027-01）

- 任务：T-1804（MIX2 best(slim) 三面板真机诊断（C500 真实加载权重推理 / 不训练））
- 平台：Linux 5.15.0-46-generic x86_64 cuda；命令：`python scripts/run_diag_c500.py --checkpoint /workspace/work/MIX2_best.pt ...（见 /workspace/work/t1804.log）`；耗时：2.326s
- checkpoint：`/workspace/work/MIX2_best.pt`；期望 sha256 `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`；文件存在：True；实测 sha：fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860；校验：True；provenance：weights-only slim（文件 sha `fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860`，source_sha256 `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`，step 4900，slim=True）
- 探针：30 题（L1 前 30）；set sha `fa6315a51e56eed873a7c6fc91e1828a02f1d375606a4dd9c13247b320ce431c`；source sha `512b529abb678101c1d677aa66ea5494861df402351219c34632024637d6a9ca`；decode config sha `e4cc03b1925e714f00aac540700b1a36f103c53fe4e48aef04fdfd33df8f00fa`
- 复用评测：`/workspace/work/t1804_eval_probe_2027-01.json`（MIX2 归档全量 G2，model sha `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`，匹配：True）

> 环境说明：本报告在 C500 上真实加载 weights-only slim `MIX2_best.pt` 重新推理；面板 1a 来自 teacher-forced 决策预测表，面板 1b/2 来自 30 题真实贪心生成与 `<V:…>` 位置概率，面板 3 来自 60 条 smoke 配对真实续写生成的 `generated_post_code`；未测项如实 unavailable。

## 三面板主表

| 面板 | 指标 | 数值 | 说明 |
|---|---|---:|---|
| 1a teacher-forced | n / micro acc / verdict | 2492 / 0.8667736757624398 / fail_zero_signal | measured；实测 |
| 1b 自由生成 | 决策 token 数 / 总 token | 0 / 4784 | 子词 token 口径 |
| 1b 自由生成 | 决策密度 pooled / per-task | 0.0 / 0.0 | 与 T-1768 同口径 |
| 1b 自由生成 | 合法决策率 / 精确匹配率 | None / None | 无真值决策序列时 null，不编造 |
| 1a↔1b 对照 | contrast | `n/a` | 1a 已实测，1b 为贪心生成统计 |
| 2 验证校准 | n / n_with_probs | 30 / 30 | 概率来自 <V:…> logits softmax |
| 2 验证校准 | 标签分布 | `{"PASS": 12, "ERR=RUNTIME": 0, "ERR=CHECKER_FAIL": 18}` | 语义/检查结果推导 |
| 2 验证校准 | 预测分布 | `{"PASS": 30}` | 生成文本最后一个 `<V:…>` |
| 2 验证校准 | ECE / Brier(multi) / Brier(PASS) | 0.6 / 1.2 / 0.6 | 无概率→null，不伪造 |
| 2 验证校准 | 盲 PASS 率(失败分母) / 失败召回 | 1.0 / 0.0 | 盲 PASS 18/18 |
| 2 验证校准 | PASS precision / recall | 0.4 / 1.0 | TP 12 / pred 30 / gold 12 |
| 2 验证校准 | err_total / err_reliability | 18 / 仅方向参考 | ERR<50 仅方向参考 |
| 3 修复 edit-F1 | n / micro_f1 / macro_f1 | 60 / 0.0 / 0.0 | measured；smoke 配对 60 条 |

## 面板 1a 逐点明细（T-1769 探针审计 + 1a 当前状态）

- 1a 状态：**measured**；低样本点：[]；原因：无

T-1769 审计（`reports/probe_power_audit_2026-12.json`）结论：**probe_power_insufficient**；flags=`{"any_support_lt_20": true, "any_majority_ge_90pct": true, "any_wilson_width_gt_20pp": true, "any_minority_support_lt_30": true}`。

## 预注册归因判定（T-1768 §2 判定树）

- 触发项（按优先级）：**["probe_power_insufficient", "validation_signal_problem", "missing_edit_supervision"]**
- 结论枚举：**["probe_power_insufficient", "validation_signal_problem", "missing_edit_supervision"]**
  - `probe_power_insufficient`：T-1769 审计判定 probe_power_insufficient; 存在 support<20 的 low_power 决策点; 存在多数类占比 >=90% 的决策点; 存在 Wilson 95% 区间宽 >20pp 的决策点
  - `validation_signal_problem`：ECE=0.6 Brier=1.2 blind_pass=1.0 failure_recall=0.0; err_total=18 (仅方向参考)
  - `missing_edit_supervision`：panel3 n=60 micro_f1=0.0 normalized_exact_match_rate=0.0

### 各结论引用数字与区间

- `probe_power_insufficient`（优先级 1）：由 T-1769 审计独立触发——241 条/1,456 个决策 token/7 点/15 类；FIX n=10 low_power（<20）；SAFE 多数类 100%、EDIT 95.9%、PLAN 92.5%、CTX 91.3%、RETRY 90.9% 均 ≥90%；FIX Wilson 95% 宽度 27.8pp >20pp。
- 面板 2 方向性观察（ERR=18，仅方向参考）：n_with_probs=30；盲 PASS 18/18=1.0；PASS precision 0.4；ECE=0.6，Brier=1.2。
- 面板 3：n=60，micro_f1=0.0，macro_f1=0.0，normalized_exact_match_rate=0.0。
- 面板 1a：measured，n=2492，micro_acc=0.8667736757624398，majority_baseline_macro=0.8820184790334044，verdict=fail_zero_signal，low_power_points=[]。

### 下一步（按预注册）

- 本卡只做真机诊断（不训练、不改题面/checker/TokenSpace）；后续按 `lightprism-c500` 预注册卡执行。
- 面板 1a 使用 `data/runtime/decisions_probe_balanced.jsonl`（402 行，T-1769 均衡扩充探针）；面板 2 概率来自 `<V:…>` 位置 logits 在 3 个可观测验证码上的 softmax。

## 未测/对照与诚实边界

- 未测面板：[]
- 对照模型：MIX3FIX / COPYFT 未测（本环境无 checkpoint，不编造对照数字）。
- checkpoint 文件存在时脚本强制校验 sha256=`f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`；本报告 已 加载权重推理。
- 不训练、不改模型权重/评测题面/expect/checker/G2 阈值；不把 `check_pass` 当语义通过；不把 unknown/low_power 写成 pass。

> AI生成
