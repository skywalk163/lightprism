# LightPrism MIX2 best 三面板诊断与归因判定（T-1770，2026-12）

- 任务：T-1770（MIX2 best 三面板诊断与归因判定，短 GPU / 不训练）
- 平台：Linux 7.1.1 x86_64 CPU；命令：`python scripts/run_diag_l1_breakdown.py`；耗时：0.458s
- checkpoint：`/home/lightprism/exp_work/out/MIX2/best.pt`；期望 sha256 `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`；文件存在：False；实测 sha：未读取；校验：False
- 探针：30 题（L1 前 30）；set sha `fa6315a51e56eed873a7c6fc91e1828a02f1d375606a4dd9c13247b320ce431c`；source sha `512b529abb678101c1d677aa66ea5494861df402351219c34632024637d6a9ca`；decode config sha `e4cc03b1925e714f00aac540700b1a36f103c53fe4e48aef04fdfd33df8f00fa`
- 复用评测：`/home/workbuddy/dswork/wt1770/reports/t1358_mix2_g2_eval_2026-12.json`（MIX2 归档全量 G2，model sha `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`，匹配：True）

> 环境说明：本机/C500 未挂载 `/home/lightprism/exp_work/out/MIX2/best.pt`，未重新加载权重推理；面板 1b/2 复用归档的 MIX2 评测行（同 checkpoint sha、冻结探针前 30 题），面板 1a/3 如实记为 unavailable，绝不伪造数字。

## 三面板主表

| 面板 | 指标 | 数值 | 说明 |
|---|---|---:|---|
| 1a teacher-forced | n / micro acc / verdict | 0 / 0.0 / low_power | unavailable；本环境无 MIX2 best.pt 且无逐决策点 teacher-forced 预测表；未用运行时观测标签冒充模型预测，1a 记为 unavailable/unknown |
| 1b 自由生成 | 决策 token 数 / 总 token | 0 / 4784 | 子词 token 口径 |
| 1b 自由生成 | 决策密度 pooled / per-task | 0.0 / 0.0 | 与 T-1768 同口径 |
| 1b 自由生成 | 合法决策率 / 精确匹配率 | None / None | 无真值决策序列时 null，不编造 |
| 1a↔1b 对照 | contrast | `n/a` | 1a 未测，不做“会读不会吐”强判 |
| 2 验证校准 | n / n_with_probs | 30 / 0 | 无概率字段 |
| 2 验证校准 | 标签分布 | `{"PASS": 12, "ERR=RUNTIME": 0, "ERR=CHECKER_FAIL": 18}` | 语义/检查结果推导 |
| 2 验证校准 | 预测分布 | `{"PASS": 30}` | 生成文本最后一个 `<V:…>` |
| 2 验证校准 | ECE / Brier(multi) / Brier(PASS) | None / None / None | 无概率→null，不伪造 |
| 2 验证校准 | 盲 PASS 率(失败分母) / 失败召回 | 1.0 / 0.0 | 盲 PASS 18/18 |
| 2 验证校准 | PASS precision / recall | 0.4 / 1.0 | TP 12 / pred 30 / gold 12 |
| 2 验证校准 | err_total / err_reliability | 18 / 仅方向参考 | ERR<50 仅方向参考 |
| 3 修复 edit-F1 | n / micro_f1 / macro_f1 | 0 / None / None | unavailable；smoke 配对 60 条 |

## 面板 1a 逐点明细（T-1769 探针审计 + 1a 当前状态）

- 1a 状态：**unavailable**；低样本点：[]；原因：本环境无 MIX2 best.pt 且无逐决策点 teacher-forced 预测表；未用运行时观测标签冒充模型预测，1a 记为 unavailable/unknown

T-1769 审计（`reports/probe_power_audit_2026-12.json`）结论：**probe_power_insufficient**；flags=`{"any_support_lt_20": true, "any_majority_ge_90pct": true, "any_wilson_width_gt_20pp": true, "any_minority_support_lt_30": true}`。

## 预注册归因判定（T-1768 §2 判定树）

- 触发项（按优先级）：**["probe_power_insufficient"]**
- 结论枚举：**["probe_power_insufficient"]**
  - `probe_power_insufficient`：T-1769 审计判定 probe_power_insufficient; 存在 support<20 的 low_power 决策点; 存在多数类占比 >=90% 的决策点; 存在 Wilson 95% 区间宽 >20pp 的决策点

### 各结论引用数字与区间

- `probe_power_insufficient`（优先级 1）：由 T-1769 审计独立触发——241 条/1,456 个决策 token/7 点/15 类；FIX n=10 low_power（<20）；SAFE 多数类 100%、EDIT 95.9%、PLAN 92.5%、CTX 91.3%、RETRY 90.9% 均 ≥90%；FIX Wilson 95% 宽度 27.8pp >20pp。
- 面板 2 方向性观察（ERR=18<50，仅方向参考）：盲 PASS 18/18=1.0；PASS precision 0.4；但 n_with_probs=0，ECE/Brier 不可得，不写 validation_signal_problem 为已确认。
- 面板 3：n=0（未测，缺 generated_post_code），不参与 missing_edit_supervision 判定。
- 面板 1a：unavailable，不以 unknown 写成 pass，也不据此判 capacity_300m_insufficient。

### 下一步（单变量）

- 按优先级 1：先按 T-1769 均衡扩充探针集（少数类补到 ≥30 条/点，零支撑项如实保留 low_power）并重算 1a；不改模型、不训练。
- T-1769 已生成 `data/runtime/decisions_probe_balanced.jsonl`（402 行，sha 见审计 JSON）；后续在可用 C500 环境加载 MIX2 best.pt 产 1a 预测表与 3 的 generated_post_code 后再复测。

## 未测/对照与诚实边界

- 未测面板：['1a_decision_teacher_forced', '3_repair_edit_f1']
- 对照模型：MIX3FIX / COPYFT 未测（本环境无 checkpoint，不编造对照数字）。
- checkpoint 文件存在时脚本强制校验 sha256=`f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`；本报告 未 加载权重推理。
- 不训练、不改模型权重/评测题面/expect/checker/G2 阈值；不把 `check_pass` 当语义通过；不把 unknown/low_power 写成 pass。

> AI生成
