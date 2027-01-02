# 留出 500 修复误差解剖（2027-01d / T-1883）

## 结论

- 状态：**blocked**，尚未取得 C500 spec333 + MIX2 slim 的 500 条逐条预测；不伪造数字、不切 V100/高价卡。
- 既有 T-1819 MIX2 基线（仅引用，不是本次新测）：micro F1=0.0018154311649016639，macro F1=0.0008（n=500，eval_pairs sha `15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b`，MIX2 slim sha `fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860`）。
- 既有 T-1839 参考：{"status": "existing_reference_not_new_measurement", "micro_f1": 0.004095213718965959, "macro_f1": 0.0015151515151515152, "source": "G:\\t\\paircausal_run\\results_maskdec\\heldout_500.json"}。
- 复现命令（C500 spec333 容器内）：`python scripts/audit_repair_errors.py --run-c500 --checkpoint /workspace/work/MIX2_best.pt --pairs /workspace/work/eval_pairs.jsonl --light-root /workspace/light_root --details-out /workspace/work/repair_error_predictions_2027-01d.jsonl --measurement-out /workspace/work/repair_error_anatomy_measurement.json`。

## 协议与 provenance

- 协议：`{"checkpoint_kind": "MIX2_best_slim weights-only fp16", "max_new_tokens": 480, "decoding": "greedy", "constrain_structure": true, "force_structure": true, "mask_empty_slots": true, "max_blank_tokens": 2, "max_same_token_run": 0, "prompt_kind": "repair_prefix_continuation (run_diag_c500.repair_prompt_text)"}`
- eval_pairs sha256：`15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b`；MIX2 slim sha256：`fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860`。
- 基线 T-1819：`{"n": 500, "micro_precision": 0.0011090573012939, "micro_recall": 0.005, "micro_f1": 0.0018154311649016639, "macro_f1": 0.0008, "source": "reports/paircausal_summary_2027-01b.json -> paired_eval.mix2_baseline_*", "tolerance_abs": 0.001, "tolerance_rule": "优先要求逐位一致（abs diff <= 1e-12）；若因 C500 greedy/算子非确定性出现偏差，仅当 |diff| <= 0.001 记为 within_tolerance，并原样报告 exact 与 diff，不静默接受更大差异。"}`

## 失败类型分解与 Top 失败样本

- 待 C500 实测采集后填充（当前 blocked）。

## 修复数据/课程建议（不改评测集/阈值）

- 优先补 v2 风格的『失败 pre → 决策 → 修复 post』短序列（见 T-1885 外部数据 3,000 对，不自动生效）；重点先解决空代码/无 edit/结构截断，再优化 op 类型与过度编辑。
- 下一单变量预注册前必须先看这里的失败类别占比与 by_family；不把本报告当作 pass/go 或 950M 解锁。
- 不变量：`{"no_eval_or_threshold_modified": true, "large_predictions_not_in_git": true, "no_training": true, "no_v100_or_high_cost_fallback": true}`
