# 验证校准 ECE 诊断与温度缩放探测（2027-01d / T-1884）

## 结论

- 状态：**blocked**，尚未取得 C500 spec333 + MIX2 slim 的 30 条验证探针 softmax/标签；不伪造数字、不切 V100/高价卡。
- 既有 MIX2 面板 2 参考（仅引用，不是新测）：n=30，ECE=0.6，Brier=1.2，盲 PASS=18，失败召回=0.0，标签分布={'PASS': 12, 'ERR=RUNTIME': 0, 'ERR=CHECKER_FAIL': 18}。
- 复现命令（C500 spec333 容器内）：`python scripts/audit_validation_calibration.py --run-c500 --checkpoint /workspace/work/MIX2_best.pt --l1 data/eval/ladder/L1.json --light-root /workspace/light_root --measurement-out /workspace/work/validation_calibration_measurement.json`。

## 协议与 provenance

- 协议：`{"probe_source": "data/eval/ladder/L1.json 前 30 题（与 T-1804/2027-01 面板 2 同口径）", "checkpoint_kind": "MIX2_best_slim weights-only fp16", "max_new_tokens": 480, "decoding": "greedy", "constrain_structure": true, "force_structure": true, "max_blank_tokens": 2, "max_same_token_run": 0, "validation_classes": ["PASS", "ERR=RUNTIME", "ERR=CHECKER_FAIL"], "split_rule": "按 probe id 排序：偶数索引(0,2,..)=dev，奇数索引(1,3,..)=cal；两侧 id 不相交且固定", "temperature_fit": "仅在 dev 上最小化 3 类 NLL 的单一标量 T>0（log 网格 + 三分搜索）；cal 不参与拟合"}`
- MIX2 slim sha256：`fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860`；L1 sha256：`512b529abb678101c1d677aa66ea5494861df402351219c34632024637d6a9ca`；既有 MIX2 ECE 目标：`0.6`（容差 0.001）。


## 不变量与边界

- `{"no_g2_threshold_or_prompt_checker_modified": true, "temperature_fit_uses_dev_labels_only": true, "split_fixed_and_disjoint": true, "no_training": true, "no_v100_or_high_cost_fallback": true, "no_pass_or_go_verdict": true}`
- 本报告不写 pass/go 结论；温度缩放结果只是校准诊断证据，不是正式最终结果，不自动成为训练变量。
