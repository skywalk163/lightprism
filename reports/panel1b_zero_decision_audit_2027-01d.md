# 面板 1b 自由生成零决策审计（2027-01d / T-1882）

## 结论

**主根因（静态可确认）**：prompt_not_requesting_decisions + generation_constraint_not_forcing_decision_first。

静态可确认：panel1b 的 prompt 是纯任务文本、没有要求输出 <D:...>；约束状态机在 </TASK> 后允许直接选 <CODE>，一旦模型首 token 选 <CODE>，后续状态只允许 </CODE>，决策 token 在结构上不可能再出现。训练/概率因素（数据占比、首 token logit 偏低）尚需 C500 受控对比实测，不写成已证实。

**未声称**：不把静态推测写成实测；不声称已修改 checker/题面/阈值；不声称 950M 已解锁。

## 静态审计证据

- panel1b 入口：`scripts/run_diag_c500.py::run_probe_eval`；prompt 构造：<TASK> + task['prompt'] + </TASK>（gen.generate(prompt) 内部包装，无额外决策指令）；解码：`{"max_new_tokens": 480, "decoding": "greedy", "temperature": 0.0, "constrain_structure": true, "force_structure": true, "max_blank_tokens": 2, "max_same_token_run": 0, "stop_after_validation": true}`。
- L1 题面：n=60，含决策指令/字面 `<D:` 的题数=0/0。
- `decisions_probe_balanced.jsonl`：n=402，带决策 token 的记录=402；仅用于面板 1a teacher-forced 决策预测；面板 1b 不读取此文件。
- 训练模板：决策序列 `</TASK>\n<D:...>`=True；配对序列 TASK→决策→CODE=True；smoke 带决策=60/60。
- 约束状态机：</TASK> / <D:…> / <V:…> 之后允许『尚未出现的决策 token』与 <CODE>；force_structure 用白名单 _only_allow，既不强制先决策，也允许直接选 <CODE>（after_task_allows_decisions_and_code=True，max_blank_tokens=2）。

## 已有公开基线（沿用报告数字，不当作本次新测）

- 来源：`G:\dswork\duan-light-merge\.worktrees\scnet-win\T-1882\reports\diag_l1_breakdown_2027-01.json`（sha256 `89e365b6ccaf6adce9fde1c349869b3764659f8c2b352f69bf3caf0b24fc2ddf`）
- panel1b：n=30，total_tokens=4784，decision_token_count=0，decision_density_pooled=0.0。

## 根因分类

| 分类 | 状态 | 证据 |
| --- | --- | --- |
| `prompt_not_requesting_decisions` | static_confirmed | L1 共 60 题，prompt 含决策指令/字面 <D: 的题数为 0/0；panel1b 直接把 task['prompt'] 喂给 gen.generate，无任何『先输出 <D:...>』要求。 |
| `generation_constraint_does_not_force_decision_first` | static_confirmed | tokenizer.allowed_next 在 </TASK> 后返回全部未出现决策 token + <CODE>；infer_demo._force_structural_progress 只做白名单 _only_allow，不会在 </TASK> 后强制先出决策；因此模型第一步若选 <CODE>，进入 <CODE> 状态后只能输出 </CODE>，决策 token 被状态机挡住，必然 0 决策。 |
| `training_missing_or_distribution_mismatch` | hypothesis_requires_measurement | 训练模板确实含 <TASK>task</TASK>\n<D:...>... 的决策/配对序列（decision_newline=True, pair_task_then_decisions=True, smoke_with_decision=60/60），但 MIX2 训练混合中普通 task→<CODE> 样本也很多；L1 题面自由生成时首个 allowed 控制 token 的分布是否偏向 <CODE> 需实机 logits 验证。 |
| `probability_low_at_first_allowed_token` | hypothesis_requires_measurement | teacher-forced 1a 准确率 0.8668 是在已给出前序上下文的决策序列上测的；自由生成首 token 没有决策上下文，概率是否低需 C500 受控对比（原始 vs 明确要求）记录。 |

## 修复建议

- **P0**：评测 prompt 显式要求先输出决策/验证再输出代码（不改题面/checker/G2 阈值，仅改变评估输入），作为受控对比的 experimental arm；观察决策 token 命中率是否从 0 变正。
- **P0**：在诊断解码器加『</TASK> 后至少先输出 1 条合法 <D:...>』的约束开关（仅诊断用，默认关闭），区分『模型不想出决策（概率问题）』与『状态机允许跳过决策（约束问题）』。
- **P1**：若受控对比证明 prompt 可唤醒决策，则在下一单变量预注册中把『自由生成训练/评测任务模板统一为 TASK → 决策 → CODE → V』列为候选变量；否则优先补数据/课程，不直接改 G2 阈值。
- **P1**：保留 1a teacher-forced 与 1b free-generation 双面板口径，不把 1a 0.8668 当成自由生成能力。

## C500 受控对比（原始 prompt vs 明确要求先决策再代码 prompt）

- 状态：**blocked / 未测量**（not_run_static_only）。
- 原因：本轮 C500 spec333 任务排队/尚未取得可用于 30 条探针对比的实机测量；不伪造数字，不切 V100/高价卡。
- 复现命令（C500 spec333 容器内）：`python scripts/audit_panel1b.py --run-c500 --checkpoint /workspace/work/MIX2_best.pt --light-root /workspace/light_root --measurement-out /workspace/work/panel1b_measurement.json`。
