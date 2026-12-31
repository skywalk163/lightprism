# LightPrism lightprism-next 系列小结（2026-12）

本页汇总 `lightprism-next` 系列（T-1768~T-1779）的实际结果、引用文件与诚实边界。
所有数字以仓内报告/JSON 为准，未完成项如实标注，不把 `unknown`/`no-go`/`blocked` 写成 `pass`/`go`。

## 1. 结果总表

| 任务 | 主题 | 实际结果（数字） | 仓内证据 |
|---|---|---|---|
| T-1768 | 三面板诊断协议（零训练） | 冻结 30 题探针（L1 前 30）；三面板定义/公式/判定树落地；15 passed | `reports/DIAG协议_2026-12.md`、`scripts/diag_l1_breakdown.py` |
| T-1769 | 探针判别力审计与均衡扩充（零训练） | 241 条记录 / 1,456 决策 token / 7 点 / 15 类；FIX n=10 `low_power`；SAFE 多数类 100%、EDIT 95.9%、PLAN 92.5%、CTX 91.3%、RETRY 90.9%；FIX Wilson 宽度 27.8pp；结论 `probe_power_insufficient`；均衡探针 402 行（真实日志重采样，零支撑项仍 low_power） | `reports/probe_power_audit_2026-12.json`、`reports/探针判别力审计_2026-12.md`、`data/runtime/decisions_probe_balanced.jsonl` |
| T-1770 | MIX2 best 三面板诊断与归因 | 面板 1b：L1 前 30 题决策 token 0 / 总 token 4,784（密度 0）；面板 2：标签 PASS 12 / ERR=CHECKER_FAIL 18，预测 PASS 30/30，盲 PASS 18/18=100%，PASS precision 40%，无概率字段→ECE/Brier=null，ERR=18<50 仅方向参考；面板 1a/3 因无 checkpoint/生成结果记 `unavailable`；归因首项 `probe_power_insufficient`；MIX3FIX/COPYFT 未测 | `reports/diag_l1_breakdown_2026-12.json`、`reports/diag_l1_breakdown_2026-12.md` |
| T-1771 | 配对 pre/post 修复协议与 smoke | 5 族 ×12=60 条冻结 smoke（sha256 `28d9b0386bb1ed570acd1ef019f530d04c38d8ba4bd8ec95e3738951182e9277`），pre 真实失败 / post 真实 PASS | `reports/配对修复数据协议_2026-12.md`、`data/eval/repair_pairs_smoke.jsonl` |
| T-1772 | 配对修复数据 4,500 训练 + 500 留出 | 5 族 ×1,000=5,000 条唯一配对；4,500 训练（模板族 c0~c3）+ 500 留出（c4）；真实 `InProcChecker` 全量检查；审计五项硬门结果见 `reports/repair_pairs_audit_2026-12.json` | `reports/配对修复数据_2026-12.md`、`reports/repair_pairs_audit_2026-12.json` |
| T-1773 | PAIRCAUSAL 单变量预注册（零训练） | 唯一变量：MIX2（79,311 行 sha `b73d6167…`）+ 4,500 条配对修复训练样本；init `MIX2 best.pt` step 4900（sha `f0acb520…`）；306 步；G2 安全门 L0≥51/60 且 L1 sem≥15/60；pass 需 L1 sem≥25/60、check_pass≥52/60、留出 500 edit-F1 +5pp、ECE 恶化≤0.02；partial L1 sem 20–24；fail <20 | `reports/下一单变量训练预注册_PAIRCAUSAL_2026-12.md` |
| T-1774 | PAIRCAUSAL 真训与全量评测 | **blocked**：本环境无 `/home/lightprism/exp_work/out/MIX2/best.pt`（sha `f0acb520…`）与 C500 GPU，未启动训练、未伪造 loss/PASS；verdict=`blocked`，回滚基线 MIX2，不自动解锁 950M | `reports/PAIRCAUSAL真训_2026-12.md`、`reports/paircausal_summary_2026-12.json`、`reports/t1358_paircausal_train.log` |
| T-1775 | PRISM 块选择推理插件 | readiness=`not_ready`：插件默认关闭与回退已实现/测试通过，但 GPU+MIX2 质量门槛未实测；不宣称可接入阶段二 | `reports/PRISM块选择探测_2026-12.md`、`reports/prism_block_selection_bench_2026-12.json` |
| T-1776 | ENLighten 低秩+稀疏离线探测 | **未交付**（任务状态 ready，无报告/JSON；无 go/no-go） | — |
| T-1777 | HDQAtt 分层量化离线探测 | **未交付**（任务状态 ready，无报告/JSON；无 go/no-go） | — |
| T-1778 | 可插拔优化汇总与接口 | **未交付**（依赖 T-1776/1777，无 `docs/可插拔优化接口_2026-12.md`） | — |
| T-1779 | 950M 门禁复核与预注册 | **未全过，不启动 950M**：门禁 1 部分/未过、门禁 2 阻塞（T-1774 blocked）、门禁 3 阻塞（T-1778 未交付）、门禁 4 参数校验通过（950,111,232 / 非嵌入 849,447,936）+ 外推 306 步≈2.46h，门禁 5 owner 未签 | `reports/950M门槛复核_2026-12.md` |

## 2. 关键结论

- **探针先修，别急着调模型**：T-1769 判定 `probe_power_insufficient`（少数类支撑不足 + 多数类高度倾斜），T-1770 归因优先级 1 即命中；下一步是按 T-1769 均衡探针重算 1a，而非继续在 300M 上局部调参。
- **PAIRCAUSAL 已预注册但未真训**：T-1773 把唯一变量、初始化、306 步超参、G2 门槛与 pass/partial/fail 写死；T-1774 因缺 checkpoint/C500 记 blocked，不伪造结果、不自动解锁 950M。
- **可插拔优化默认关闭**：PRISM 仅 `not_ready`，ENLighten/HDQAtt 未交付，未进入默认推理/阶段二清单。
- **950M 门禁未过**：参数校验与资源外推完成，但依赖门禁未全过且无 owner 签字，**不启动 950M 训练**。

## 3. 诚实边界

- 配对修复数据是合成任务 + 真实 `InProcChecker` 调用，**不代表真实 lightharness 编辑日志**；`docs/样本导出.md` 的 `produces_repair_samples: false` 限制未改变。
- T-1770 面板 1b/2 复用已归档 MIX2 全量评测行（同 checkpoint sha），未在本机重新推理；面板 1a/3 为 `unavailable`，不把 `unknown/low_power` 写成 `pass`；无概率字段时 ECE/Brier 保持 `null`。
- T-1774/950M **未启动训练**；无 C500 实测 950M 单步耗时/显存（仅 ±25% 外推，建议 ≥40GB 显存）。
- **未接光学硬件**（本系列无光学/硬件在环验证）。
- **未实现 lightharness 编辑日志**（lightharness 编辑级日志导出仍未实现；配对样本为合成协议产物）。
- 可插拔优化（T-1775~T-1778）未完成全部项，不宣称任何插件可默认开启或进入阶段二。

## 4. 复现入口

```bash
python scripts/audit_probe_power.py --write-balanced
python scripts/run_diag_l1_breakdown.py
python scripts/build_repair_pairs.py --causal-build --light-root <light 仓根>
python -m pytest -q tests/test_probe_power_audit.py tests/test_diag_run_artifacts.py \
    tests/test_repair_pairs_dataset.py tests/test_paircausal_prereg.py \
    tests/test_paircausal_artifacts.py tests/test_950m_gate_prereg.py \
    tests/test_lightprism_next_docs.py
```

> AI生成
