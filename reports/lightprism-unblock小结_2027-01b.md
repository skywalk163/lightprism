# lightprism-unblock 系列小结（T-1818~T-1820，2027-01b）

- 范围：`lightprism-unblock` 系列，目标是在找回 MIX2 数据后重跑 PAIRCAUSAL 306 步并复盘 950M 门禁；只执行单变量预注册，不自动解锁 950M。
- 真实结论：**T-1818 数据重放成功；T-1819 PAIRCAUSAL 真训完成但 verdict=fail；按预注册回滚 MIX2 best；950M 仍未解锁。**

## 任务卡状态

| 卡 | 内容 | 状态 | 关键结果 |
|---|---|---|---|
| T-1818 | 找回/重放 MIX2 79,311 行并校验 sha | **done** | 重放状态 **reproduced**（逐字节复现）；七组件逐步 sha 全匹配；MIX2 79,311 行（train 79,279 / val 32）sha `b73d6167…`；报告 `reports/MIX2数据重放_2027-01.md`、审计 `reports/mix2_replay_audit_2027-01.json` |
| T-1819 | 合并 MIX2+4,500 配对数据，C500 重跑 PAIRCAUSAL 306 步与全量评测 | **done（verdict=fail）** | 合并 83,811 行 sha `ebeca4d0…`；OpenI C500 task 986609 真训 306 步（4900→5206，best step 5150，best sha `ed9cbdf067c2e75b82fa4d77775f4f1c2c3dacd79cd5cf0a37513195bf905535`）；G2 L0 60/60、L1 sem 17/60、check_pass 53/60（安全门过但 sem 17<20 触发 fail）；三面板全 measured（1a 0.7195、1b 0、ECE 0.7328、smoke F1 0.0341）；留出 500 micro F1 PAIRCAUSAL 0.0276 vs MIX2 0.0018（+2.58pp）；已回滚 MIX2，不自动解锁 950M |
| T-1820 | 复跑后的 950M 门禁复核与系列小结 | **done** | `reports/950M门槛复核_2027-01b.md`（门禁 1/2 未通过、3 通过、4 条件通过、5 待签；950M 不启动）、本文；测试 `tests/test_950m_gate_2027_01b.py` |

## C500 运行与积分

- 平台/规格：OpenI DEBUG task **986609**，spec 333，METAX C500 64GB 单卡（2 积分/h），外部镜像 `metax:modelzoo.llm.vllm1.0.1-maca.ai3.3.0.104-torch2.8-py312`；创建后约 10s 进入 RUNNING。
- 运行记录：训练/评测真实执行（训练 306 步 trainer 2811.11s，包装总耗时 2884.0s；G2 约 289s；三面板约 326s；留出 500 两模型并行：PAIRCAUSAL 1612.1s / MIX2 1041.9s，详见 T-1819 日志）；任务最终时长/积分：01:56:20，消耗 **3.80 积分**（最终以停止时为准）。
- 完成后已 `openi task stop 986609 --json` 并 `openi task delete 986609 --json`，不常驻 C500；大文件与权重未入库。
- 上传路径：84MB 合并数据分 5 片、499MB slim 权重分 27 片经 `/tmp/code` 上传并拼接校验（merged sha `ebeca4d0…`、weights file sha `fcacc0cb…` 完全一致）；`eval_pairs.jsonl` sha `15f8f877…`、`decisions.jsonl` sha `c0ef890d…` 校验一致。

## 真实边界、阻塞与下一步

- **失败归因（按预注册如实记录）**：追加 4,500 配对修复数据后，L1 semantic 从 MIX2 22/60 降到 17/60（<20 触发 fail）；1a 决策 teacher-forced acc 0.8668→0.7195；ECE 0.6→0.7328（校准恶化）；修复 smoke micro F1 0→0.0341 仅为微弱改善且过度编辑明显（pred ops 930 vs gold 68）。按预注册 **回滚 MIX2 best 300M**，PAIRCAUSAL 权重只作诊断留档。
- **不自动加第二变量、不自动解锁 950M**：后续若继续需另开单变量预注册卡并重新评估数据/训练配方；插件三项均默认关闭（PRISM/ENLighten no-go，HDQAtt int8 仅 probe-only go）。
- **诚实边界**：950M 未启动/未实测；门禁 4 仍是外推；单 seed 结果；不伪造 PASS/go。
