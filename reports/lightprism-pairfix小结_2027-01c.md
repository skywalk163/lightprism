# lightprism-pairfix 系列小结（T-1837~T-1840，2027-01c）

- 范围：`lightprism-pairfix` 系列，目标是在 PAIRCAUSAL 2027-01b fail 后做归因、单变量 `PAIRCAUSAL_MASKDEC` 复跑与 950M 门禁复核；不自动解锁 950M。
- 真实结论：**T-1837 归因完成；T-1838 mask 实现/审计完成；T-1839 C500 真训 306 步完成，verdict=partial；按预注册记录结果且不自动解锁 950M；950M 仍未解锁。**

## 任务卡状态

| 卡 | 内容 | 状态 | 关键结果 |
|---|---|---|---|
| T-1837 | PAIRCAUSAL 2027-01b 失败归因与 PAIRCAUSAL_MASKDEC 单变量预注册 | **done** | 定位配对行 18,000 决策 + 9,000 验证 token 偏置（共 27,000）；预注册唯一变量 loss mask，阈值/数据/init/步数不变 |
| T-1838 | 实现运行期 loss mask + 审计与单测 | **done** | `scripts/pairfix_mask.py` + `mixed_train.py` 环境开关默认关闭 + `scripts/run_paircausal_maskdec_c500.sh`；审计 `pairfix_mask_audit_2027-01.json`（4,500 行识别、27,000 位置）；零训练 |
| T-1839 | C500 真训 PAIRCAUSAL_MASKDEC 306 步与全量评测（2027-01c） | **done（verdict=partial）** | OpenI DEBUG task **987452**（spec 333 / C500 / 2.0 积分/h）；mask 运行期 `expected_ok=True` / masked_total=`27000`；306 步（4900→5206，best step 5150，best sha `e02a00ee09c34ac2e602455e39b9dbc20c276411c6c72ad619a201fd42c97d4f`）；G2 L0 60/60、L1 sem 21/60、check_pass 56/60；三面板 1a 0.8668 / 1b 0.0 / ECE 0.7000 / smoke F1 0.0374；留出 500 F1 0.0041 vs MIX2 0.0018（+0.23pp） |
| T-1840 | 2027-01c 950M 门禁复核与系列小结 | **done** | `reports/950M门槛复核_2027-01c.md`（门禁 1/2 通过、3 通过、4 条件通过、5 待签；950M 不启动）、本文；测试 `tests/test_950m_gate_2027_01c.py` |

## C500 运行与积分

- 平台/规格：OpenI DEBUG task **987452**，spec 333，C500，2.0 积分/h；创建后等待约 6s 进入 RUNNING；任务最终时长 01:46:01，消耗 **3.4 积分**；完成后已 `openi task stop 987452 --json`（STOPPED）并 `openi task delete 987452 --json`（DELETED），不常驻。
- 排队记录：2027-01-01 multiple C500/N260 probes stayed CENTER_PENDING with all nodes unavailable: 26 node(s) resource fit failed; 2027-01-02 987452 (C500 spec333, platform image torch2.8-metax3.7.1-py312-c500) scheduled to dpu4 in 6s after cluster recovered. V100 attempt 986983 on 2027-01-01 was stopped by SYSTEM and its ephemeral filesystem was lost; it is NOT used for 2027-01c results.；none in final 2027-01c run: C500 spec333 (METAX-GPGPU, torch 2.8.0+metax3.7.1.3, platform image torch2.8-metax3.7.1-py312-c500).
- 上传路径：合并数据 5 片、slim 权重 27 片经 `/tmp/code` 上传并拼接校验（merged sha `ebeca4d0…`、weights file sha `fcacc0cb…`）；`eval_pairs.jsonl` sha `15f8f877…`、`decisions.jsonl` sha `c0ef890d…` 校验一致。

## 真实结果与下一步

- **结果对照**：MIX2（L1 sem 22/60、check 59/60、1a 0.8668、ECE 0.6、smoke F1 0、留出 500 F1 0.0018）→ PAIRCAUSAL 2027-01b（sem 17、check 53、1a 0.7195、ECE 0.7328、smoke F1 0.0341、留出 F1 0.0276）→ PAIRCAUSAL_MASKDEC 2027-01c（sem 21/60、check 56/60、1a 0.8668、ECE 0.7000、smoke F1 0.0374、留出 F1 0.0041，Δ vs MIX2 +0.23pp）。
- **判定**：partial；未自动解锁 950M，待 T-1840 门禁复核
- **不自动加第二变量、不自动解锁 950M**：后续若继续需另开单变量预注册卡；插件均默认关闭（PRISM/ENLighten no-go，HDQAtt int8 仅 probe-only go）。
- **诚实边界**：950M 未启动/未实测、单 seed、门禁 4 仅外推；不伪造 PASS/go。
