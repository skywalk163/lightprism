# lightprism-c500 系列小结（T-1802 ~ T-1810，2027-01）

- 任务：T-1809（文档收口）；系列共 9 张卡，全部 repo=lightprism，series=lightprism-c500
- 数据口径：全部数字来自各卡 2027-01 报告/JSON 与 C500 实测日志；blocked/未测项如实标注，不写 pass/go

## 逐卡状态与真实结果

| 卡 | 内容 | 状态 | 关键结果 / 证据 |
|---|---|---|---|
| T-1802 | C500 接入、冻结数据/权重准备与环境自检 | **done（数据准备 blocked_missing_sources）** | OpenI DEBUG task **986357**（spec 333 METAX C500 64GB，2 积分/h）2027-01-01 09:07:52 RUNNING（等待 374s）；容器 `torch 2.8.0+metax3.3.0.2`、`cuda=True`、MetaX C500 63.62GiB；forward smoke load 3.851s / forward 0.6122s / logits [1,15,4096] / peak 1046.83MB；slim `MIX2_best.pt`（file sha `fcacc0cb…`，source_sha256 `f0acb520…`，step 4900，best_val 0.17617）27 分片上传校验一致；L0/L1/decisions/smoke sha 全匹配；配对训练 4,500（`ea8cef1a…`）与留出 500（`15f8f877…`）同 seed 复现；**MIX2 79,311 行（`b73d6167…`）不可得**，合并 83,811 行未创建；OpenI 数据集 `skywalk163/lp-paircausal-20270101` 已上传 |
| T-1803 | OpenI 1 积分档通道探测与成本基准 | **done（no-go）** | 1 积分档不作为常规训练通道：Z100L 两次 `ErrImagePull unauthorized` 未启动（成本 0）、历史仅 1 次 DEBUG 等待 3330s 后启动；GCU T20/BI-V100 无适配记录；1 积分档均 32GB 无法做 950M 实测；C500 306 步成本锚点 ≈1.47 积分（2×306×8.63/3600），1 积分档需 ≤17.26 s/step 才更省；Z100L 外部镜像 60s 探测未执行（无公开可达镜像，不盲试） |
| T-1804 | MIX2 best(slim) 三面板真机诊断（C500） | **done（真实 measured）** | C500 真机三面板约 256s：1a teacher-forced n=2492 micro acc **0.8667736757624398**，多数类基线 macro 0.8820，verdict **fail_zero_signal**；1b 30 题贪心 决策 token **0/4784**；2 验证校准 n_with_probs=30/30，ECE **0.6**、Brier(multi) **1.2**、盲 PASS 18/18=1.0、失败召回 0.0、PASS precision 0.4/recall 1.0；3 smoke 60 条 edit-F1 **0.0**；预注册归因触发 `probe_power_insufficient`、`validation_signal_problem`、`missing_edit_supervision`（MIX3FIX/COPYFT 未测，不编造）；`unavailable_panels=[]` |
| T-1805 | PAIRCAUSAL 306 步 C500 真训与全量评测 | **done，但内容 blocked（steps=0）** | 因 MIX2 79,311 行冻结训练数据不可得（本机/fb98/OpenI/新容器均无；旧 C500 容器销毁前仅转存 slim 权重），合并数据未创建、未执行训练/G2/三面板/留出 500，JSON 对应字段均 null；`verdict=blocked`、`training_executed=false`，未伪造数字；前置 C500/权重/复现配对数据齐备 |
| T-1806 | PRISM 块选择 C500 真机质量/速度评测 | **done（readiness no-go）** | dense：L1 30 题 semantic_ok 12/30、check_pass 30/30、98.7s、peak 1143.68MB；0.5：sem 10/30（-2 题>门槛 1）、check 30/30、157.7s（speedup 0.626×）；0.25：sem 0/30、check 7/30、truncated 5、389.9s（0.253×）、peak 1215.07MB；attention/整模型基准测到但稀疏 prefill 反而更慢；插件保持默认 `enabled=False` |
| T-1807 | ENLighten 低秩+稀疏 C500 真机压缩探测 | **done（decision no-go）** | slim MIX2 原权重未写回（checkpoint_unchanged=true）；固定验证文本基线 val_loss 0.7043（1165 tokens）；rank 0.5+sparsity 0.3：参数降幅 29.27%、val_loss 1.062（+50.8%）、L0 60、L1 sem 0/60、check 6；rank 0.25+sparsity 0.5：降幅 64.64%、val_loss 2.454（+248.5%）、L0 41、L1 sem 0、check 1；两项均不满足门槛 |
| T-1808 | HDQAtt 分层量化 C500 真机探测 | **done（decision go，仅 int8 blocks 方案）** | 三方案 C500 真机（临时副本 fake-quant，不写回权重）：`token_rows_int8_blocks_fp16` L0 60、L1 sem 22、acc 0.866774（降 0pp）、ECE 0.6（恶化 0）、权重降幅 10.48%<20% → no-go；`token_rows_int8_blocks_int8` L0 60、L1 sem 22、check 59、acc 降 0pp、ECE 恶化 0、权重降幅 **49.99%** → **go**；`token_rows_int4_blocks_int4` L0 60、L1 sem 18<21、ECE 恶化 0.1333>0.03（降幅 74.98%）→ no-go；控制 token 28（19+9）未改，插件默认关闭，HDQAtt int8 仅为阶段二候选 |
| T-1809 | 950M 门禁复核与系列文档收口 | **done** | `reports/950M门槛复核_2027-01.md`：五项门禁未全过（门禁 1 未通过：诊断实测完成但单变量修复验证 blocked；门禁 2 blocked；**门禁 3 通过**（三项探测结论齐备、默认关闭、回退条件明确）；门禁 4 条件通过（参数实算 + 外推 ≈29.0 s/step、306 步≈2.46h、建议≥40GB，未实测 950M）；门禁 5 owner 签字留空）；不启动任何 950M 训练 |
| T-1810 | 收官 verify（全套判据 + 反证） | **见 .hive/summary.md** | 只读验收：全套 verify 测试、产物清单核对、反证（篡改 provenance / blocked 写成 pass 被拒）、红线核对 |

## OpenI C500 使用与积分

- 主任务：DEBUG task **986357**（spec 333，METAX C500，1 卡 64GB，20 CPU/50GB RAM，2 积分/小时；外部镜像 `swr.cn-south-1.myhuaweicloud.com/grampus/metax:modelzoo.llm.vllm1.0.1-maca.ai3.3.0.104-torch2.8-py312`）；创建 09:01:33 → RUNNING 09:07:52（等待 374s）。用于 T-1802 自检 + T-1804/1806/1807/1808 推理评测，未跑正式训练。完成后已停止并删除（见收官记录）。
- 失败/排队事件（如实记录）：986306 首次引导 11s 启动，自检后停止删除（未训练）；986332 带 `--models/--datasets` 挂载 `CENTER_PENDING` ≥400s 未起，停止删除；986259 平台镜像 `FailedScheduling: all nodes are unavailable; 25 node(s) resource fit failed`，~40s 停止删除；Z100L（spec 269）两次 `ErrImagePull unauthorized`、无 start_time、成本 0（T-1803）。
- 积分：09:00 快照余额 1954.4 积分；C500 按 2 积分/h 计费，仅 RUNNING 时段计费；986357 共运行 **01:28:51**（09:07:52 → 约 10:36:43，stop_source=USER），按单价估算 ≈ **2.96 积分**（2 × 88.85/60）；低成本档探测未产生扣费（未启动/无 start_time）；上述为按平台展示运行时长估算，未逐笔核对平台账单，以平台账单为准。已完成 stop + delete 清理（不再常驻扣费）。
- 上传通道经验：`remote files upload` 单文件 ≥40MB 失败（≤19MiB 稳定），slim 权重切 27×19MiB 分片上传合并校验；长任务用持久 kernel 启动 detached 子进程并写日志/结果文件，避免 `remote shell` 约 240s 连接上限中断长任务；所有大文件/权重不入 git。

## 阻塞与遗留

1. **MIX2 数据缺失（唯一硬阻塞源）**：79,311 行（sha `b73d6167…`）不可得 → T-1802 数据准备 blocked_missing_sources、T-1805 训练 blocked（steps=0）；需找回或按冻结组件（C3 35,291 / copy_curriculum 12,000 / repair_copy 19,988 / repair_copy2 11,988）重放并核对 sha，合并 83,811 行后再跑 PAIRCAUSAL。
2. **950M 未解锁**：五项门禁未全过（门禁 1/2/5 未过、门禁 4 未实测 950M）；本系列未启动任何 950M 训练。
3. **插件仅探测**：PRISM/ENLighten no-go；HDQAtt int8 方案 go 但仅阶段二候选，全部默认关闭、未接入默认推理路径。
4. **未接光学硬件**：阶段二光学实现未做（不在本系列范围）。

## 下一步建议（单变量）

1. 先补齐 MIX2 冻结训练数据（或按冻结配方重放校验 sha `b73d6167…`），合并 83,811 行后重跑 T-1805 PAIRCAUSAL 306 步与全量 G2/三面板，按预注册三档判定；fail 则回滚 MIX2。
2. 若 T-1805 pass/partial，再评估是否满足门禁 1/2；随后在 ≥40GB 显存卡上补 950M 单步/显存实测（门禁 4），并走 owner 签字（门禁 5）后才另开 950M 训练卡。
3. HDQAtt `token_rows_int8_blocks_int8` 可作为阶段二轻量探测候选另开接入/验证卡（默认关闭+回退条件已写明），不在本系列自动接入。

> AI生成
