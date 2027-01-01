# 下一单变量训练预注册：PAIRCAUSAL_MASKDEC（2027-01）

- 任务：T-1837（PAIRCAUSAL 2027-01b 失败归因与下一单变量预注册）；实现卡：T-1838（`scripts/pairfix_mask.py` + `scripts/mixed_train.py` 的 `PAIRCAUSAL_MASKDEC=1` 开关 + `scripts/run_paircausal_maskdec_c500.sh`，输出后缀 `2027-01c`）
- 预注册性质：**先定后跑**；本卡**不训练**、零 C500 调用，**没有任何训练结果或判定结论**。本文件在训练之前写死唯一变量、冻结项、评测协议与判定阈值，后续执行不得修改。
- 背景：T-1819（PAIRCAUSAL，2027-01b）在 C500 真训 306 步，**verdict=fail**（G2 安全门通过：L0 60/60、L1 semantic 17/60 ≥15；但命中 fail 条件 L1 semantic < 20/60；未达 pass：semantic<25、ECE 恶化 0.1328>0.02、留出 500 micro F1 仅 +2.58pp<5pp）。按预注册已**回滚 MIX2 best 300M**，**不自动解锁 950M**。
- 归因结论（T-1837 `reports/PAIRCAUSAL失败归因_2027-01.md` / `reports/pairfix_attribution_2027-01.json`）：T-1819 唯一变量是在 MIX2 79,311 行后追加 4,500 条配对修复行；配对行带入 **18,000 个决策 token**（`<D:EDIT=PATCH>` 9,000、`<D:RETRY=YES>` 4,500、`<D:NEXT=EDIT>` 4,500）与 **9,000 个验证 token**（`<V:ERR=CHECKER_FAIL>` 3,600、`<V:ERR=RUNTIME>` 900、`<V:PASS>` 4,500），合计 **27,000 个**固定决策/验证监督位置；MIX2 79,311 行原本 **0 个决策 token**、验证全为 `<V:PASS>`（79,311）。1a 分点 EDIT 0.800995→0.649254、RETRY 0.880597→0.119403（恰等于恒预测 YES 的 48/402）、2 ECE 0.6→0.7328 且盲 PASS 22/22、3 与留出 500 过度编辑（pred ops 930 vs gold 68；5,272 vs 600），与固定标签偏置方向一致。

# 唯一变量：PAIRCAUSAL_MASKDEC

**唯一变量 = PAIRCAUSAL_MASKDEC（配对行决策/验证 token 的 loss mask）**。其余一切（数据、初始化、步数、超参、种子、评测协议、阈值、题面/expect/checker/TokenSpace）与 T-1773/T-1819 **完全不变**。不叠加任何第二变量。

## 定义与实现口径

- 运行期环境开关：`PAIRCAUSAL_MASKDEC=1` 开启；**默认关闭**（未设置或 `PAIRCAUSAL_MASKDEC=0` 时行为与 T-1819 完全一致，不 mask）。
- 识别规则（`scripts/pairfix_mask.py::is_pair_repair_sequence(text)`）：`text.count("</CODE>") >= 2` 且 `"<D:" in text`（多 `<CODE>` 块的配对修复序列）。对 4,500 条配对训练行全部为 True；对 MIX2 79,311 行全部为 False（MIX2 为单 `<CODE>`/`<LIGHT>` 翻译样本，无 `<D:`、至多 1 个 `</CODE>`）。
- mask 规则（`scripts/pairfix_mask.py::apply_maskdec_weights(vocab, token_ids, weights)`）：把 `vocab.kind_of(token_id)` 为 `decision` 或 `validation` 的 token 的 loss weight 置 **0.0**，其余 token 权重（code/text/structure/control 等）原样保留；返回 `(new_weights, counts)`。
- **不删改输入/上下文**：token 序列、`<TASK>`/`<CODE>` 内容与顺序完全不变，仍作为上下文输入；**仅置零 loss weight**（不监督模型预测这些 decision/validation token）。
- 精确作用域：仅 **4,500 条配对修复行**（`sequence_marked` 渲染后通过识别规则者）的 decision 与 validation token，共 **18,000 + 9,000 = 27,000** 个 token 位置（T-1819 冻结审计数）。**MIX2 79,311 行完全不动**（含其 **79,311 个 `<V:PASS>` 监督**）；SFT 363 行完全不动；配对行的代码/任务/结构 token 权重不动。
- 运行期要求（`scripts/mixed_train.py`）：开启时在运行期 shim 包裹 `encode_with_weights`，仅当文本通过 `is_pair_repair_sequence` 时调用 `apply_maskdec_weights`；mask 统计必须写入 meta/训练日志且与冻结审计一致：`pair_rows_seen=4500`、`masked_decision_tokens=18000`、`masked_validation_tokens=9000`、`masked_total=27000`，并记录开关状态。统计不一致则该次运行无效（不得作为本预注册的判定输入）。
- 保持 `--additional-steps`、配对 `sequence_marked` 渲染、MIX2 尾部 32 条验证样本保留、激活重算 `block_selector` 兼容 shim、`--no-loss-mask` 等 T-1819 运行期适配不变。

## 冻结不变项（训练前已校验）

| 项 | 冻结值 |
|---|---|
| 合并训练数据 | 83,811 行，sha256 `ebeca4d0011dbc871a5808d1eee8edbb9095156fd9a7383f1cfa493826b59839`；前 79,311 行 = MIX2 sha256 `b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259`，追加 4,500 行 = 配对训练 sha256 `ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2` |
| 留出评测 | `eval_pairs.jsonl` 500 行，sha256 `15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b`（不进入训练） |
| decisions.jsonl | 241 行，sha256 `c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668`（仅校验/诊断，训练目录不暴露） |
| 初始化 slim `MIX2_best.pt` | 文件 sha256 `fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860`，`source_sha256=f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7`，init step **4900**，slim=True；已校验并清空 `best_val/best_step` 另存 reset（reset 文件另存，不改原 slim 文件） |
| 训练步数 | **306** 步，step **4900 → 5206**（mixed_train `--steps 306 --additional-steps --base-step 4900`；history 306 步 4901..5206） |
| 超参/种子（全部不变） | seq-len 1024、batch-size 4、grad-accum 16、lr 3e-4、warmup 0、seed 20261112、`--no-loss-mask`、`literal-loss-weight 1.0`、`copy-loss-weight 1.0`、`structure-weight 0.3`、`prompt-style task`、`device cuda`、`amp auto`、`--activation-checkpointing`、`eval-every 25`、`keep-best 1`、`keep-last 1` |
| 训练入口 | `scripts/mixed_train.py`（`PAIRCAUSAL_MASKDEC=1`）；实验名 `PAIRCAUSAL_MASKDEC`；C500 运行脚本 `scripts/run_paircausal_maskdec_c500.sh`；输出后缀 `2027-01c`，**不覆盖**旧 2027-01 / 2027-01b 产物，不放权重/大文件 |

## 评测协议（全部不变）

1. 全量 G2：L0 60 + L1 60（共 120 题），贪心解码，`max_new_tokens=480`、`constrain_structure=true`、`max_same_token_run=0`；记录 L0 counts_toward/truncated/empty_code、L1 semantic_ok/check_pass/truncated 与 Wilson 95% 区间。
2. 三面板诊断（与 T-1819 同口径，C500 真机加载 checkpoint）：1a teacher-forced 决策准确率（7 点）、1b 自由生成决策密度、2 验证校准 ECE/Brier/盲 PASS、3 修复 smoke（60 条）edit-level F1。
3. 留出 500 条 `eval_pairs.jsonl` edit-level F1（PAIRCAUSAL_MASKDEC best vs MIX2 slim 基线）。
4. G2 阈值、题面、expect、checker、TokenSpace、`data/eval/ladder/*` **均不变**；`val_loss` 仅记录不作语义判据；`check_pass` 不等于语义通过。

## 判定规则（先定后跑）

- **安全门**：L0 counts_toward ≥ **51/60** 且 L1 semantic ≥ **15/60**。
- **pass**：安全门 + G2 pass + L1 semantic ≥ **25/60** + L1 check_pass ≥ **52/60** + 留出 500 edit-F1 相对 MIX2 提升 ≥ **+5pp** + ECE 恶化 ≤ **0.02**。
- **partial**：G2 pass（安全门通过）但未全达 pass，且 L1 semantic 在 **20–24/60**。
- **fail**：安全门失守，或 L1 semantic < **20/60**。
- fail 即按预注册回滚 MIX2 best 300M；**任何结果都不自动解锁 950M**（950M 需另卡满足全部门禁）。
- 单 seed（20261112）先跑；不自动追加第二 seed；若需第二 seed 必须另开预注册。本预注册不预设结果，不把预期当结论。

## 诚实边界与禁止项

- 本卡零训练；未调用 C500；未改 `src/`/模型/训练器/G2/题面/expect/checker/TokenSpace/数据文件；未写任何 loss/G2/面板数字；不把 fail 写成 pass/partial。
- 实施卡 T-1838 只做 mask 模块、默认关闭的运行期开关、运行脚本与单测/审计；在无 C500 环境不执行训练。
- 本地无 94MB 合并文件；27,000 = 18,000 + 9,000 的配对行统计来自本地 sha 匹配的 4,500 行逐 token 重算，MIX2 79,311 个 `<V:PASS>` 来自 T-1819 训练日志总量推导与 builders 语义核对（详见归因报告诚实边界）。
- 若实际执行时 mask 统计偏离 `pair_rows_seen=4500 / masked_decision_tokens=18000 / masked_validation_tokens=9000 / masked_total=27000`，该次运行视为无效，不得进入判定。
