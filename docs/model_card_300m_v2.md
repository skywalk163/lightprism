# LightPrism-300M-v2 模型卡

本卡记录 T-0579「v2 数据 300M token 真训」产出的两臂模型（A0 / A1）的规模、数据、训练配方与评测口径。
判定规则先于训练写定，结论只看分级评测，不看 val loss。

## 1. 模型结构

| 项 | 值 |
|---|---|
| 名称 | light-prism-300m（`configs/300m.json`） |
| 结构 | decoder-only Transformer，RoPE，qk_norm |
| hidden dim | 1024 |
| 层数 | 20 |
| 注意力头 | 16 |
| FFN 倍数 | 4.0 |
| 词表 | 65,536（embedding 与输出层共享，`tie_embedding=true`） |
| 最大序列 | 4096（本轮训练用 1024） |
| 参数量 | 约 320M（含约 67M 嵌入） |

## 2. 两臂数据

| 臂 | 数据 | 训练 token | 训练池 token | 等价 epoch |
|---|---|---:|---:|---:|
| A0 | v1 `data/unified`（2.1M 级别小池重复） | 300,023,808 | 1,347,584（1,316 blocks） | ≈ 222 |
| A1 Stage A | v2 去重语料 `stage_a/corpus.jsonl` | 240,058,368 | 121,373,696（118,529 blocks） | ≈ 2 |
| A1 Stage B | v2 任务/翻译集 `stage_b/translation_tasks.jsonl`（续训） | 59,965,440 | 34,299,904（33,496 blocks） | ≈ 1.7 |

- v2 数据来自 T-0577 的 `samples.jsonl`（sha256 校验通过），本轮未重建语料。
- Stage B 带 loss mask：`masked_prompt_tokens=1,536,858`，`structure_weight=0.3`，`control_weight=0.35`，`control_ratio=0.52%`。
- A0 用 v1 小池重复 200 余 epoch，是刻意的「隔离训练器升级」对照臂，预期过拟合。

## 3. 训练配方

| 项 | 值 |
|---|---|
| 硬件 | SCNet DCU（AMD BW），4 卡/作业，单节点 |
| 框架 | torch 2.5.1 + hip 6.3.26113，python 3.12.6 |
| 精度 | fp16 + GradScaler（DCU/ROCm 自动分支） |
| 序列 / 批 | seq 1024，batch 4/卡，grad-accum 4 |
| 每步 token | 1024 × 4 × 4 × 4 = 65,536 |
| 学习率 | 3e-4，warmup 0 |
| seed | 20261112 |
| 其他 | activation checkpointing，DDP（nccl），`--resume auto`（Stage B） |

### 作业记录

| 臂 | 作业 ID | 起止 | 卡数 | 步数 | 训练耗时 | 吞吐 |
|---|---|---|---:|---:|---:|---:|
| A0 | 1295469 | 12-01 20:12:23 → 12-02 02:02:02 | 4 | 4578 | 20,220 s | 3,709 tok/s |
| A1 | 1300368 | 12-02 10:37:45 → 12-02 17:52:18 | 4 | 3663 + 915 | 19,903 s + 4,040 s | 3,015–3,711 tok/s |

- A1 的 5 步自检在正式产物目录外（`out/a1/_selfcheck`）跑完即删，RC=0 后才进入长跑。
- 8 卡队列长期停在 `statQ`（reason=Priority），两臂统一改 4 卡；A1 首次 32 GB 内存作业因语料加载 OOM 失败，改 64 GB 后通过。

## 4. 评测口径

- 题集：`data/eval/ladder` 四级阶梯 L0=60 / L1=60 / L2=40 / L3=60，共 220 题。
- 连续性集：`data/eval/unconstrained_tasks.json` 旧 36 条，裸生成（不接状态机），`max_new_tokens=160`。
- 判定器：light 仓的进程内参考解执行器（`LightParser` + `PythonCodeGenerator` → 生成 Python → exec，比 stdout）。
  本轮评测统一带 `--light-root`，220 题全部经 checker 执行判定。
- 空代码留在分母；模型自吐 `<V:PASS>` 不计通过；不看 val loss。

## 5. 评测结果

| 臂 | L0 结构 | L1 语义 | 空代码（L0/L1） | 控制密度均值 | 盲 PASS（L0/L1） | 判定 |
|---|---:|---:|---:|---:|---:|---|
| A0 | 3/60（5.0%） | 0/60（0.0%） | 2/60、2/60 | 5.27% | 57/60、58/60 | **fail** |
| A1 | 0/60（0.0%） | 0/60（0.0%） | 1/60、1/60 | 31.02% | 60/60、60/60 | **fail** |

完整分级表、六类通过数、截断、Wilson 区间见 `reports/eval_true_train_a0.json`、`reports/eval_true_train_a1.json` 与
`reports/真训第一轮_2026-12.md`。

两臂都没学会在 160 token 内产出可跑通的代码：A0 靠 v1 小池过拟合仍能碰到 8.6% 结构通过，A1 反而只有 3.6%，
且控制密度均值高达 31%（输出主要是控制/结构 token）。

## 6. 用法与限制

- 权重：`model.pt`（约 3.0 GB/臂，state_dict 含 config）；两臂权重本地已归档（
  `lightprism_runs/300m_v2_{a0,a1}/model.pt`），SCNet 存储 `/work1/share/ac7sc1ejvp/t0579/out/{a0,a1}/`
  同时保留 `model.pt`/`last.pt`/`best.pt`。
- 加载：`lightprism.demo.infer_demo.load_demo_generator(path, max_new_tokens=160)`。
- 限制：
  - 只跑了一个 seed（20261112），没有第二 seed 方差；两 seed 对照列入下一轮。
  - A0 的 300M token 是在 1.35M token 小池上重复 222 epoch，过拟合是设计的一部分，不能当作「训练器无效」的证据。
  - 评测的语义判定依赖 light 参考解执行器；checker 不可用时 `check_pass` 恒为 False，会把结构分也压成 0，因此所有正式数字都必须带 `--light-root` 产出。
  - 本轮没有做外部 `light ai check` 全量复核（单条约 10 s，220 条约 37 分钟），只保留进程内检查器口径。