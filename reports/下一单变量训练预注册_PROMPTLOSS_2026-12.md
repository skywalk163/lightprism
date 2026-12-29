# LightPrism PROMPTLOSS 单变量训练预注册（T-1543 产出，2026-12）

> 性质：**预注册文档，零新增训练**。基于 T-1542（ALIGN100 失败归因，见 `reports/ALIGN100失败归因_2026-12.md`）写死下一张训练卡 **PROMPTLOSS** 的唯一变量、冻结配置、主判据与红线。数据沿用 T-1541 ALIGN100，不重建、不改数据；本卡不启动训练。

## 1. 基线（固定）

| 臂 | 训练数据 | 训练 loss 掩码 | 结果（C500 同驱动 L0 60 + L1 60） |
|---|---|---|---|
| T-1358 | 25% 简单短解 + 26,494 长池 | `loss_mask=True`（prompt 权重 0） | L0 51/60；L1 0/60、check_pass 44 |
| SYN25-C（T-1490） | 25% 复合短解 + 26,494 长池 | `loss_mask=True` | L0 47/60；L1 0/60、check_pass 30 |
| **ALIGN100（T-1542）** | 35,325 行全对齐短解（long 0），7,920 唯一、24 族、重复 4–5 次 | `loss_mask=True`（prompt 权重 0） | **L0 60/60**（trunc 0）；**L1 0/60**、check_pass 39、trunc 0、timeout 0；`段落` 10、`遍历` 18 |

**T-1543 归因核心证据：**
1. ALIGN100 训练 `sample_tokens=5,394,328`、`train_blocks=5,267`；306 step × 64 block = 19,584 block 抽 ≈ **3.72 轮**，同一 7,920 唯一短解池被反复训练。
2. loss 从 2.56589 降到 **0.11985**（末 50 步均值 0.15132，末步 code loss 0.09729）——对训练池高度拟合（模板记忆）。
3. 训练 `loss_mask=True`：`encode_with_mask` 将 `<TASK>…</TASK>` prompt token 权重设为 **0.0**，模型从未被要求预测/重建题面 token（含列表、数字、字符串操作数）。
4. L1 输出：39 道可跑题全部是 24 族模板/常量复现（L1-04 输出 `[50,65,49,49,49,49,41]` 而题面是 `[20,23,28,21,4,3]`；L1-08 复现评级分档模板；L1-12 复现 `阿宁/阿白` 模板），无一道绑定题面操作数；21 道失败为 ParseError 5/LexerError 5/TypeError 7/NameError 4。
5. 结论：结构/截断已被 ALIGN100 修复（L0 60/60、L1 0 截断），当前瓶颈是**语义参数绑定**；prompt token loss 权重 0 是直接可疑原因。

## 2. 下一张卡的唯一变量

**变量：训练 loss 掩码 — prompt token loss 权重 0 → 1（训练命令追加 `--no-loss-mask`，即 `loss_mask=False`）。**

- 具体定义：仅训练命令由 T-1542 的默认 `loss_mask=True`（`encode_with_mask` 把 `<TASK>…</TASK>` 权重置 0）改为追加 **`--no-loss-mask`**；此时 `train_demo.py` 走 `encode_with_weights`（非 prompt 掩码），题面 token、code、结构/控制 token 全部按各自权重计 loss（prompt 权重 1.0）。
- 其余完全不动：训练数据（T-1541 ALIGN100，sha `cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620`）、base、步数 306、token 预算 20,054,016、seed、lr、warmup、structure_weight、模型配置、词表、渲染模板、评测驱动与 G2 阈值。
- 为什么选它（而不是其他单变量）：
  - **不选数据再改**：ALIGN100 已让 100% 样本 prompt-code 对齐且 L0 60/60；问题不是数据是否对齐，而是 loss 从未要求模型学题面 token。
  - **不选加步数**：ALIGN100 已 3.72 轮、loss 0.12 过拟合；加步数不解决 prompt 权重 0。
  - **不选换题型/比例**：SYN25-C/SYN50/ALIGN100 三次都不绑定操作数；先检验单一直接开关 `--no-loss-mask`。
  - 该变量只改训练 loss 掩码一个开关，数据和模型完全复用，最干净对照：若 L1 语义上升，证明 prompt loss 是绑定关键；若仍 0/60，则排除该变量，下轮另开卡考虑输出监督/容量/目标函数等。

## 3. 数据与训练前预检（沿用 T-1541，不重建）

| 项 | 固定值 |
|---|---|
| 数据路径 | 容器 `/home/lightprism/align100_work/data/align100/translation_tasks.jsonl`（35,325 行全对齐短解，simple 17,662 + multi 17,663，long 0，7,920 唯一，24 族 1,471/1,472，min_reuse=4/max_reuse=5） |
| 数据 sha256 | `cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620`（43,815,346 B） |
| decisions | `/home/lightprism/align100_work/data/align100/decisions.jsonl` 241 行 sha `c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668` |
| base | `/home/lightprism/t1358_data/model_fp16_nop.pt`，step=3663，sha `c5ec3971bba8981716944e17aafaf27e688e07de125ac77c98ecff819cda055c` |
| 数据红线 | 不重建/不改 ALIGN100 数据、不修改 T-1541 审计/构建器；预检 sha/行数/base step/decisions 任一不符立即停止回交 owner |

## 4. 训练配置与预算（冻结，唯一追加 `--no-loss-mask`）

| 项 | 固定值 |
|---|---|
| 模型配置 | `configs/300m.json` |
| 续训 | step 3663 → 3969，306 optimizer step，20,054,016 token（seq 1024 × batch 4 × grad_accum 16） |
| 优化/正则 | lr 3e-4，warmup 0，structure_weight 0.3，activation checkpointing，bf16 |
| seed / prompt | seed 20261112，`--prompt-style task`，渲染模板不变（`<TASK>…</TASK>\n<CODE>…</CODE>\n<V:PASS>\n`） |
| loss 掩码（唯一变量） | **`--no-loss-mask`**（`loss_mask=False`，prompt token 权重 1.0；T-1542 默认 `loss_mask=True` prompt 权重 0） |
| 数据目录 | `/home/lightprism/align100_work/data/align100`（不改） |
| 输出目录 | `/home/lightprism/promptloss_work/out/PROMPTLOSS`（独立目录，避免覆盖 ALIGN100 模型） |
| 设备/时长 | 1×MetaX C500 64GB；预计约 45–50 分钟训练 + 约 4–6 分钟全量评测 |
| 预算红线 | 只允许一次 306 步训练；失败不追加第二次、不加变量、不重挑 seed |

## 5. 评测驱动（同 T-1358/T-1485/T-1486/T-1490/T-1542）

- C500 加载 `PROMPTLOSS/model.pt`；`max_new_tokens=480`、贪心、`constrain_structure=True`、`max_same_token_run=0`、`InProcChecker(light src)` + `_norm_stdout(stdout)==_norm_stdout(expect)`；
- L0 60 + L1 60 全量、逐题保存 code/stdout/expect/check_pass/semantic_ok/truncated/check_error 等；
- 驱动层 10s SIGALRM 超时保护，超时记 `check_pass=False`/`semantic_ok=False`、`check_timeout` 计数、样本留 60 分母；
- 冻结题面（含 L1-02/06/12 缺操作数题面）、checker、守卫、G2 阈值不改。

## 6. 主判定（预注册固定，不得事后改）

| 主判据 | 目标 | 说明 |
|---|---:|---|
| **L1 语义 `semantic_ok`** | **≥ 15/60（25.0%）** | 必须达到 |
| **L0 结构 `counts_toward`** | **≥ 51/60（85.0%）** | 必须保持 |
| G2 综合 | 两项同时满足 | `pass=true` 仅记「PROMPTLOSS 单变量有效」；是否进入 G2 复核/T-0580 解锁由 owner 决定，本预注册不自动解锁 T-0580 |

- **通过**：两项同时满足 → 记「prompt token loss 权重 0→1（`--no-loss-mask`）」单变量有效；仍不自动解锁 T-0580。
- **不通过**：任一项未达 → 如实记失败（含 L1 逐题归因、`段落`/`遍历` 输出率、模板/常量比例、truncated/timeout、L0 变化、数据/模型 sha256、loss/耗时）；不调阈值、不改题面/checker/守卫、不追加第二变量、不重挑 seed；下一轮另开新卡重新预注册。
- **次级诊断（只报告）**：L1 `check_pass`、`truncated`/`check_timeout`、`段落`/`遍历` 输出题数、模板/常量题数、逐族 semantic、L0 `loop_ge100`/`blank_ratio_mean`/`natural_close`；次级变好不能替代主判据。
- **训练记录**：保存 train_meta/train_done/train_log.json 与原始训练日志，报告首末/均值/末 50 步 loss；训练日志 `reports/t1358_promptloss_train.log`（含 T-1543/T-1544/PROMPTLOSS、数据/base/模型 sha、命令、起止与耗时）。

## 7. 红线（训练卡必须遵守）

1. 唯一变量：训练 loss 掩码 prompt 权重 0→1（`--no-loss-mask`）；不得同时改数据、base、步数 306、token 预算 20,054,016、lr、warmup、seed、structure_weight、模型配置、词表、渲染模板或评测口径。
2. 数据红线：沿用 T-1541 ALIGN100 数据，不重建/不修改/不追加样本；100% InProcChecker evidence、防污染 0 门禁保持。
3. 评测红线：不改 L1-02/06/12 缺操作数题面、不改 `InProcChecker`/`_norm_stdout`/约束解码/守卫/G2 阈值（L0 51/60、L1 15/60）；`<V:PASS>` 自吐或 `check_pass` 不等于语义通过；空代码/截断/超时保留 60 分母。
4. 记录红线：不修改 T-1358/T-1484–T-1543 既有报告/JSON/脚本/数据；不启动/不解封 T-0580；不重启 983034/SCNet；不跨平台外推；容器不落 OpenI token；模型/数据大文件不提交 git。
5. 预算红线：只允许一次 C500 306 步训练（约 45 分钟）；失败不追加第二次训练、不加第二变量。

## 8. 风险与边界

- **loss 目标风险**：prompt token 权重 1.0 后 loss 数值不可与 T-1542 的 0.11985 直接比较（量纲/组成不同）；本卡只看 G2 主判据，报告需分别记录 prompt/code/structure/validation 分项 loss。
- **过拟合风险**：数据仍是 7,920 唯一短解池、3.72 轮；全序列 loss 可能更强化模板记忆而非参数绑定，若仍 0/60 则如实记失败并排除该变量。
- **L0 风险**：prompt loss 可能占用模型容量导致结构下降；若 L0 <51 即主判据失败，不临时调权重/步数补救。
- **可达上限**：L1-02/06/12 缺操作数（15 题）只读上限仍为 45/60；G2 的 15/60 需在可答 45 题中答对 ≥1/3，阈值不变。
- **平台边界**：仅 1×MetaX C500 64GB 单卡先导，不冒充 OpenI A100/DCU/SCNet 官方结果。
- **执行顺序**：本卡 T-1543 预注册合入 → 开 PROMPTLOSS 单变量训练卡（T-1544，数据无需再建卡，直接按第 3 节预检后训练）→ 报告/测试合入；不跳过本预注册。