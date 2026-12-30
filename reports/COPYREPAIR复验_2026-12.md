# CopyCurriculum 复验与修复混采（T-1727：COPYFT2 / COPYREPAIR）

## 结论

- **T-1726 COPYFT（L0 60/60、L1 semantic 15/60、check_pass 52/60）G2 PASS 后，继续跑了两个后续实验验证方向稳定性并尝试提高 margin。**
- **COPYFT2**（从 COPYFT 继续 306 步 C3 全量同分布微调）：L0 60/60、L1 semantic **13/60**、check_pass 54/60；G2 FAIL（L1 13<15）。L1-09 从 0/5 升到 3/5，但 L1-04 从 4/5 掉到 0、L1-01 3→1、L1-10 5→3：继续同分布微调会过拟合/漂移，**COPYFT 恰好处于更好的平衡点**。
- **COPYREPAIR**（从 COPYFT2 再 306 步，数据 = C3 全量 35,325 行 + 修复复制集 20,000 行（倒序列表 12k + 三分数复制 8k），sha `c9efaa8c34fbdffe6329c766e18229361ddbf4986b4234c6d92867f7013aadf6`）：L0 **59/60**（truncated 1：`L0-08-04`）、L1 semantic **16/60（26.7%）**、check_pass 43/60、timeout 0、truncated 0；**G2 PASS**。输出模型 sha256 `7b0aefea83c199026d6318150d795b969c233d172feaebfae2b140b346a27b91`。
- 因此 **复制课程方向已复验：COPYFT 与 COPYREPAIR 两次 G2 PASS**；COPYREPAIR 把 semantic 从 15 提到 16（多 1 题 margin），其中 L1-11 达到 4/5（复制能力向其他题型迁移），L1-10 5/5，L1-05 3/5，L1-01 2/5，L1-04 1/5，L1-09 1/5。代价是 check_pass 从 52 降到 43（L1-02/06 变 NameError/空），但 G2 主判据仍通过。

## 两次实验数据

| 实验 | 初始化 | 数据 | 步数 | loss 首→末 / 均值 / 末50 | L0 | L1 sem | L1 cp | G2 |
|---|---|---|---:|---|---:|---:|---:|---:|
| COPYFT（T-1726，基准最佳平衡） | COPYCUR2(4275) | C3 全量 35,325 | 306 | 3.90322→0.16046 / 0.42604 / 0.16105 | 60/60 | 15/60 | 52/60 | PASS |
| COPYFT2 | COPYFT(4581) | C3 全量 35,325 | 306 | 0.15579→0.13569 / 0.14691 / 0.13737 | 60/60 | 13/60 | 54/60 | FAIL |
| **COPYREPAIR** | COPYFT2(4887) | **C3 全量 + repair_copy 20,000（共 55,325）** | 306 | 0.36314→0.15126 / 0.15758 / 0.15088 | **59/60** | **16/60** | 43/60 | **PASS** |

- 修复集 `scripts/build_repair_copy.py`：20,000 条唯一简单任务，全部 InProcChecker stdout 匹配；`reverse` 12,000（随机 4–7 元素 2..80 列表，倒序逐行打印；代码用 `设 下标 为 n-1; 当 下标 大于等于 0：打印 序列[下标]; 下标 减 1`，用于修复 L1-09 生成的“列表末尾多一个长度元素/首项错位”问题），`triple` 8,000（三分数按序复制输出）。数据 sha `9de2cd15041e30c60cd7452b82b97db1ae5c642ef09085ec8b10423d98e8fd31`。
- 合并数据 `translation_tasks.jsonl` = C3 35,325 行 + repair 20,000 行，55,325 行，sha `c9efaa8c34fbdffe6329c766e18229361ddbf4986b4234c6d92867f7013aadf6`；decisions 241 行原样（sha `c0ef890…`）。训练仍为 `--literal-loss-weight 1.0 --copy-loss-weight 1.0 --no-loss-mask`、seq 1024/batch 4/grad_accum 16、lr 3e-4、seed 20261112、AMP bf16。

## COPYREPAIR 逐组 semantic/check_pass

| L1 组 | semantic_ok | check_pass |
|---|---:|---:|
| L1-01 | 2/5 | 4/5 |
| L1-02 | 0/5 | 0/5 |
| L1-03 | 0/5 | 5/5 |
| L1-04 | 1/5 | 3/5 |
| L1-05 | 3/5 | 5/5 |
| L1-06 | 0/5 | 0/5 |
| L1-07 | 0/5 | 5/5 |
| L1-08 | 0/5 | 4/5 |
| L1-09 | 1/5 | 2/5 |
| L1-10 | 5/5 | 5/5 |
| L1-11 | 4/5 | 5/5 |
| L1-12 | 0/5 | 5/5 |

## 对方向判断的意义

1. 复制课程 + 全量微调并不是一次性偶然：COPYFT（15/60）与 COPYREPAIR（16/60）均 G2 PASS，方向可复验。
2. COPYFT2 的回落说明**微调步数/数据配比需要精细平衡**：继续纯 C3 同分布微调会漂移（L1-09 升但 L1-04/L1-10 降）；混入修复复制集后 semantic 与 L1-11 迁移提升，但 check_pass 下降（L1-02/06 结构退化），提示下一步应做 **复制课程 + C3 混合配比/早停选择**（例如同时监控 L0、check_pass 与 semantic，或按验证集选 checkpoint），不要无脑续训。
3. 当前推荐：**COPYFT（L0 60/60、L1 15/60、cp 52/60）作为稳健基线，COPYREPAIR（L0 59/60、L1 16/60）作为更高 semantic margin 的候选**；是否用于 T-0580 解锁由 owner 决定，本卡不自动解锁。
4. 红线：不改 L0/L1 题面/expect/checker/守卫/G2 阈值；不注入 eval 题面/expect/reference；不写 token/密钥；不提交数据/模型大文件。

## 产物

- `reports/t1358_copyrepair_g2_eval_2026-12.json`、`reports/t1358_copyft2_g2_eval_2026-12.json`
- `reports/copyrepair_summary_2026-12.json`
- `reports/t1358_copyrepair_train.log`
- `scripts/build_repair_copy.py`、`tests/test_copyrepair_artifacts.py`