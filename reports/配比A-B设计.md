# T-0559 配比 A/B 设计：压回决策密度

> 代码仓：`lightprism`（基线 `main`）　|　配置快照：`reports/ab_config_20261129.json`
> 生成方式：`PYTHONPATH=src python scripts/ab_config.py --out reports/ab_config_20261129.json`
> 校验方式：`PYTHONPATH=src python -m pytest -q tests/test_ab_config.py`
> 本机 Windows / Python 3.13，统计口径直接取 `DemoTrainer.prepare_data()`

## 一、问题与假设

`300m_2000` 那次训练用 `control_weight=3.0 / decision_repeat=30 / sft_repeat=2 /
err_repeat=5`。验收在**生成侧**实测控制 token 密度 **12.97%**（单条最高 **20%**），
而**训练集**决策密度只有 **2.04%**：模型学到的不是「什么时候该决策」，而是「多吐决策
token 更安全」——`<D:…>` 越写越多，控制 token 被当成低风险填充物。

直接诱因有两个，都在配比里：`_repeats()` 把 decision 样本重复 **30** 次（241 条真实决策
日志 → 7230 份进流），控制 token 损失权重再放大 **3.0** 倍。于是「决策 token 在损失里的
份额」被推到远高于它在文本里该有的位置。

**假设**：把 `decision_repeat` 降到 15、`control_weight` 降到 2.0，训练侧决策密度回到
2% 以内、控制 token 的损失份额腰斩，生成侧的「为了决策而决策」应当同步回落。本卡只做
**配比这一维**的对照设计；步数、模型、数据目录一律不动。

## 二、对照方法

唯一变量是两个配比旋钮，其余全部逐字相同：

| 项 | A 组（候选） | B 组（对照，现配置） |
|---|---|---|
| `--decision-repeat` | **15** | **30** |
| `--control-weight` | **2.0** | **3.0** |
| `--steps` | 2000 | 2000 |
| `--seed` | 20261112 | 20261112 |
| `--seq-len` | 512 | 512 |
| `--batch-size` | 4 | 4 |
| `--sft-repeat` | 2 | 2 |
| `--err-repeat` | 5 | 5 |
| `--translate-repeat` | 1 | 1 |
| 模型配置 | `configs/300m.json` | `configs/300m.json` |
| 数据目录 | `data/unified`（默认） | `data/unified`（默认） |

固定变量就是上表下半部分：**seed=20261112、steps=2000、seq_len=512、batch_size=4、
模型 `300m.json`**。步数相同是硬约束——步数差异一旦混进来，就分不清是配比还是训练量
在起作用。两组 argv 由脚本保证只在两个 `--xxx` 上不同（`tests/test_ab_config.py`
掩掉这两个 flag 的取值后逐字比对 argv，并比对 argparse 解析后的完整命名空间）。

两组的命令行（`python -m lightprism.demo.train_demo`，**不改 `train_demo.py` 任何默认值**）：

```
# A
python -m lightprism.demo.train_demo --config configs/300m.json --steps 2000 \
  --seq-len 512 --batch-size 4 --seed 20261112 --sft-repeat 2 --translate-repeat 1 \
  --err-repeat 5 --decision-repeat 15 --control-weight 2.0 --out-dir checkpoints/ab_A
# B
python -m lightprism.demo.train_demo --config configs/300m.json --steps 2000 \
  --seq-len 512 --batch-size 4 --seed 20261112 --sft-repeat 2 --translate-repeat 1 \
  --err-repeat 5 --decision-repeat 30 --control-weight 3.0 --out-dir checkpoints/ab_B
```

`--out-dir` 只在真跑时追加，用来分开产物目录；它**不属于配比变量**，所以不进 JSON 里
的 argv（argv 必须严格逐字相同，只差两个旋钮）。

## 三、训练侧 token 统计（`prepare_data()` 实测）

数据源：`data/unified/`（语料 392 文件 → train 372 / val 20），样本进流后统计。
密度口径 = **训练序列 token 口径**（语料 token + 重复进流样本 token，未计切块丢弃的
余块），分母两组不同，因为 `decision_repeat` 直接改变了进流总 token 数。

| 指标 | A（15 / 2.0） | B（30 / 3.0） | 变化 |
|---|---:|---:|---|
| 训练 token 总数 | 1,769,629 | 2,147,464 | −17.6% |
| 其中语料 token | 953,704 | 953,704 | 0（不随配比变） |
| 其中样本 token | 815,925 | 1,193,760 | −31.7% |
| 控制 token（结构+决策+验证） | 53,083 | 92,998 | −42.9% |
| 其中决策 token | 21,965 | 43,805 | −49.9% |
| **控制 token 密度** | **2.9997%** | **4.3306%** | −1.33 pp |
| **决策 token 密度** | **1.2412%** | **2.0398%** | −0.80 pp |
| loss 加权后控制 token 份额 | 5.8246% | 11.9562% | −6.13 pp |
| 切块后训练块数（seq_len=512） | 3,456 | 4,194 | −17.6% |
| 决策样本重复份数 | 3,615 | 7,230 | 减半 |

* A 组决策密度 **1.24% < 2%**，达标（B 组 2.04% 正是超出 2% 线的现状）。
* 「loss 加权后控制 token 份额」= `w·C / (w·C + (T−C))`，w 为 `control_weight`。
  这个数才是模型真正感受到的控制 token 压力：B 组 11.96% ≈ 生成侧实测的 12.97%，
  说明「训练份额 ≈ 生成密度」这条经验关系在那个量级上是成立的；A 组降到 5.82%。
* 按「A/B 训练侧控制密度之比 × B 组实测生成侧 12.97%」线性缩放，A 组生成侧控制密度
  粗估 ≈ **8.98%**。**这只是排期用的启发式估算，不是判据**；真实数值必须由 T-0558
  生成侧评测给出（写进 `reports/ab_config_20261129.json` 的
  `groups.A.expected.generation_control_density_projection`，并标了 `projection_note`）。

## 四、观测指标（全部来自 T-0558 无约束评测工具）

两组各训 2000 步后，**用同一套无约束生成**（不加任何结构约束解码、不裁剪、不重试）
各跑一批任务，取这四项：

| 指标（T-0558 key） | 含义 | 方向 |
|---|---|---|
| `control_token_density` | 生成侧控制 token 密度（含单条最大值） | 越低越好，这是主判据 |
| `unconstrained_structure_legal_rate` | 无约束生成的结构合法率（`<CODE>` 配对、结尾 `<V:…>`） | 不得低于 B |
| `repeat_rate` | 重复率（n-gram / 行级重复） | 不得高于 B |
| `semantic_accuracy` | 语义正确率（任务可判定结果） | 不得低于 B |

**为什么必须是无约束口径**：带约束解码时结构合法率是状态机强制的，测不出模型自己的
倾向；`<D:…>` 也可以在约束下被强行补齐。只有无约束生成才能看到「模型自发想吐多少控制
token」。T-0558 的 `constrained` 分支只作对照，不进判据。

## 五、判定规则

1. **主判据**：A 组 `control_token_density` 明显低于 B 组（且单条最大值也下降）。
2. **不恶化**：A 组 `unconstrained_structure_legal_rate` 不低于 B（容差 0.5 个百分点，
   视作采样噪声）；`repeat_rate` 不高于 B；`semantic_accuracy` 不低于 B。
3. 1 与 2 同时成立 → **采纳 A**（`decision_repeat=15 / control_weight=2.0`），并把
   `demo/train_demo.py` 的默认值改动单独开卡讨论（本卡不许动默认值）。
4. 若密度降了但语义/结构掉点 → **不采纳**，回退到「只降 `control_weight`、保留
   `decision_repeat=30`」的下一轮 A/B（把决策重复留够、只压损失权重）。
5. 若密度没降 → 说明问题不在配比而在步数 / 语料占比，转下一张卡查训练量维度。

**只看 val loss 不算数。** val loss 是文本 token 主导的加权交叉熵，控制 token 加权后它
甚至可能因为「少吐控制 token」而变差；拿它当判据会把结论带反。本设计里 val loss 只作为
训练是否收敛的体检项记录，不参与取舍。

## 六、风险与边界

* **降重复可能让决策 token 学不牢**：decision 份数减半后，241 条日志的有效曝光变少，
  决策序列的拟合可能变差。这正是 `semantic_accuracy` / `structure_legal_rate` 要一起看
  的原因；若只有密度降、语义掉，按 §5 第 4 条回退。
* **生成侧密度不完全由配比决定**：单条最高 20% 的极端样本说明还有采样/温度因素。本轮
  只锁配比一维，采样参数两组必须一致（T-0558 跑的时候用同一套解码参数）。
* **统计口径**：JSON 里的密度是训练序列 token 口径（未计切块丢弃的余块），与
  `train_openi.py` 的 `decision_density`（训练序列 id 口径）不同，不能和生成侧数字混用；
  两份口径都在 JSON 里标了 `density_scope`。
* 本卡**不跑训练**、不产生 checkpoint，只交付配置、统计与判定规则；真实结论要等两组各
  2000 步跑完 + T-0558 评测。

## 七、验收

```
PYTHONPATH=src python -m pytest -q tests/test_ab_config.py     # 9 passed
PYTHONPATH=src python scripts/ab_config.py --out reports/ab_config_20261129.json
```

* **POSIX 口径实跑通过**（fb98 / FreeBSD 15.1 / Python 3.12.13，`sh` 下按卡面原文执行）：
  pytest `9 passed`（rc=0）；`ab_config.py --out reports/ab_config_20261129.json` rc=0，
  产物 7960 字节，`checks.differs_only_in` = `["decision_repeat","control_weight"]`、
  `unexpected_diffs` = `[]`。
* **Windows 本机**：本机 cmd/PowerShell 不吃 `VAR=value cmd` 前缀，等价写法是
  `$env:PYTHONPATH='src'; python ...`，同样 9 passed / rc=0。
* Windows 上 hive 的 verify 会先在命令位把裸 `python` 换成解释器绝对路径，再交给
  `hive_compat` 认 `VAR=value` 前缀；换完以后 `hive_compat` 认不出解释器命令，
  前缀就落到 cmd 手里报「'PYTHONPATH' 不是内部或外部命令」→ rc=1。这是**验收器
  的环境假红**，不是产物失败（同一提交在 FreeBSD 上按原样命令两条都 rc=0）。
  Windows 侧的 `changed_files` 只含 `scripts/ab_config.py`、`tests/test_ab_config.py`、
  `reports/配比A-B设计.md`；`reports/ab_config_20261129.json` 是 verify 跑出来的产物，
  按「不越出允许路径」的纪律没有进提交。
