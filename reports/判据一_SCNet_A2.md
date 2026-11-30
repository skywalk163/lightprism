# 单变量回退 A/B：只降 `control_weight`（SCNet 2000 步）

- 任务：T-0569（依赖 T-0567 评测集、T-0568 判定口径）
- 日期：2026-11-30
- 平台：SCNet 华中一区【A区】，cluster `20091`，队列 `hx1hdnormal`，节点 `a02r3n19`，DCU×1
- 训练作业：`1286182`（`lp-a2-train-eval2`），`statC`，715 s；其中训练 544.65 s
- 评测：同作业内跑 36 条无约束评测，外部 checker `ok`

## 结论

**不采纳 A′（`decision_repeat=30 / control_weight=2.0`），维持 B（`30 / 3.0`）。**

按 T-0559 判定规则逐条对照：

| 判定项 | A′ | B | 结果 |
|---|---:|---:|---|
| 主判据：控制 token 密度明显低于 B（且单条最大值下降） | **11.07%**（最大 50.00%） | **8.76%**（最大 31.03%） | ❌ 反升 2.31pp，最大值也升 |
| 不恶化：结构合法率不低于 B（容差 0.5pp） | 14/36 = **38.89%** | 17/36 = **47.22%** | ❌ 低 8.33pp |
| 不恶化：语义正确率不低于 B | 1/36 = **2.78%** | 2/36 = **5.56%** | ❌ 低 1 条 |
| 不恶化：重复退化不高于 B | **18** 条 | **15** 条 | ❌ 多 3 条 |

主判据就没过（密度升了），三条「不恶化」也全部反向，命中设计文档规则 5：**问题不在 `control_weight` 这个配比维度**，下一轮应查训练量 / 语料占比，而不是继续在损失权重上微调。

## 1. 训练事实

两组只差一个变量，其余逐字相同：

| 项 | A′（本次新训） | B（T-0561 复用） |
|---|---|---|
| `decision_repeat` | 30 | 30 |
| `control_weight` | **2.0** | **3.0** |
| steps / seq_len / batch | 2000 / 512 / 4 | 2000 / 512 / 4 |
| seed | 20261112 | 20261112 |
| 配置 / 设备 / AMP | `configs/300m.json` / cuda:0(DCU) / off | 同左 |
| 训练块 / token | 4194 / 2,147,328 | 4194 / 2,147,328 |
| 控制 token（加权前） | 92,998（4.3306%） | 92,998（4.3306%） |
| 决策 token（加权前） | 43,805（2.0398%） | 43,805（2.0398%） |
| 最终 val loss | 2.58563 | 2.53992 |

- 训练侧「loss 加权后控制 token 份额」按 `w·C/(w·C+(T−C))` 计算：B 11.96% → A′ **8.30%**，即模型真正感受到的控制 token 压力确实降了 3.66pp。
- 但生成侧控制 token 密度反而从 8.76% 升到 11.07%。**「降损失权重 ⇒ 降生成密度」这条经验关系在本次不成立。**
- val loss 只作收敛体检，不参与取舍（按设计文档口径）。A′ 的 val loss 更高，说明 2000 步下也没训得更充分，不能用它反推配置优劣。

执行备注：首个作业 `1286176` 因 `scnet_run.sh` 解析到系统 `python3`、`torch.cuda.is_available()=False`，1 秒即中止；改为显式 `LP_PYTHON` 指向 `/public/home/skywalk/venv-lp/bin/python` 后重提 `1286182`，训练与评测均 rc=0。

## 2. 评测事实（同一口径）

- 36 条固定集（T-0567），`--max-new-tokens 160`，`constrain_structure=False`。
- 外部 checker：`python -m cli.light ai check --json --no-corpus --run --timeout 60`，状态 `ok`。
- 语义通过 = checker 放行 **且** stdout 与期望一致；空 `<CODE>` 留在分母；`<V:PASS>` 一律不计通过。

| 指标 | A′ | B | 差值（A′−B） |
|---|---:|---:|---:|
| 结构合法率 | 14/36 = 38.89% | 17/36 = 47.22% | **−8.33pp** |
| 语义正确率 | 1/36 = 2.78% | 2/36 = 5.56% | −1 条（−2.78pp） |
| 控制 token 密度（逐样本均值） | **11.07%** | **8.76%** | **+2.31pp** |
| 控制 token 密度（单条最大） | **50.00%** | 31.03% | +18.97pp |
| 决策 token 密度（均值 / 最大） | 3.30% / 21.43% | 5.60% / 20.69% | −2.30pp |
| 重复退化 | 18 | 15 | +3 |
| 空代码段 | 22 | 19 | +3 |
| 生成 `<V:PASS>`（计通过 0） | 17 | 17 | 0 |
| checker 复核 / 其中 ok | 14/14 / 7 | 17/17 / 12 | — |
| 160 token 截断 | 19 | 19 | 0 |

- A′ 唯一语义通过的样本是 `ls-04`（求最大值），B 通过 `tx-03` 与 `ls-04`；A′ 丢掉了 `tx-03`。
- 语义只差 1 条、其 Wilson 区间（A′ [0.49%, 14.17%]、B [1.54%, 18.14%]）大幅重叠，单看语义不能宣称显著差异；但**主判据密度反向 + 结构低 8.33pp（远超 0.5pp 容差）+ 退化多 3 条**，结论不依赖单条语义。

## 3. 产物与复现

| 文件 | 说明 |
|---|---|
| `lightprism_runs/300m_ab_a2/model.pt` | A′ checkpoint，1,029,078,226 B，sha256 `43c7947f36f2d65dc740cc129496e8126fcfe2099ff009ea4f589ac25466cdfb` |
| `lightprism_runs/300m_ab_a2/train_log.json` | 完整 2000 步日志，sha256 `108d6bf122b9eb6459e9d3081c3358c73c1d9939d839c597bc682783fc200e8e` |
| `reports/unconstrained_eval_ab_a2.json` | A′ 的 36 条原始评测产物（checker ok） |
| `reports/判据一_SCNet_A2.md` | 本报告 |

**归档说明：checkpoint 按既有 A/B/基线同样口径，`.gitignore` 本地归档——本机有、远端无。** 如需分发另开卡决定 LFS/releases，本卡未改 `.gitignore`。

作业内实际命令（节选）：

```bash
source /public/software/compiler/dtk-26.04/env.sh
cd /work1/share/ac7sc1ejvp/lightprism
export PYTHONPATH=src
OUT=/work1/share/ac7sc1ejvp/lp_out/a2_train
env LP_PYTHON=/public/home/skywalk/venv-lp/bin/python \
    LP_PRESET=300m LP_STEPS=2000 LP_DEVICE=cuda:0 LP_AMP=off LP_OUT=$OUT \
    LP_EXTRA="--decision-repeat 30 --control-weight 2.0" \
    bash scripts/scnet_run.sh train
python -m lightprism.demo.eval_unconstrained \
  --ckpt $OUT/model.pt --label ab_a2 --out-dir $OUT \
  --tasks-file /public/home/skywalk/unconstrained_tasks.json \
  --max-new-tokens 160 --no-constrained-baseline \
  --light-root /public/home/skywalk/lp_scnet_judge1/light \
  --device cuda:0 --checker-timeout 60
```

B 组直接复用 T-0561 的 `300m_ab_b` checkpoint（未重训），评测复用 T-0568 在同一 36 条集、同一 checker 下的 `reports/scnet_judge1_ab_b.json`，两组评测口径一致。

## 4. 下一步

1. **停止在 `control_weight` 上继续微调**（规则 5）：2.0 与 3.0 都出现高密度，且 2.0 更差；该维度不是有效旋钮。
2. 下一轮查**训练量**：2000 步、2.1M token 对 257M 参数明显偏少（val loss 仍 2.59），可先做 4000/8000 步的同一配比对照，仍以无约束评测为准。
3. 若训练量不是原因，再查**语料占比**（decision 样本 241 条重复 30 份）与解码侧抑制（如决策 token 的 presence penalty），但都必须单独开卡、单变量验证。

## 5. 局限

- n=36：单条差异 = 2.78pp，语义/退化的 1~3 条变化不宜过度解读；本次结论主要建立在「密度反向」这一主判据上。
- 单 seed、单次训练；2000 步未收敛，配置间差异可能混有训练噪声。
- 19/36 样本在 160 token 处截断；截断样本按实际输出评测，不额外放宽。
- 空代码段不送 checker，但保留在分母；A′ 的 22 条空代码会同时压低结构与语义。