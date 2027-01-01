# ENLighten 低秩+稀疏压缩探测（T-1807，2027-01，C500 真机）

- 结论：**no-go**（no scan entry satisfied all pre-registered gates with measured numbers）
- checkpoint：mode=slim file_sha256 `fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860` source_sha256 `f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7` step=4900 sha_match=True
- 平台：{"os": "Linux-5.15.0-46-generic-x86_64-with-glibc2.35", "system": "Linux", "machine": "x86_64", "python": "3.12.11", "torch": "2.8.0+metax3.3.0.2", "cuda_available": true, "device": "cpu"}
- 门槛：{"L0_counts_toward_min": 59, "L1_semantic_ok_min": 21, "val_loss_rel_increase_max": 0.05, "param_or_memory_reduction_min": 0.3}
- 原 checkpoint 未被写回：True

## 扫描配置与指标

- val_loss 口径：固定验证文本 = decisions.jsonl 前 16 条渲染序列（prompt_style=task）编码；1024-token 块最多 8 块，按 token 加权平均交叉熵；基线与各配置同一文本同一口径；MIX2 训练验证集（32 行尾部 holdout）不可得，绝对 val_loss 不与归档 0.17617 对比
- 基线 val_loss=0.7042553263160803 val_tokens=1165

| rank_ratio | sparsity | 参数降幅 | val_loss | val_rel_increase | L0 | L1 sem | L1 check_pass | decision |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.5 | 0.3 | 0.2927 | 1.062066614679001 | 0.508070404287336 | 60 | 0 | 6 | no-go |
| 0.25 | 0.5 | 0.6464 | 2.4542649445103986 | 2.484907891784815 | 41 | 0 | 1 | no-go |

> 不重写模型/训练器、不覆盖原权重（仅临时副本评估）、不改 G2/题面/checker/TokenSpace。
