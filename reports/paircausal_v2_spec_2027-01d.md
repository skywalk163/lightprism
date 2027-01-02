# 配对因果数据 v2 规格说明（2027-01d / T-1885）

## 结论

已用确定性生成器 `scripts/build_paircausal_v2.py` 产出 **3,000 条**合成修复配对，落到外部文件
`G:\t\paircausal_v2\paircausal_v2.jsonl`（3,652,000 字节，sha256
`4b368ab37b56f9f9ac2802a17e6bd4cb361c858761cd9cd5b8d69a8ff5d46e11`，**不入 git**）。
三类失败均衡覆盖：`checker_fail` 1,000 / `runtime` 1,000 / `semantic` 1,000。
与 `data/eval/ladder/L0..L3.json`、`data/eval/repair_pairs_smoke.jsonl`、`G:\t\paircausal_run\eval_pairs.jsonl`
的 id / 5-gram / 代码骨架重合检查均为 **0 命中**。本数据是候选资产，**不自动成为训练变量**、未启动任何训练。

## 数据格式

每行一个 JSON 对象（UTF-8，`sort_keys=True`，行尾 `\n`）：

| 字段 | 说明 |
| --- | --- |
| `sample_id` | `V2-<error_class>-<idx:04d>`，全局唯一 |
| `family` | `ARITH3-CHECKER` / `LIST-INDEX-RUNTIME` / `SCALE-SEMANTIC` |
| `task` | 用户任务文本 |
| `bug` | 注入缺陷说明 |
| `error_class` | `checker_fail` / `runtime` / `semantic` |
| `pre_code` | 修复前错误程序 |
| `pre_validation` | `ERR=CHECKER_FAIL`（checker_fail、semantic）或 `ERR=RUNTIME`（runtime） |
| `post_code` | 修复后正确程序 |
| `post_validation` | 恒为 `PASS` |
| `decisions` | 任务级决策字典（含 `EDIT`/`NEXT`/`RETRY`） |
| `decision_tokens` | 预决策 `<D:EDIT=PATCH>`、`<D:RETRY=YES>`，失败后 `<D:NEXT=EDIT>`、`<D:EDIT=PATCH>` |
| `sequence_marked` | 可训练/可解析序列：`<TASK>…</TASK>` + 预决策 token + `<CODE>pre</CODE>` + `<V:ERR=…>` + 失败后决策 token + `<CODE>post</CODE>` + `<V:PASS>` |
| `synthetic` | 恒为 `true` |

模板（标识符统一 `v2_<idx>_*` 前缀、数值取 101..899，避免与评测集偶然重合）：

1. `ARITH3-CHECKER`：pre 只加前两个数（缺第三数）→ checker fail；post 补加第三数。
2. `LIST-INDEX-RUNTIME`：pre 列表索引取越界值 → runtime error；post 改为合法索引。
3. `SCALE-SEMANTIC`：pre 把乘法写成加法（可运行但输出错）→ checker fail；post 改为乘法。

## 生成与确定性

```powershell
$env:TMP="G:\t"; $env:TEMP="G:\t"
python scripts\build_paircausal_v2.py --write-manifest
```

- 默认 `seed=20270102`，`random.Random(seed)` 顺序驱动 3,000 条；同 seed 重跑逐字节一致。
- 默认输出外部路径 `G:\t\paircausal_v2\paircausal_v2.jsonl`；`--out/--seed/--rows/--manifest` 可覆盖。
- 单测：`python -m pytest -q tests/test_paircausal_v2.py`（5 passed）。

## 防泄漏审计

审计字段见 `reports/paircausal_v2_manifest_2027-01d.json` -> `leakage_audit`：
方法为 `id + 5-gram(normalized token) + code skeleton overlap; any hit => reject`，
生成文本仅比较内容字段（`task` / `pre_code` / `post_code`），排除 `<TASK>/<CODE>/<V>/<D>` 结构 token；
任一来源命中即抛错拒绝生成。本次来源与结果：

| 来源 | sha256 | id 命中 | 5-gram 命中 | 骨架命中 |
| --- | --- | ---: | ---: | ---: |
| `data/eval/ladder/L0.json` | `626f7e2ae1d16a87843c63fccedf193d363970608646de5a7b011a26ee183be9` | 0 | 0 | 0 |
| `data/eval/ladder/L1.json` | `512b529abb678101c1d677aa66ea5494861df402351219c34632024637d6a9ca` | 0 | 0 | 0 |
| `data/eval/ladder/L2.json` | `bd8c735a874bdb083ece75ae05bb230d3ac85d5f77a5afd896acb15f35f08e26` | 0 | 0 | 0 |
| `data/eval/ladder/L3.json` | `46d77963b597aa9a40efd117cc0a467e9259d3f30b10e5f1b1cfd98c1e98e91a` | 0 | 0 | 0 |
| `data/eval/repair_pairs_smoke.jsonl` | `28d9b0386bb1ed570acd1ef019f530d04c38d8ba4bd8ec95e3738951182e9277` | 0 | 0 | 0 |
| `G:\t\paircausal_run\eval_pairs.jsonl` | `15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b` | 0 | 0 | 0 |

## 混合建议（仅建议，未生效）

- 当前 2027-01e 的 DECW025 单变量实验**不混入**本数据，保持唯一变量干净。
- 若后续证据选择“数据/课程”方向进入 DECSFT，建议先做单独小规模试训（只含 v2 3,000 对），
  再与旧 4,500 对做分组对照；若需混合，建议旧:新 = 9:1 或 4:1 起步（即 v2 占 10%–20%），
  并保留旧数据单臂作对照。任何混合比例与采样方式都必须先写入预注册并经用户确认后才生效。
- v2 的 `error_class` 均衡，可用于按失败类型做课程排序（先 `runtime`/`checker_fail` 再 `semantic`），
  但同样不自动生效。

## OpenI 上传与训练边界

- OpenI 上传目标（建议数据集名）：`skywalk163/lp-paircausal-v2-20270102`；上传前用
  `rows=3000` 与 `sha256=4b368ab37b56f9f9ac2802a17e6bd4cb361c858761cd9cd5b8d69a8ff5d46e11`
  复核，容器内拼装后也应再次 `sha256sum` 校验。
- 关系：旧 4,500 条配对（sha `ea8cef1a…`）保持不变；v2 为独立新增合成数据，不替换旧集合。
- 本数据**不自动成为训练变量**：是否进入 DECSFT、与旧 4,500 条如何混采、是否进入 2027-01e
  后续单变量实验，都必须先走预注册与用户确认；本轮不启动训练、不改 `mixed_train.py`、不改任何已有评测集。
