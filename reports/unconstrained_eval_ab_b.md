# 无约束评测 · ab_b

- 生成时间：2026-11-30T10:33:14+08:00
- checkpoint：`/work1/share/ac7sc1ejvp/lp_out/ab_b/model.pt`
- 口径：`constrain_structure=False`（裸生成），外部 checker = `python -X utf8 -m cli.light ai check --json --no-corpus --run --timeout N <file>；期望输出比对用 python -X utf8 -m cli.light run <file>`
- checker 状态：**unavailable**（no_light_root）

## 汇总

| 指标 | 有约束（产品列） | 无约束（能力列） |
|---|---|---|
| 结构合法率 | 6/6 = 100.00% | 2/6 = 33.33% |
| 语义正确率 | — | 0/6 = 0.00% |
| 决策 token 密度（均值） | — | 5.53% |
| 控制 token 密度（均值） | — | 9.34% |
| 生成 `<V:PASS>` 条数 | — | 1 |
| 其中被记成通过 | — | **0** |
| 外部 checker 复核条数 | — | 0/6 |
| 重复退化条数 | — | 3 |
| 空代码段条数 | — | 4 |

> 语义未复核（checker 不可用或未覆盖全部非空代码段）

## 无约束逐条

| # | prompt | 结构合法 | 代码段 | 决策密度 | 生成 <V:PASS> | 重复退化 | checker | 语义 |
|---|---|---|---|---|---|---|---|---|
| sort-files | 把 文件列表 = ["b.txt", "a.txt", "c.txt"] | ❌ | 空 | 0.00% | 否 | 否 | skipped | 不通过 |
| json-field | 读取 配置.json 里的 名字 字段并打印出来 | ❌ | 空 | 0.00% | 否 | 是 | skipped | 不通过 |
| fix-add | 修正这段代码并打印结果：def add(a, b) return a + | ❌ | 空 | 0.00% | 否 | 是 | skipped | 不通过 |
| list-sort | 把 数字列表 = [3, 1, 2] 从小到大排序，然后打印排序后的列表 | ❌ | 空 | 0.00% | 否 | 是 | skipped | 不通过 |
| even-check | 判断 7 是否为偶数，是就打印 真，否则打印 假 | ✅ | 有 | 20.69% | 否 | 否 | unavailable | 不通过 |
| text-replace | 把文本 "abcabc" 里的 "ab" 全部替换成 "xy"，然后打印 | ✅ | 有 | 12.50% | 是 | 否 | unavailable | 不通过 |

## 有约束对照（产品列，不能当能力）

| # | prompt | 结构合法 | 代码段 | 决策密度 | 生成 <V:PASS> | 重复退化 | checker | 语义 |
|---|---|---|---|---|---|---|---|---|
| sort-files | 把 文件列表 = ["b.txt", "a.txt", "c.txt"] | ✅ | 有 | 7.81% | 是 | 是 | not_run | 不通过 |
| json-field | 读取 配置.json 里的 名字 字段并打印出来 | ✅ | 有 | 10.94% | 是 | 是 | not_run | 不通过 |
| fix-add | 修正这段代码并打印结果：def add(a, b) return a + | ✅ | 有 | 7.81% | 否 | 是 | not_run | 不通过 |
| list-sort | 把 数字列表 = [3, 1, 2] 从小到大排序，然后打印排序后的列表 | ✅ | 有 | 9.38% | 是 | 是 | not_run | 不通过 |
| even-check | 判断 7 是否为偶数，是就打印 真，否则打印 假 | ✅ | 有 | 9.38% | 是 | 是 | not_run | 不通过 |
| text-replace | 把文本 "abcabc" 里的 "ab" 全部替换成 "xy"，然后打印 | ✅ | 有 | 7.81% | 是 | 否 | not_run | 不通过 |

## 固定 prompt 集

- `sort-files`：把 文件列表 = ["b.txt", "a.txt", "c.txt"] 按字典序排序，然后逐行打印每个文件名（期望 stdout：'a.txt\nb.txt\nc.txt'）
- `json-field`：读取 配置.json 里的 名字 字段并打印出来（无固定期望输出）
- `fix-add`：修正这段代码并打印结果：def add(a, b) return a + b；调用 打印(加(1, 2))（期望 stdout：'3'）
- `list-sort`：把 数字列表 = [3, 1, 2] 从小到大排序，然后打印排序后的列表内容（期望 stdout：'1 2 3'）
- `even-check`：判断 7 是否为偶数，是就打印 真，否则打印 假（期望 stdout：'假'）
- `text-replace`：把文本 "abcabc" 里的 "ab" 全部替换成 "xy"，然后打印替换后的文本（期望 stdout：'xycxyc'）
