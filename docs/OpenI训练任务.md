# OpenI 云脑「训练任务」适配

本页只讲**训练任务**（提交命令即走、无交互容器）这条路径。
调试任务（JupyterLab 终端、4h 上限、手动打包下载）用 `scripts/openi_run.sh`，两者不要混。

| | 调试任务（`openi_run.sh`） | 训练任务（`openi_job.sh`） |
|---|---|---|
| 容器 | 有终端，人能进去 | 无终端，只有日志 |
| 时长 | 单次 ≤ 4 小时 | 不限；脚本结束或积分耗尽即停 |
| 产物 | `pack` 打成 tar.gz，网页文件树右键下载 | 必须写 `output_path` + `upload_output()`，平台保留 30 天 |
| 适合 | 改代码、摸环境、看中间量 | 正式跑、长时间跑、A/B 串跑 |

平台侧依据：[环境初始化](https://openi.pcl.ac.cn/docs/cloudbrain/codepath.md)、
[训练任务](https://openi.pcl.ac.cn/docs/cloudbrain/train/train.md)。

## 1. 提交前要准备的三件事

1. **代码在 OpenI 仓库里**。训练任务按仓库挂载代码，容器内路径是
   `c2net_context.code_path + '/<仓库名小写>'`，本仓即 `/code/lightprism`。
2. **镜像要自带 torch + CUDA**。推荐 `ubuntu22.04-cuda11.8.0-py310-torch2.1.0` 一类；
   不要用 CPU 版 torch 镜像再 `pip install torch` 去「修」CUDA，会互相覆盖。
3. **不需要挂数据集**。`train_openi.py` 把词表和 371 条 SFT 样本以 zlib+base64 内嵌，
   单文件即可训练；要换真实语料才用 `--data-dir`。

## 2. 表单怎么填

| 字段 | 值 |
|---|---|
| 项目 / 仓库 | 你推到 `openi.pcl.ac.cn` 的 `lightprism` 仓库 |
| 任务类型 | 训练任务（GPU，云脑一；**不要选 NPU/GCU 集群**，本脚本只走 CUDA 路径） |
| 镜像 | 带 cuda 的 torch 镜像，见上 |
| 资源规格 | 1 × V100 16G 起（demo 足够）；300m 建议 32G 卡或降 batch |
| 数据集 | 不挂 |
| 超参数面板 | **留空**（原因见 §4 的「不要用超参面板」） |
| 启动命令 | `bash /code/lightprism/scripts/openi_job.sh`（多档自愈改 `openi_autotrain.sh`，见 §5） |

启动命令等价于 `all`：体检 → 纯标准库自检 → 训练。只想练一次不体检，就用 `run`。

## 3. 启动命令与旋钮

```bash
bash /code/lightprism/scripts/openi_job.sh          # doctor + selfcheck + run
bash /code/lightprism/scripts/openi_job.sh doctor   # 只体检，几十秒，先跑这个
bash /code/lightprism/scripts/openi_job.sh selfcheck# 纯标准库自检，秒级，不需要 GPU
bash /code/lightprism/scripts/openi_job.sh run      # 只训练
```

环境变量写在启动命令前面即可（`LP_PRESET=300m bash ...`）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `LP_PRESET` | `demo` | `demo`（3.4M）/ `300m`（降 batch 4、seq 512，防 16G 卡 OOM） |
| `LP_EPOCHS` / `LP_BATCH` / `LP_SEQ` / `LP_LR` | 脚本默认 | 覆盖超参；不填走 `train_openi.py` 的默认 |
| `LP_AMP` | `auto` | V100 上 auto 落 fp16；`bf16` 在 V100 会被拒，别硬开 |
| `LP_EXTRA` | 空 | 追加其它参数，如 `"--decision-policy rule --group-split"` |
| `LP_BUDGET_MIN` | `0`（不限） | >0 时用 `timeout` 收尸，rc=124，产物保留 |
| `LP_NO_UPLOAD` | `0` | =1 不回传（排障用；正式跑别开） |
| `LP_ALLOW_CPU` | `0` | =1 允许无 GPU 跑，只验流程，数字不能当 GPU 结论 |
| `LP_ROOT` / `LP_REPO` | 自动 | 手动指定仓库根 / 仓库目录名，c2net 解析失败时的兜底 |

## 4. 两个必须知道的坑

**不要用平台的超参面板。** 面板里的超参会作为 `--key value` 追加到启动命令行末尾，
而 `train_openi.py` 用的是 `parse_args()`（严格模式），多一个未知参数直接
`unrecognized arguments` 退出。要调参就用上表的 `LP_*` 环境变量——平台不碰命令行。
（想改用超参面板，得先把 `main()` 改成 `parse_known_args()` 并打印被忽略的参数，
那是改训练脚本本体，不在本脚本范围内。）

**`/code` 一般是只读挂载。** 脚本默认传 `--no-report-to-repo`，不往仓库 `reports/` 写
`探针实验_<日期>.{md,json}`；报告只落 `output_path`。想留仓库副本就在调试任务里跑。

## 5. 自愈跑批（`openi_autotrain.sh`）

训练任务没人守着，出事得自己收。`openi_autotrain.sh` 在 `openi_job.sh` 外面包一层「巡尸 + 换档重试」：

| 症状 | 判定依据（扫日志） | 处置 |
|---|---|---|
| 显存不够 | `CUDA out of memory` / `OutOfMemoryError` | batch 减半、seq 压到 512，重试 |
| 数值崩了 | `loss=nan` / `loss=inf` | 先关 AMP，再不行 lr 减半，重试 |
| 卡死 | `LP_STALL_MIN`（默认 15）分钟没有新的 `[tag] epN step M/T` 行 | kill，原档重试 |
| 其它崩溃 | rc≠0 且没有 `metrics.json` | 不重试，记末 40 行，进下一档 |

```bash
bash /code/lightprism/scripts/openi_autotrain.sh                          # 默认 demo:30
bash /code/lightprism/scripts/openi_autotrain.sh --plan "demo:30" --plan "300m:20"
```

- 每档最多 3 次尝试（`LP_MAX_TRIES`），整批可给软预算 `LP_TOTAL_MIN`（分钟，到点掐掉当前尝试）；
- 重试前把上一次产物挪进 `attempt_<档>_<次>/`，**只挪本次跑批之后生成的文件**，不会动 `lightprism_out` 里的历史产物；
- 全部结束后**只回传一次**，并在 `output_path` 落一张 `AUTOTRAIN_SUMMARY.md`：每档每次的症状、处置、rc；
- 汇总表只回答「跑没跑完」，判据仍以 `metrics.json` 的 `verdict/evidence_level` 为准。

## 6. 产物与回传

训练结束（正常或超时）后：

```
output_path/
├── config.json            # 超参、split 诊断、数据统计
├── metrics.json           # 四条判据 + verdict / gate_blockers
├── report.md              # 报告全文
├── train_log.jsonl        # 逐步 loss / lr / 吞吐
├── generated_samples.jsonl
├── checkpoints/           # best 权重（本仓不存优化器状态，不支持断点续训）
└── job_<时间戳>.log       # 本次完整 stdout（脚本额外塞进来的，平台日志会按行截断）
```

脚本在 `train_openi.py` 的 `--c2net-upload` 之外还会自己 `cp` 一份日志进 `output_path`；
上传动作由 `train_openi.py` 结束时调 `upload_output()` 完成，失败只告警不改变 rc。

**回传文件在平台上只保留 30 天**，要长期留存的下载到本地，或转存成数据集/模型版本。

## 7. 与 SCNet 路径的差异

| | OpenI 训练任务（`openi_job.sh`） | SCNet（`scnet_run.sh`） |
|---|---|---|
| 训练入口 | `train_openi.py`（单文件，数据内嵌） | `lightprism.demo.train_demo`（`src` 包） |
| 作业提交 | 网页表单填启动命令 | 客户端脚本作业填 json 字段 |
| 时长约束 | 不限（积分耗尽为止） | `wallTime` 到点被杀 |
| 产物落地 | `c2net.output_path` → `upload_output()` | 存储目录，`pack` 打 tar.gz |
| 设备判定 | 脚本内 `--device/--amp` + 脚本侧 CUDA 预检 | 统一 `lightprism.device`，含 DCU/HIP |
| 多卡 | 不支持（只吃第一张卡） | 同样不支持真数据并行 |

## 8. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| 启动即 `[中止] CUDA 不可用` | 镜像 torch 是 `+cpu` 版，或资源规格选到 NPU/GCU/CPU 集群 | 换带 cuda 的 torch 镜像；资源规格选「云脑一 GPU」；只验流程才用 `LP_ALLOW_CPU=1` |
| `unrecognized arguments: --xxx` | 用了平台超参面板，参数被追加到命令行 | 清空超参面板，改用 `LP_*` 环境变量 |
| `找不到 /code/xxx/train_openi.py` | 仓库目录名不是 `lightprism`，或平台挂载路径不同 | 用 `LP_ROOT=/code/<实际目录>` 显式指定；`doctor` 会打印解析出的根目录 |
| `c2net 不可用` 告警 | 镜像未装或未授权 | `pip install -U c2net`；仍失败则产物落本地 `lightprism_out/`，任务结束即丢，需改用调试任务下载 |
| `CUDA out of memory` | batch × seq 太大 | `LP_BATCH=8 LP_SEQ=512`，或 `LP_PRESET=300m`（已默认降配），或换 32G 卡 |
| 日志里 `train_log.jsonl` 有、`metrics.json` 没有 | 中途被杀（预算/积分） | 看 `job_*.log` 末 40 行；本仓无可续训，重跑从头开始 |
| 任务一直排队 | 算力积分不足或资源组无空闲 | 平台「算力资源与积分」页确认余量；本账号存储已用 86%（107 GB 中剩 14.7 GB），必要时先清数据集 |

## 9. 已验证与未验证（诚实边界）

**在本机验证过的**（2026-12-09，Git Bash，非 GPU 环境）：

- `bash -n scripts/openi_job.sh` 通过；
- `doctor` 在缺 torch 的环境下按设计退出 rc=2，并打印换镜像/换集群/换 torch 三条指引；
- `selfcheck` 走通 `train_openi.py --self-check`，输出 `== self-check PASS ==`，rc=0；
- `run` 在无 GPU 时被 `require_cuda` 拦下，rc=2，不静默回落 CPU；
- `openi_autotrain.sh` 用桩脚本模拟 OOM：验证 16 → 8 → 4 三档降级、rc=0、
  汇总表三行、失败产物进 `attempt_1_*/`、既有历史产物不被挪动。

**没有在这里验证的**（需要真卡，属平台上第一次跑才知道）：

- c2net 在训练任务里的实际 `code_path`/`output_path` 形状（按官方文档写，未在容器内实测）；
- V100 16G 上 demo 档的墙钟（`train_openi.py` 头注释给的是「几分钟」，未计时）；
- `upload_output()` 在产物较大（含 checkpoint）时的耗时与截断行为；
- 自愈的 `nan` / `stall` / `budget` 三条分支：只用桩脚本验过 OOM 那条，其余等真实故障出现才算数。

## 10. 凭据与首跑参数（T-0736 定档）

**token 放哪**：仓库根 `.env` 的 `openi_token`（40 字符）。该文件已在 `.gitignore` 第 27 行忽略、
且从未被 `git ls-files` 跟踪，推四远端不会带出去。脚本/CLI 取用方式：

```bash
TOKEN=$(grep -E '^\s*openi_token\s*=' .env | cut -d= -f2- | tr -d ' \r')
curl -H "Authorization: token $TOKEN" https://openi.pcl.ac.cn/api/v1/user
```

**首跑定档**：`1 × V100 32G` + `LP_PRESET=demo`（即默认值，命令行不用写全集）。
理由：demo 是 3.4M 参数、`max_seq=1024`，16G 都够，选 32G 是为了给 300m 留同一张卡的口径对照，
且 32G 单卡单价仍低于 A100。300m 档等 demo 首跑拿到 `metrics.json` 与墙钟数据后再上。

**为什么没有「一条命令提交」**：OpenI 的任务类 REST 接口实测全 404
（`/api/v1/cloudbrain/tasks`、`/repos/{o}/{r}/cloudbrain/{tasks,jobs,task}`、`/api/v1/tasks`、
`/api/v1/cloudbrain/tasks/list`，带 token 同样 404），官方文档只公开 token 与上传下载。
所以**建任务只能走网页**；能自动化的只有「容器内自愈」（§5）与「产物回读」（§6）。
若后续要把提交也自动化，唯一可靠路径是浏览器自动化 + 一次人工登录换持久会话。

**能力边界照旧**：demo 是 3.4M 参数、508 个文件、3.1 MB 语料，会严重过拟合；
四条判据的结论口径见 `docs/探针实验设计.md` 与 `reports/探针实验_*.md`，
不要把「管线跑通」读成「模型会用」。
