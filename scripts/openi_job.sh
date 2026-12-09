#!/usr/bin/env bash
# =============================================================================
# LightPrism · OpenI 云脑「训练任务」入口（非交互）
#
# 与 scripts/openi_run.sh 的分工（别混用）：
#   openi_run.sh  = 调试任务（JupyterLab 终端里人盯着跑，4h 上限，pack 完手动下载）
#   openi_job.sh  = 训练任务（提交命令即走，没有终端，产物靠 c2net 回传）
#
# 训练任务的三条平台事实（决定了本脚本为什么这么写）：
#   1. 没有交互式容器，只有「启动命令 + 日志」；脚本必须自己结束，不能等 stdin。
#   2. 不限运行时长，脚本结束或积分耗尽才停；没有 4h 收尸的必要时序。
#   3. 产物不落在工作目录就算了——必须写到 c2net 的 output_path 再 upload_output()，
#      回传文件在平台上只保留 30 天。
#
# 用法（在训练任务的「启动命令」里填，仓库根目录执行）：
#   bash /code/lightprism/scripts/openi_job.sh            # = all
#   bash /code/lightprism/scripts/openi_job.sh doctor     # 只体检，不训练
#   bash /code/lightprism/scripts/openi_job.sh selfcheck  # 纯标准库自检（秒级）
#   bash /code/lightprism/scripts/openi_job.sh run        # 只训练
#   bash /code/lightprism/scripts/openi_job.sh all        # doctor + selfcheck + run
#
# 可调环境变量（在启动命令前面写 VAR=值，或写进任务的启动命令）：
#   LP_REPO       代码仓目录名（默认 lightprism；平台按仓库名小写挂到 code_path 下）
#   LP_ROOT       直接指定仓库根，跳过 c2net 解析
#   LP_PRESET     demo|300m（默认 demo）
#   LP_EPOCHS / LP_BATCH / LP_SEQ / LP_LR   覆盖训练超参（不填走 train_openi.py 默认）
#   LP_AMP        auto|fp16|bf16|off（默认 auto；V100 上 auto 会落 fp16）
#   LP_EXTRA      追加给 train_openi.py 的其它参数（如 "--decision-policy rule"）
#   LP_BUDGET_MIN 软预算（分钟，默认 0=不限；>0 时用 timeout 收尸，rc=124）
#   LP_NO_UPLOAD=1  不回传产物（只排障用；正式跑别开）
#   LP_ALLOW_CPU=1  显式允许无 GPU 训练（结果只能验流程，不能当 V100 结论）
#
# 退出码：0 成功 / 2 环境不合格（缺 torch、无 GPU、仓找不到）/ 124 预算到点 / 其它=训练脚本 rc
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRESET="${LP_PRESET:-demo}"
AMP="${LP_AMP:-auto}"
BUDGET_MIN="${LP_BUDGET_MIN:-0}"
REPO_NAME="${LP_REPO:-lightprism}"

ts() { date +%Y%m%d_%H%M%S; }

say() { echo "[openi_job] $*"; }
die() { echo "[openi_job][中止] $*" >&2; exit 2; }

# ---------------------------------------------------------------------------
# Python 解释器：平台镜像里 python3 稳定存在；Windows 上 PATH 的 python3 常是
# Microsoft Store 占位 stub（rc=49），所以两个都试，能用才算。
# ---------------------------------------------------------------------------
resolve_py_interp() {
    if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return; fi
    local c
    for c in python3 python; do
        if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys" >/dev/null 2>&1; then
            echo "$c"; return
        fi
    done
    echo python3
}
PY="$(resolve_py_interp)"

# ---------------------------------------------------------------------------
# c2net：训练任务镜像里后台会自动装；缺失时补装一次（装不上不致命，
# 只是产物回传会退化成本地目录，脚本会明确告警）。
# ---------------------------------------------------------------------------
c2net_ok() { "$PY" -c "import c2net.context" >/dev/null 2>&1; }

ensure_c2net() {
    if c2net_ok; then return 0; fi
    say "c2net 不在环境里，尝试 pip install -U c2net（失败不影响训练，只影响回传）"
    "$PY" -m pip install -U c2net >/dev/null 2>&1 || say "c2net 安装失败，继续用本地输出目录"
    c2net_ok
}

# 用 c2net 解析 code_path / output_path；失败时输出空串。
c2net_paths() {
    "$PY" - <<'PYEOF' 2>/dev/null || true
try:
    from c2net.context import prepare
    ctx = prepare()
    print(getattr(ctx, "code_path", "") or "")
    print(getattr(ctx, "output_path", "") or "")
except Exception:
    print("")
    print("")
PYEOF
}

# ---------------------------------------------------------------------------
# 仓库根：LP_ROOT > c2net code_path/<repo> > 脚本上一级（本地跑/排障兜底）
# ---------------------------------------------------------------------------
resolve_root() {
    if [ -n "${LP_ROOT:-}" ]; then echo "$LP_ROOT"; return; fi
    local paths code
    paths="$(c2net_paths)"
    code="$(printf '%s\n' "$paths" | sed -n '1p')"
    if [ -n "$code" ]; then
        local cand="$code/$REPO_NAME"
        if [ -d "$cand" ]; then echo "$cand"; return; fi
        # 平台可能保留仓库名原始大小写，退一步按不区分大小写找一层
        local hit
        hit="$(find "$code" -maxdepth 1 -type d -iname "$REPO_NAME" 2>/dev/null | head -1)"
        if [ -n "$hit" ]; then echo "$hit"; return; fi
        say "code_path 下没找到 $REPO_NAME，退回脚本上一级（平台挂载可能与预期不同）" >&2
    fi
    echo "$SCRIPT_DIR/.."
}

ROOT="$(resolve_root)"
ROOT="$(cd "$ROOT" 2>/dev/null && pwd || echo "$ROOT")"
PY_FILE="$ROOT/train_openi.py"

# output_path 必须在主 shell 里再取一次：resolve_root 跑在命令替换的子 shell 里，
# 在那里赋值传不回来（踩过一次，产物清单因此永远走本地兜底分支）。
C2NET_OUT=""
if c2net_ok; then
    C2NET_OUT="$(c2net_paths | sed -n '2p')"
fi

# 日志目录：优先仓库内 logs/，不可写（/code 可能只读）就退到 /tmp。
pick_log_dir() {
    local d="$ROOT/logs"
    if mkdir -p "$d" 2>/dev/null && [ -w "$d" ]; then echo "$d"; return; fi
    echo "${TMPDIR:-/tmp}/lightprism_logs"
}
LOG_DIR="$(pick_log_dir)"
mkdir -p "$LOG_DIR"

# ---------------------------------------------------------------------------
# GPU 判定：只看 torch.cuda.is_available()，不拿 nvidia-smi 单独下结论
# （镜像有驱动但 torch 是 +cpu 版时，两者会打架，见 SCNet适配.md §6）。
# ---------------------------------------------------------------------------
cuda_ok() { "$PY" -c "import torch;raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; }

require_cuda() {
    if cuda_ok; then return 0; fi
    if [ "${LP_ALLOW_CPU:-0}" = "1" ]; then
        say "【警告】CUDA 不可用，但 LP_ALLOW_CPU=1 —— 显式允许 CPU 跑；数字不能当 GPU 结论"
        return 0
    fi
    {
        echo "[openi_job][中止] CUDA 不可用，训练任务拒绝启动（不静默回落 CPU）"
        echo "  排查 1 · torch 是不是 +cpu 版：$PY -c 'import torch;print(torch.__version__)'"
        echo "  排查 2 · 任务是否选到 GPU 集群：训练任务表单里资源规格选「云脑一 GPU」，"
        echo "           不要选 NPU/GCU 集群（本脚本只走 CUDA 路径）"
        echo "  排查 3 · 镜像是否带 CUDA 运行时：换带 cuda 的 torch 镜像重建任务，"
        echo "           不要在错误镜像里再 pip install 一个 torch 去「修」CUDA"
        echo "  只验流程不看数字：LP_ALLOW_CPU=1 bash $0 run"
    } >&2
    exit 2
}

# ---------------------------------------------------------------------------
# doctor —— 提交前先跑这条。任何一项红，先解决再提交训练任务。
# ---------------------------------------------------------------------------
cmd_doctor() {
    echo "================ LightPrism · OpenI 训练任务体检 ================"
    echo "仓库根     : $ROOT"
    echo "训练脚本   : $PY_FILE"
    echo "Python     : $PY -> $("$PY" -V 2>&1)"
    echo "日志目录   : $LOG_DIR"
    echo "c2net      : $(c2net_ok && echo 可用 || echo '不可用（产物只能落本地）')"
    [ -n "${C2NET_OUT:-}" ] && echo "output_path: $C2NET_OUT"
    echo
    if [ ! -f "$PY_FILE" ]; then
        die "找不到 $PY_FILE —— 确认启动命令里的仓库路径，或设 LP_ROOT"
    fi
    echo "---- torch / GPU ----"
    "$PY" - <<'PYEOF'
import sys
try:
    import torch
except Exception as exc:
    print(f"torch : 【缺失】{exc}")
    print("        -> 换带 torch 的镜像（如 ubuntu22.04-cuda11.8.0-py310-torch2.1.0）")
    raise SystemExit(2)
print(f"torch : {torch.__version__}")
print(f"cuda  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  gpu[{i}]: {p.name}  {p.total_memory/1024**3:.1f}GiB  cc={p.major}.{p.minor}")
    print(f"  bf16 : {torch.cuda.is_bf16_supported()}（V100 上即使 True 也不要用 bf16）")
else:
    print("  -> 无 GPU；正式训练会被 require_cuda 拦下")
PYEOF
    local rc=$?
    echo
    echo "---- 磁盘 ----"
    df -h "$ROOT" 2>/dev/null | tail -2
    echo
    if [ $rc -ne 0 ]; then
        echo "结论：环境不合格（rc=$rc）—— 先换镜像/换资源规格，再提交。"
        return 2
    fi
    if cuda_ok; then
        echo "结论：环境合格，可以 run。"
    else
        echo "结论：torch 在，但看不到 GPU —— run 会被拦住（除非 LP_ALLOW_CPU=1）。"
    fi
    echo "================================================================"
}

cmd_selfcheck() {
    say "self-check（纯标准库，不需要 GPU）"
    "$PY" "$PY_FILE" --self-check
}

# 训练参数：--out-dir 显式不传，交给 --c2net 的 output_path 决定；
# --no-report-to-repo 必带，/code 在训练任务里通常是只读挂载，写 reports/ 会抛 OSError。
train_args() {
    local a="--preset $PRESET --c2net --device cuda --amp $AMP --no-report-to-repo"
    [ "${LP_NO_UPLOAD:-0}" = "1" ] || a="$a --c2net-upload"
    [ -n "${LP_EPOCHS:-}" ] && a="$a --epochs $LP_EPOCHS"
    [ -n "${LP_BATCH:-}" ]  && a="$a --batch-size $LP_BATCH"
    [ -n "${LP_SEQ:-}" ]    && a="$a --seq-len $LP_SEQ"
    [ -n "${LP_LR:-}" ]     && a="$a --lr $LP_LR"
    # 300m 在 16G 卡上默认参数会 OOM，与 openi_run.sh 保持同一档降配
    if [ "$PRESET" = "300m" ] && [ -z "${LP_BATCH:-}" ] && [ -z "${LP_SEQ:-}" ]; then
        a="$a --batch-size 4 --seq-len 512"
    fi
    [ -n "${LP_EXTRA:-}" ] && a="$a $LP_EXTRA"
    echo "$a"
}

cmd_run() {
    [ -f "$PY_FILE" ] || die "找不到 $PY_FILE"
    require_cuda || exit $?
    ensure_c2net >/dev/null 2>&1 || true

    local args log rc runner=""
    args="$(train_args)"
    log="$LOG_DIR/job_$(ts).log"

    say "参数   : $args"
    say "日志   : $log"
    [ "$BUDGET_MIN" -gt 0 ] && say "预算   : ${BUDGET_MIN} 分钟（到时 timeout 收尸，产物已落盘的保留）"

    if [ "$BUDGET_MIN" -gt 0 ] && command -v timeout >/dev/null 2>&1; then
        runner="timeout --preserve-status -s INT ${BUDGET_MIN}m"
    fi

    cd "$ROOT" || die "进不去 $ROOT"
    # shellcheck disable=SC2086
    $runner "$PY" "$PY_FILE" $args 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}

    # 训练进程结束后把本次日志也塞进 output_path，随产物一起回传（平台日志按行截断，本地全量更有用）
    if [ -n "${C2NET_OUT:-}" ] && [ -d "$C2NET_OUT" ] && [ -f "$log" ]; then
        cp -f "$log" "$C2NET_OUT/" 2>/dev/null && say "日志已复制到 output_path"
    fi

    echo
    case "$rc" in
        0) say "训练完成 rc=0" ;;
        124|130) say "预算到点被停下（rc=$rc）；已完成产物保留，重跑会从头开始（本仓不支持断点续训）" ;;
        *) say "训练异常退出 rc=$rc；日志末 40 行：" ; tail -40 "$log" ;;
    esac

    # 产物清单：让人在网页「结果下载」里能对上号
    local out="${C2NET_OUT:-$ROOT/lightprism_out}"
    if [ -d "$out" ]; then
        say "产物目录: $out"
        ls -lh "$out" 2>/dev/null | sed -n '1,12p'
        say "平台回传文件保留 30 天，需要长期留存的请下载到本地或转存数据集/模型"
    else
        say "没有产物目录 ${out}（判断是否 c2net 不可用或训练早退）"
    fi
    return "$rc"
}

case "${1:-all}" in
    doctor)    cmd_doctor ;;
    selfcheck) cmd_selfcheck ;;
    run)       cmd_run ;;
    all)       cmd_doctor || exit $?; cmd_selfcheck || exit $?; cmd_run ;;
    *)         sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
