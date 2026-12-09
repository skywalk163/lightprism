#!/usr/bin/env bash
# =============================================================================
# LightPrism · 调试任务（JupyterLab 终端 / notebook）里手动跑训练
#
# 为什么单独有这一个：
#   openi_job.sh 是「训练任务」入口（无终端、c2net 回传产物）；
#   调试任务里没有 c2net 回传，只有 4 小时墙钟，人要盯着看结果 —— 逻辑不一样。
#
# 一行用法（在 JupyterLab 终端里，仓库根目录）：
#   bash scripts/nb_train.sh              # 体检 + 自检 + demo 训练（默认预算 45 分钟）
#   bash scripts/nb_train.sh doctor       # 只看环境，不训练
#   bash scripts/nb_train.sh selfcheck    # 只跑纯标准库自检（秒级）
#   bash scripts/nb_train.sh run          # 跳过体检直接训练
#
# 可调（环境变量）：
#   LP_ROOT        仓库根（默认自动找 /code/lightprism、/code/<repo>、脚本上一级、$PWD）
#   LP_PRESET      demo|300m（默认 demo）
#   LP_BUDGET_MIN  墙钟预算，分钟（默认 45；调试任务上限 4h，别压太满）
#   LP_EPOCHS / LP_BATCH / LP_SEQ / LP_LR / LP_AMP(auto|fp16|bf16|off) / LP_EXTRA
#   LP_OUT         产物目录（默认 $ROOT/lightprism_out）
#   LP_ALLOW_CPU=1 显式允许无卡跑（只验流程，数字不能当结论）
#
# 行为：DCU(HIP) 和 CUDA 都认；OOM 自动降档重试（16→8→4，第二档顺带 seq 减半）；
#       每档日志独立落盘；结束打印一段可直接粘回给我的「摘要」。
# =============================================================================

set -uo pipefail

MODE="${1:-all}"
PRESET="${LP_PRESET:-demo}"
BUDGET_MIN="${LP_BUDGET_MIN:-45}"
AMP="${LP_AMP:-auto}"
OUT_DIR="${LP_OUT:-}"
STAMP="$(date +%Y%m%d_%H%M%S)"

say() { echo "[nb] $*"; }
die() { echo "[nb][中止] $*" >&2; exit 2; }

# ---------------------------------------------------------------- 找仓库根
find_root() {
    if [ -n "${LP_ROOT:-}" ]; then echo "$LP_ROOT"; return; fi
    local c
    for c in /code/lightprism /code/"$(basename "$PWD")" "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" "$PWD"; do
        [ -f "$c/train_openi.py" ] && { echo "$c"; return; }
    done
    echo ""
}

ROOT="$(find_root)"
[ -n "$ROOT" ] || die "找不到 train_openi.py；用 LP_ROOT=/code/xxx 指定仓库根（cd /code 后 ls 看一眼实际目录名）"
cd "$ROOT" || die "进不去 $ROOT"
OUT_DIR="${OUT_DIR:-$ROOT/lightprism_out}"
mkdir -p "$OUT_DIR"
LOG_DIR="$OUT_DIR/nb_logs_$STAMP"
mkdir -p "$LOG_DIR"

PY=""
for c in python3 python; do
    command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys" >/dev/null 2>&1 && { PY="$c"; break; }
done
[ -n "$PY" ] || die "镜像里找不到可用的 python3"

# ---------------------------------------------------------------- doctor
doctor() {
    say "仓库根  : $ROOT"
    say "产物目录: $OUT_DIR"
    say "python  : $($PY -V 2>&1)  ($(command -v "$PY"))"
    say "磁盘    : $(df -h "$OUT_DIR" 2>/dev/null | tail -1 | awk '{print $4" 可用 / "$2}')"
    say "CPU/内存: $(nproc 2>/dev/null) 核 / $(free -g 2>/dev/null | awk '/Mem:/{print $2" GB"}')"
    "$PY" - <<'PYEOF'
import os, shutil, subprocess, sys
try:
    import torch
except Exception as exc:
    print("[nb][中止] 镜像里没有 torch: %r —— 换带 torch 的镜像" % (exc,))
    sys.exit(2)
hip = getattr(torch.version, "hip", None)
cuda = getattr(torch.version, "cuda", None)
print("torch   : %s  (cuda=%s hip=%s)" % (torch.__version__, cuda, hip))
avail = torch.cuda.is_available()
print("设备可用: %s  device_count=%s" % (avail, torch.cuda.device_count() if hasattr(torch.cuda, "device_count") else "?"))
if avail:
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print("  [%d] %s  %.1f GB  cc=%s" % (i, p.name, p.total_memory / 1024**3, getattr(p, "major", "?")))
        try:
            x = torch.randn(64, 64).cuda(); y = (x @ x).sum().item()
            print("  算力自检: matmul ok (%.3f)" % y)
        except Exception as exc:
            print("  算力自检: 失败 %r" % (exc,))
for tool in ("dcu-smi", "rocm-smi", "nvidia-smi"):
    if shutil.which(tool):
        print("有 %s" % tool)
        try:
            print(subprocess.run([tool], capture_output=True, text=True, timeout=15).stdout[:800])
        except Exception as exc:
            print("  %s 调用失败 %r" % (tool, exc))
sys.exit(0 if avail else 1)
PYEOF
    local rc=$?
    if [ $rc -ne 0 ] && [ "${LP_ALLOW_CPU:-0}" != "1" ]; then
        die "看不到加速卡。DCU 上常见两种原因：镜像自带 torch 不是 dcu 版；或卡没挂到容器。用 LP_ALLOW_CPU=1 只能验流程。"
    fi
    say "结论：环境可用"
}

# ---------------------------------------------------------------- 自检
selfcheck() {
    say "跑 train_openi.py --self-check（纯标准库，秒级）"
    "$PY" train_openi.py --self-check 2>&1 | tail -20
    local rc=${PIPESTATUS[0]}
    [ $rc -eq 0 ] && say "自检通过" || die "自检没过（rc=$rc），先别训练"
}

# ---------------------------------------------------------------- 训练一档
one_shot() {  # $1=batch $2=seq $3=tag
    local batch="$1" seq="$2" tag="$3" log="$LOG_DIR/${tag}.log"
    local args=(train_openi.py --preset "$PRESET" --batch-size "$batch" --seq-len "$seq")
    [ "$AMP" != "auto" ] && args+=(--amp "$AMP")
    [ -n "${LP_EPOCHS:-}" ] && args+=(--epochs "$LP_EPOCHS")
    [ -n "${LP_LR:-}" ] && args+=(--lr "$LP_LR")
    [ -n "${LP_EXTRA:-}" ] && args+=($LP_EXTRA)   # 故意不加引号：允许写多个参数
    say "第 $tag 档：batch=$batch seq=$seq amp=$AMP 日志=$log"
    say "直接命令：$PY ${args[*]}"
    if [ "$BUDGET_MIN" -gt 0 ]; then
        timeout "${BUDGET_MIN}m" "$PY" "${args[@]}" 2>&1 | tee "$log"
        echo "${PIPESTATUS[0]}" > "$LOG_DIR/${tag}.rc"
    else
        "$PY" "${args[@]}" 2>&1 | tee "$log"
        echo "${PIPESTATUS[0]}" > "$LOG_DIR/${tag}.rc"
    fi
}

# ---------------------------------------------------------------- 带降档的训练
train_with_fallback() {
    local rcs=() tag rc
    for spec in "16:1024:1" "8:512:2" "4:512:3"; do
        IFS=: read -r b s tag <<< "$spec"
        one_shot "$b" "$s" "$tag"
        rc="$(cat "$LOG_DIR/${tag}.rc" 2>/dev/null || echo 9)"
        rcs+=("$tag:batch=$b:seq=$s:rc=$rc")
        if [ "$rc" = "0" ]; then
            RESULT=ok; LAST_TAG="$tag"; break
        fi
        if grep -qiE "out of memory|OutOfMemory" "$LOG_DIR/${tag}.log" 2>/dev/null; then
            say "第 $tag 档 OOM，降档重试"
            RESULT=oom; LAST_TAG="$tag"; continue
        fi
        if grep -qiE "loss=nan|loss=inf" "$LOG_DIR/${tag}.log" 2>/dev/null && [ "$AMP" != "off" ]; then
            say "第 $tag 档出现 NaN，下一轮强制 amp=off"
            AMP="off"; RESULT=nan; LAST_TAG="$tag"; continue
        fi
        say "第 $tag 档失败且不是 OOM/NaN（rc=$rc），不再盲目降档，看日志末 30 行："
        tail -30 "$LOG_DIR/${tag}.log" 2>/dev/null
        RESULT=other; LAST_TAG="$tag"; break
    done
    printf '%s\n' "${rcs[@]}" > "$LOG_DIR/ladder.txt"
}

# ---------------------------------------------------------------- 摘要
summary() {
    local mf="$OUT_DIR/metrics.json"
    echo
    echo "==================== 粘回给豆包的摘要 ===================="
    echo "mode=$MODE preset=$PRESET amp=$AMP result=${RESULT:-?} last=$LAST_TAG budget=${BUDGET_MIN}m"
    echo "root=$ROOT"
    grep -E "^\[model\]|^\[data\]|^\[train\]|epoch|step|loss" "$LOG_DIR/$LAST_TAG.log" 2>/dev/null | tail -12
    if [ -f "$mf" ]; then
        echo "--- metrics.json ---"
        head -c 1200 "$mf"; echo
    else
        echo "没有 metrics.json（训练没跑到收尾）"
    fi
    echo "--- 日志目录 ---"; ls -1 "$LOG_DIR"
    echo "打包含产物：tar czf /tmp/lp_$STAMP.tar.gz -C $OUT_DIR . && ls -lh /tmp/lp_$STAMP.tar.gz"
    echo "（JupyterLab 左侧文件树里右键该文件即可下载）"
    echo "========================================================="
}

# ---------------------------------------------------------------- 主流程
case "$MODE" in
    doctor)    doctor ;;
    selfcheck) selfcheck ;;
    run)       RESULT=""; LAST_TAG=""; train_with_fallback; summary ;;
    all)       doctor && selfcheck && { RESULT=""; LAST_TAG=""; train_with_fallback; summary; } ;;
    *)         die "未知模式 $MODE（doctor|selfcheck|run|all）" ;;
esac
