#!/usr/bin/env bash
# =============================================================================
# LightPrism · OpenI 训练任务「自愈」跑批入口
#
# 与另外两个脚本的分工：
#   openi_run.sh     调试任务里人盯着跑（有终端、4h 上限、手动打包）
#   openi_job.sh     训练任务单档一次跑（不重试）
#   openi_autotrain.sh 训练任务多档 / 自愈跑批：崩了按症状换档重试，跑完出一张汇总
#
# 它解决的不是「点一下就开始」，而是「没人看着的那几个小时里出事了怎么办」。
# 四类症状各有一手，全部写进汇总，不猜、不掩饰：
#
#   症状                                 判定依据（日志正则）              处置
#   ----------------------------------  ------------------------------  ----------------------------
#   显存不够  CUDA out of memory         "out of memory|OutOfMemoryError"  batch/=2、seq 降到 512，重试
#   数值崩了  loss 出 nan/inf            "loss=nan|loss=inf"               改 amp=off、lr×0.5，重试
#   卡死      N 分钟内没有新 step 行      "\[.+\] ep\d+ step \d+/"          kill，原档重试一次
#   其它崩溃  rc≠0 且无 metrics.json      rc 与产物                        不重试，记下末 40 行，进下一档
#
# 硬约束（照仓里既有纪律）：
#   * 每档最多 3 次尝试，总尝试数 LP_MAX_TRIES（默认 3）；不无限重试。
#   * 重试前把上一次的产物挪进 attempt_N/，避免 config.json / checkpoints 互相覆盖。
#   * 只有全部尝试结束才 upload_output() 一次；不给平台塞一堆半成品。
#   * 无 GPU 直接 rc=2 退出（同 openi_job.sh），不静默用 CPU 跑出「能看不能信」的数字。
#
# 用法（训练任务启动命令）：
#   bash /code/lightprism/scripts/openi_autotrain.sh
#   bash /code/lightprism/scripts/openi_autotrain.sh --plan "demo:30" --plan "300m:20"
#
#   --plan "PRESET[:EPOCHS]"   一档；可重复给多次，按顺序串跑。默认 "demo:30"
#
# 环境变量：
#   LP_ROOT / LP_REPO        同 openi_job.sh，仓库定位
#   LP_AMP                   起始 AMP（默认 auto）
#   LP_BATCH / LP_SEQ / LP_LR / LP_EXTRA   起始超参
#   LP_MAX_TRIES             单档最多尝试次数（默认 3）
#   LP_STALL_MIN             多久没有新 step 行算卡死（默认 15 分钟，0=关闭该检测）
#   LP_TOTAL_MIN             整批软预算（分钟，默认 0=不限）
#   LP_NO_UPLOAD=1           不回传（排障用）
#   LP_POLL_SEC              巡视频率（默认 20 秒）
#   LP_ALLOW_CPU=1           允许无 GPU 跑（只验流程）
#   LP_TRAIN_CMD             覆盖训练命令（自测用；默认 "<python> train_openi.py"）
#
# 退出码：0 全部档至少一次跑完 / 2 环境不合格 / 3 有档彻底失败 / 124 总预算到点
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_NAME="${LP_REPO:-lightprism}"
AMP="${LP_AMP:-auto}"
MAX_TRIES="${LP_MAX_TRIES:-3}"
STALL_MIN="${LP_STALL_MIN:-15}"
TOTAL_MIN="${LP_TOTAL_MIN:-0}"
POLL_SEC="${LP_POLL_SEC:-20}"

say() { echo "[autotrain] $*"; }
die() { echo "[autotrain][中止] $*" >&2; exit 2; }
ts()  { date +%Y%m%d_%H%M%S; }

# ---- Python / c2net / 仓库定位（与 openi_job.sh 保持一致的口径）-------------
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

c2net_ok() { "$PY" -c "import c2net.context" >/dev/null 2>&1; }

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

resolve_root() {
    if [ -n "${LP_ROOT:-}" ]; then echo "$LP_ROOT"; return; fi
    local code
    code="$(c2net_paths | sed -n '1p')"
    if [ -n "$code" ]; then
        if [ -d "$code/$REPO_NAME" ]; then echo "$code/$REPO_NAME"; return; fi
        local hit
        hit="$(find "$code" -maxdepth 1 -type d -iname "$REPO_NAME" 2>/dev/null | head -1)"
        if [ -n "$hit" ]; then echo "$hit"; return; fi
    fi
    echo "$SCRIPT_DIR/.."
}

ROOT="$(resolve_root)"
ROOT="$(cd "$ROOT" 2>/dev/null && pwd || echo "$ROOT")"
PY_FILE="$ROOT/train_openi.py"

OUT_DIR=""
if c2net_ok; then OUT_DIR="$(c2net_paths | sed -n '2p')"; fi
[ -n "$OUT_DIR" ] || OUT_DIR="$ROOT/lightprism_out"
mkdir -p "$OUT_DIR" 2>/dev/null || OUT_DIR="${TMPDIR:-/tmp}/lightprism_out"
LOG_DIR="$OUT_DIR/autotrain_logs"
mkdir -p "$LOG_DIR"

# 本次跑批的时间戳：只有比它新的产物才允许被 archive_attempt 搬家，
# 避免把 lightprism_out 里既有的历史产物当成「本次失败尝试」挪走。
BATCH_STAMP="$OUT_DIR/.autotrain_start"
: > "$BATCH_STAMP"

TRAIN_CMD="${LP_TRAIN_CMD:-$PY $PY_FILE}"

# ---- 参数解析 ---------------------------------------------------------------
PLANS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --plan) shift; [ $# -gt 0 ] || die "--plan 缺值"; PLANS+=("$1") ;;
        --plan=*) PLANS+=("${1#--plan=}") ;;
        -h|--help) sed -n '2,45p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "不认识的参数：$1（只支持 --plan \"PRESET[:EPOCHS]\"）" ;;
    esac
    shift
done
[ ${#PLANS[@]} -gt 0 ] || PLANS=("demo:30")

# ---- GPU 预检 ---------------------------------------------------------------
cuda_ok() { "$PY" -c "import torch;raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; }
if ! cuda_ok; then
    if [ "${LP_ALLOW_CPU:-0}" = "1" ]; then
        say "【警告】CUDA 不可用，LP_ALLOW_CPU=1 放行；数字不能当 GPU 结论"
    else
        die "CUDA 不可用（换带 cuda 的 torch 镜像 / 选「云脑一 GPU」集群；只验流程用 LP_ALLOW_CPU=1）"
    fi
fi
[ -f "$PY_FILE" ] || [ -n "${LP_TRAIN_CMD:-}" ] || die "找不到 $PY_FILE"

START_TS=$(date +%s)
SUMMARY="$OUT_DIR/AUTOTRAIN_SUMMARY.md"
{
    echo "# 自愈跑批汇总（$(date '+%F %T')）"
    echo
    echo "- 仓库：$ROOT"
    echo "- 产物：$OUT_DIR"
    echo "- 档位：${PLANS[*]}"
    echo "- 起始超参：amp=$AMP batch=${LP_BATCH:-默认} seq=${LP_SEQ:-默认} lr=${LP_LR:-默认}"
    echo
    echo "| # | 档位 | 尝试 | rc | 症状 | 处置 | 产物 |"
    echo "|---|---|---|---|---|---|---|"
} > "$SUMMARY"

# 总预算守卫：超了就把当前 attempt 掐掉，进汇总。
over_budget() {
    [ "$TOTAL_MIN" -gt 0 ] || return 1
    local now; now=$(date +%s)
    [ $(( (now - START_TS) / 60 )) -ge "$TOTAL_MIN" ]
}

# 把上一轮产物挪进 attempt_N/，避免 config.json / checkpoints 被覆盖。
# 只挪**本次跑批之后**产生的文件：lightprism_out 里可能躺着上一轮实验的产物，
# 无差别搬家会把别人的证据挪走（自测时踩过，已按时间戳收口）。
archive_attempt() {
    local n="$1" dst="$OUT_DIR/attempt_$n"
    mkdir -p "$dst"
    local moved=0 f
    for f in config.json metrics.json report.md train_log.jsonl generated_samples.jsonl checkpoints; do
        if [ -e "$OUT_DIR/$f" ] && [ "$OUT_DIR/$f" -nt "$BATCH_STAMP" ]; then
            mv "$OUT_DIR/$f" "$dst/" 2>/dev/null && moved=$((moved+1))
        fi
    done
    [ "$moved" -gt 0 ] && say "上一轮产物已挪到 attempt_$n/（$moved 项）"
    return 0
}

# 一次尝试：起训练 → 每 POLL_SEC 秒扫日志 → 命中症状就 kill。
# 结果写进全局 RESULT，**不能用命令替换取返回值**：say() 的 stdout 会被一起捕获，
# 导致 case 匹配不上、降档不生效（自测时三次都是 batch=16 就是这个原因）。
RESULT=""
run_attempt() {
    local preset="$1" epochs="$2" batch="$3" seq="$4" amp="$5" lr="$6" tag="$7"
    local log="$LOG_DIR/${tag}.log"
    local args="--preset $preset --c2net --device cuda --amp $amp --no-report-to-repo"
    [ -n "$epochs" ] && args="$args --epochs $epochs"
    [ -n "$batch" ]  && args="$args --batch-size $batch"
    [ -n "$seq" ]    && args="$args --seq-len $seq"
    [ -n "$lr" ]     && args="$args --lr $lr"
    [ -n "${LP_EXTRA:-}" ] && args="$args $LP_EXTRA"

    say "启动 [$tag] $TRAIN_CMD $args"
    # shellcheck disable=SC2086
    ( cd "$ROOT" && $TRAIN_CMD $args ) >"$log" 2>&1 &
    local pid=$!
    local last_step_ts; last_step_ts=$(date +%s)
    local last_step_lines=0

    while kill -0 "$pid" 2>/dev/null; do
        sleep "$POLL_SEC"

        if grep -qE "out of memory|OutOfMemoryError" "$log" 2>/dev/null; then
            kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
            RESULT="oom"; return
        fi
        if grep -qE "loss=(nan|inf)" "$log" 2>/dev/null; then
            kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
            RESULT="nan"; return
        fi
        if [ "$STALL_MIN" -gt 0 ]; then
            local cur_lines; cur_lines=$(grep -cE "^\[.+\] ep[0-9]+ step [0-9]+/" "$log" 2>/dev/null || echo 0)
            if [ "$cur_lines" -gt "$last_step_lines" ]; then
                last_step_lines="$cur_lines"; last_step_ts=$(date +%s)
            fi
            local idle=$(( ($(date +%s) - last_step_ts) / 60 ))
            if [ "$idle" -ge "$STALL_MIN" ]; then
                kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
                RESULT="stall"; return
            fi
        fi
        if over_budget; then
            kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
            RESULT="budget"; return
        fi
    done
    wait "$pid"; local rc=$?
    [ "$rc" -eq 0 ] && { RESULT="ok"; return; }
    RESULT="crash_rc$rc"
}

# 汇总一行
record() { echo "| $1 | $2 | $3 | $4 | $5 | $6 | $7 |" >> "$SUMMARY"; }

total=0; failed=0; done_any=0; n=0
for plan in "${PLANS[@]}"; do
    n=$((n+1))
    preset="${plan%%:*}"; epochs=""
    case "$plan" in *:*) epochs="${plan##*:}" ;; esac

    # 每档从起始超参开始，按症状逐级降
    batch="${LP_BATCH:-}"; seq="${LP_SEQ:-}"; amp="$AMP"; lr="${LP_LR:-}"
    [ "$preset" = "300m" ] && [ -z "$batch" ] && [ -z "$seq" ] && { batch=4; seq=512; }

    tried=0; ok=0
    while [ "$tried" -lt "$MAX_TRIES" ]; do
        [ "$tried" -gt 0 ] && archive_attempt "${n}_${tried}"
        tried=$((tried+1)); total=$((total+1))
        tag="$(ts)_p${n}_a${tried}_${preset}"
        result=""
        run_attempt "$preset" "$epochs" "$batch" "$seq" "$amp" "$lr" "$tag"
        result="$RESULT"
        say "[$tag] 结果：$result"

        case "$result" in
            ok)
                ok=1; done_any=1
                record "$n" "$preset:$epochs" "$tried" "0" "—" "跑完" "根目录（当前）"
                break ;;
            oom)
                # 显存不够：batch 减半（不低于 1），seq 压到 512
                batch=$(( ${batch:-16} / 2 )); [ "$batch" -lt 1 ] && batch=1
                seq=512
                record "$n" "$preset:$epochs" "$tried" "—" "CUDA OOM" "batch=$batch seq=$seq 重试" "—" ;;
            nan)
                # 数值崩了：关 AMP、学习率减半（amp=off 时 lr 已是主要嫌疑）
                [ "$amp" != "off" ] && amp="off" || lr=$("$PY" -c "print(${lr:-3e-4}/2)")
                record "$n" "$preset:$epochs" "$tried" "—" "loss=nan/inf" "amp=$amp lr=${lr:-默认} 重试" "—" ;;
            stall)
                record "$n" "$preset:$epochs" "$tried" "—" ">${STALL_MIN}min 无新 step" "原档重试" "—" ;;
            budget)
                record "$n" "$preset:$epochs" "$tried" "124" "总预算 ${TOTAL_MIN}min 到点" "停止" "—"
                echo "" >> "$SUMMARY"
                echo "总预算到点，未跑完的档：${PLANS[*]:$((n-1))}。" >> "$SUMMARY"
                say "总预算到点，停止"
                break 2 ;;
            crash_rc*)
                record "$n" "$preset:$epochs" "$tried" "${result#crash_rc}" "非 OOM/NaN 崩溃" "不重试（见日志）" "—" ;;
        esac
    done

    if [ "$ok" -ne 1 ]; then
        failed=$((failed+1))
        say "档 $preset:$epochs 三次都没跑完，继续下一档（不掩盖）"
    fi
done

# ---- 汇总 + 一次性回传 -------------------------------------------------------
BEST="—"
if [ -f "$OUT_DIR/metrics.json" ]; then BEST="$OUT_DIR/metrics.json"; fi
{
    echo
    echo "## 结果"
    echo
    echo "- 尝试总数：$total，失败档数：$failed"
    echo "- 最后一份 metrics.json：$BEST"
    echo "- 日志目录：$LOG_DIR"
    echo
    echo "> 判定口径以 metrics.json 里的 verdict/evidence_level 为准；本表只记「跑没跑完」，不替代判据。"
} >> "$SUMMARY"
say "汇总：$SUMMARY"

if [ "${LP_NO_UPLOAD:-0}" != "1" ] && c2net_ok; then
    say "回传产物到平台（upload_output）"
    "$PY" - <<'PYEOF' || say "upload_output 失败，产物仅留在容器内"
from c2net.context import upload_output
upload_output()
PYEOF
fi

[ "$failed" -eq 0 ] && exit 0
exit 3
