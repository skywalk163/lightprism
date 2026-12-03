#!/usr/bin/env bash
# T-0612 · Stage B 形态消融流水线（S0 / S1 / S2 同 base、同预算、同 seed）
#
# 口径（与 reports/真训第一轮_2026-12.md 一致）：
#   * configs/300m.json，seq 1024、batch 4/卡、grad-accum 4、4 卡 → 65,536 token/步
#   * base：Stage A 240M token（3663 步），三臂共用；A1 的 Stage A 权重已被 Stage B 覆盖，必须重出
#   * 每臂：20M token（306 步），从 base 续训
#   * 评测：220 题四级阶梯（带 --light-root，checker 必须是进程内参考解）
#
# 前提（不满足就直接退出，不猜路径）：
#   1. $BASE/a1data/stage_a/corpus.jsonl 存在（T-0579 的 v2 语料）
#   2. $BASE/a1data/stage_b/translation_tasks.jsonl 存在（T-0579 的 Stage B 样本）
#   3. S2 需要 $NEG（带 diagnostic_code 的真证据 FAIL 样本）；没有就只跑 ARMS="S0 S1"
#
# 用法（作业内）：
#   ARMS="S0 S1" bash lightprism_runs/stageb_ablation/run_ablation.sh /work1/share/ac7sc1ejvp/t0612
set -uo pipefail

# DCU 运行环境（缺这句 torchrun 会报 libgalaxyhip.so.5 缺失）
set +u
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH-}"
source /public/software/compiler/dtk-26.04/env.sh
set -u

BASE="${1:-/work1/share/ac7sc1ejvp/t0612}"
ROOT="${LP_ROOT:-$BASE/lightprism}"
DATA_SRC="${LP_DATA:-$BASE/a1data}"
STAGE_A_TOKENS="${STAGE_A_TOKENS:-240000000}"
ARM_TOKENS="${ARM_TOKENS:-20000000}"
EVAL_LIMIT_PER_LEVEL="${EVAL_LIMIT_PER_LEVEL:-0}"
OUT="$BASE/out"
LOGS="$OUT/logs"
NEG="${NEG:-}"
DECISIONS="${DECISIONS:-}"
ARMS="${ARMS:-S0 S1}"
mkdir -p "$OUT" "$LOGS"

export PYTHONPATH="$ROOT/src:$ROOT/lightprism_runs/stageb_ablation/tools"
PY=/public/home/skywalk/venv-lp/bin/python
TORCHRUN=/public/home/skywalk/venv-lp/bin/torchrun
NPROC="${NPROC:-4}"
SEQ=1024
BATCH=4
GRAD_ACCUM=4
PORT=29631

TPS=$((SEQ*BATCH*GRAD_ACCUM*NPROC))
STEPS_A=$(( (STAGE_A_TOKENS + TPS - 1) / TPS ))
STEPS_ARM=$(( (ARM_TOKENS + TPS - 1) / TPS ))
echo "== plan == NPROC=$NPROC tokens/step=$TPS stageA=$STEPS_A(${STAGE_A_TOKENS}tok) arm=$STEPS_ARM(${ARM_TOKENS}tok) arms=[$ARMS]"

for f in "$DATA_SRC/stage_a/corpus.jsonl" "$DATA_SRC/stage_b/translation_tasks.jsonl"; do
  [ -f "$f" ] || { echo "【中止】缺输入：$f"; exit 4; }
done
cd "$ROOT" || exit 4

echo "== 构建三臂数据（S2 缺负例时由构建器拒绝，不产出全 PASS 假数据）=="
BUILD_ARGS=(--source "$DATA_SRC/stage_b/translation_tasks.jsonl" --out "$OUT/ablation_data" --arms $ARMS)
[ -n "$NEG" ] && BUILD_ARGS+=(--negatives "$NEG")
[ -n "$DECISIONS" ] && BUILD_ARGS+=(--decisions "$DECISIONS")
"$PY" scripts/build_stageb_ablation.py "${BUILD_ARGS[@]}" 2>&1 | tee "$LOGS/build_data.log"
BUILD_RC=${PIPESTATUS[0]}
if [ "$BUILD_RC" -ne 0 ]; then
  echo "【中止】数据构建失败 rc=$BUILD_RC（S2 需要真实 FAIL 证据）"
  exit 5
fi

echo "== 自检：5 步（base 语料）=="
SKIP_SELFCHECK="${SKIP_SELFCHECK:-0}"
if [ "$SKIP_SELFCHECK" = "1" ]; then
  echo "== 自检跳过（SKIP_SELFCHECK=1；正式跑前已单独验证 mini 5 步 rc=0）=="
else
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=$PORT -m lightprism.demo.train_demo \
  --config configs/300m.json --steps 5 --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
  --data-dir "$DATA_SRC/stage_a" --out-dir "$OUT/_selfcheck" \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --seed 20261112 --log-every 1 --eval-every 0 --keep-best 0 --keep-last 0 2>&1 | tail -20
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "【中止】自检失败"; exit 9; fi
rm -rf "$OUT/_selfcheck"
fi

if [ ! -f "$OUT/base/model.pt" ]; then
  echo "== base: Stage A ${STEPS_A} 步（240M token，三臂共用）=="
  "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=$PORT -m lightprism.demo.train_demo \
    --config configs/300m.json --steps "$STEPS_A" --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
    --data-dir "$DATA_SRC/stage_a" --out-dir "$OUT/base" \
    --device cuda --amp auto --activation-checkpointing \
    --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 \
    --keep-best 0 --keep-last 1 2>&1 | tee "$LOGS/base.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "【中止】base 训练失败"; exit 6; }
else
  echo "== base 已存在，直接复用 =="
fi

for ARM in $ARMS; do
  STYLE=format
  case "$ARM" in S1|S2|S3) STYLE=task ;; esac
  echo "== $ARM: ${STEPS_ARM} 步（20M token，prompt_style=$STYLE）=="
  "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=$PORT -m lightprism.demo.train_demo \
    --config configs/300m.json --steps $((STEPS_A + STEPS_ARM)) \
    --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
    --data-dir "$OUT/ablation_data/$ARM/stage_b" --out-dir "$OUT/$ARM" \
    --resume "$OUT/base/model.pt" --prompt-style "$STYLE" \
    --device cuda --amp auto --activation-checkpointing \
    --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 \
    --keep-best 0 --keep-last 1 2>&1 | tee "$LOGS/$ARM.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "【中止】$ARM 训练失败"; exit 7; }

  echo "== $ARM: 评测 220 题（带 checker）=="
  "$PY" -m lightprism.demo.eval_ladder --tasks data/eval/ladder --matrix \
    --ckpt "$OUT/$ARM/model.pt" --out "$OUT/$ARM/ladder" --max-new-tokens 160 \
    --limit-per-level "$EVAL_LIMIT_PER_LEVEL" \
    --light-root "${LIGHT_ROOT:-$BASE/light}" --seeds "" --json "$OUT/$ARM/ladder_matrix.json" 2>&1 | tail -20
done

echo "PIPELINE_DONE"
ls -lh "$OUT"/*/model.pt "$OUT"/*/ladder_matrix.json 2>/dev/null