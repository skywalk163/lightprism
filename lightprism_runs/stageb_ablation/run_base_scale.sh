#!/usr/bin/env bash
# T-0620 B 向：底座容量对照（Stage A 3,663 步 → 8,000 步），其余口径与 T-0612 完全一致。
#
# 目的：同一份 Stage A 语料、同一 seed、同一臂数据，只把底座多训 4,337 步，
#       再跑同一个 S1（task 风格）臂 + 220 题评测，看 L0 结构率是否变化。
#
# 口径（与 reports/StageB_消融_2026-12.md 一致）：
#   * configs/300m.json，seq 1024、batch 4/卡、grad-accum 4、4 卡 → 65,536 token/步
#   * base：$OUT/base/model.pt（3,663 步，T-0612 产出），续训到 TARGET_STEPS
#   * 臂：20M token（306 步），从 base8k 续训，prompt_style=task
#   * 评测：220 题四级阶梯，--max-new-tokens 160（与 T-0612 同口径）
#
# 用法（作业内）：
#   bash lightprism_runs/stageb_ablation/run_base_scale.sh /work1/share/ac7sc1ejvp/t0612
set -uo pipefail

set +u
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH-}"
source /public/software/compiler/dtk-26.04/env.sh
set -u

BASE="${1:-/work1/share/ac7sc1ejvp/t0612}"
ROOT="${LP_ROOT:-/work1/share/ac7sc1ejvp/t0579/lightprism}"
DATA_SRC="${LP_DATA:-/work1/share/ac7sc1ejvp/t0579/a1data}"
OUT="$BASE/out"
LOGS="$OUT/logs"
TARGET_STEPS="${TARGET_STEPS:-8000}"
ARM="${ARM:-S1}"
ARM_STEPS="${ARM_STEPS:-306}"
EVAL_LIMIT_PER_LEVEL="${EVAL_LIMIT_PER_LEVEL:-0}"
NPROC="${NPROC:-4}"
SEQ=1024
BATCH=4
GRAD_ACCUM=4
PORT=29641
mkdir -p "$OUT" "$LOGS"

export PYTHONPATH="$ROOT/src"
PY=/public/home/skywalk/venv-lp/bin/python
TORCHRUN=/public/home/skywalk/venv-lp/bin/torchrun
TPS=$((SEQ*BATCH*GRAD_ACCUM*NPROC))
echo "== plan == NPROC=$NPROC tokens/step=$TPS target=$TARGET_STEPS arm=$ARM(+$ARM_STEPS)"

for f in "$OUT/base/model.pt" "$DATA_SRC/stage_a/corpus.jsonl" \
         "$OUT/ablation_data/$ARM/stage_b/translation_tasks.jsonl"; do
  [ -f "$f" ] || { echo "【中止】缺输入：$f"; exit 4; }
done
cd "$ROOT" || exit 4

if [ ! -f "$OUT/base8k/model.pt" ]; then
  echo "== base8k: 从 3,663 步续训到 $TARGET_STEPS 步（同语料 / 同 seed / 同 lr）=="
  "$TORCHRUN" --nproc_per_node="$NPROC" --master_port=$PORT -m lightprism.demo.train_demo \
    --config configs/300m.json --steps "$TARGET_STEPS" --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
    --data-dir "$DATA_SRC/stage_a" --out-dir "$OUT/base8k" --resume "$OUT/base/model.pt" \
    --device cuda --amp auto --activation-checkpointing \
    --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 \
    --keep-best 0 --keep-last 1 2>&1 | tee "$LOGS/base8k.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "【中止】base8k 训练失败"; exit 6; }
else
  echo "== base8k 已存在，直接复用 =="
fi

STYLE=task
echo "== $ARM-on-base8k: $ARM_STEPS 步（20M token，prompt_style=$STYLE）=="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=$PORT -m lightprism.demo.train_demo \
  --config configs/300m.json --steps $((TARGET_STEPS + ARM_STEPS)) \
  --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
  --data-dir "$OUT/ablation_data/$ARM/stage_b" --out-dir "$OUT/${ARM}_base8k" \
  --resume "$OUT/base8k/model.pt" --prompt-style "$STYLE" \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 \
  --keep-best 0 --keep-last 1 2>&1 | tee "$LOGS/${ARM}_base8k.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "【中止】${ARM}_base8k 训练失败"; exit 7; }

echo "== ${ARM}-on-base8k: 评测 220 题（带 checker，与 T-0612 同口径）=="
"$PY" -m lightprism.demo.eval_ladder --tasks data/eval/ladder --matrix \
  --ckpt "$OUT/${ARM}_base8k/model.pt" --out "$OUT/${ARM}_base8k/ladder" --max-new-tokens 160 \
  --limit-per-level "$EVAL_LIMIT_PER_LEVEL" \
  --light-root "${LIGHT_ROOT:-/work1/share/ac7sc1ejvp/t0579/light}" \
  --seeds "" --json "$OUT/${ARM}_base8k/ladder_matrix.json" 2>&1 | tail -20

echo "PIPELINE_DONE"
ls -lh "$OUT/base8k/model.pt" "$OUT/${ARM}_base8k/model.pt" "$OUT/${ARM}_base8k/ladder_matrix.json" 2>/dev/null
