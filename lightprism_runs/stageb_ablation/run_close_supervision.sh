#!/usr/bin/env bash
# T-0630 · 闭合监督：只改 structure_weight 一个变量（0.3 → 1.0）
#
# 前置（由 T-0630 第一步量化给出，作业 1349106 / 1349522）：
#   S3 臂 Stage B 共 35,929 条样本，`</CODE>` 35,929 个；
#   落入打包块 35,926（99.99%）、被 prompt mask 0、被末块丢弃 3（0.008%）。
#   → 卡面「打包/截断让闭合标签没进窗口」被证伪；
#   → `</CODE>` 权重 0.3，占总 loss 权重约 0.033%（1/3037），是「稀」不是「缺」。
#
# 本脚本只跑一个臂：W1.0 = S3 数据 + task 风格 + structure_weight=1.0，
# 其余全部对齐 T-0612（同 base、同 20M token / 306 步、同 seed 20261112）。
#
# 用法（作业内）：
#   bash lightprism_runs/stageb_ablation/run_close_supervision.sh /work1/share/ac7sc1ejvp/t0612
set -uo pipefail
set +u
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH-}"
source /public/software/compiler/dtk-26.04/env.sh
set -u

BASE="${1:-/work1/share/ac7sc1ejvp/t0612}"
# 注意：代码仓在 t0579 下，结果/ckpt 在 t0612 下——两者不是同一个目录
ROOT="${LP_ROOT:-/work1/share/ac7sc1ejvp/t0579/lightprism}"
OUT="$BASE/out"
ARM="${ARM_NAME:-S3W}"
WEIGHT="${STRUCTURE_WEIGHT:-1.0}"
NPROC="${NPROC:-4}"
SEQ=1024
BATCH=4
GRAD_ACCUM=4
STEPS_A=$(( (240000000 + SEQ*BATCH*GRAD_ACCUM*NPROC - 1) / (SEQ*BATCH*GRAD_ACCUM*NPROC) ))
STEPS_ARM=$(( (20000000 + SEQ*BATCH*GRAD_ACCUM*NPROC - 1) / (SEQ*BATCH*GRAD_ACCUM*NPROC) ))

PY=/public/home/skywalk/venv-lp/bin/python
TORCHRUN=/public/home/skywalk/venv-lp/bin/torchrun
mkdir -p "$OUT/logs"
cd "$ROOT" || exit 4
export PYTHONPATH="$ROOT/src"

for f in "$OUT/base/model.pt" "$OUT/ablation_data/S3/stage_b/translation_tasks.jsonl"; do
  [ -f "$f" ] || { echo "【中止】缺输入：$f"; exit 4; }
done

echo "== $ARM：structure_weight=$WEIGHT（其余对齐 T-0612）步数 $((STEPS_A + STEPS_ARM)) =="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29651 -m lightprism.demo.train_demo \
  --config configs/300m.json --steps $((STEPS_A + STEPS_ARM)) \
  --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
  --data-dir "$OUT/ablation_data/S3/stage_b" --out-dir "$OUT/$ARM" \
  --resume "$OUT/base/model.pt" --prompt-style task --structure-weight "$WEIGHT" \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 \
  --keep-best 0 --keep-last 1 2>&1 | tee "$OUT/logs/${ARM}_train.log" | tail -12
RC=${PIPESTATUS[0]}
[ "$RC" -eq 0 ] || { echo "【中止】训练失败 rc=$RC"; exit 6; }

echo "== $ARM：评测 220 题 @480（口径 structure_ok and not truncated）=="
"$PY" -m lightprism.demo.eval_ladder --tasks data/eval/ladder --matrix \
  --ckpt "$OUT/$ARM/model.pt" --out "$OUT/$ARM/ladder" --max-new-tokens 480 \
  --light-root "${LIGHT_ROOT:-$BASE/light}" --seeds "" --json "$OUT/$ARM/ladder_matrix.json" 2>&1 | tail -25
echo "【完】eval rc=${PIPESTATUS[0]}"
