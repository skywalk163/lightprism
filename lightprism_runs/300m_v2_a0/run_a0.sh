#!/usr/bin/env bash
# T-0579 · A0 臂真训流水线（v1 数据 data/unified 重复到 300M token → 评测 → 打包）
#
# 口径：与 A1 完全同一套训练器/超参，唯一差别是数据——A0 用 v1 的 data/unified（约 2.1M token）
# 重复到 300M，用来隔离「训练器升级」本身：新基建 + 旧数据，预期仍然过拟合。
#
# 用法（作业内）：bash run_a0.sh <BASE>
set -uo pipefail

BASE="${1:-/work1/share/ac7sc1ejvp/t0579}"
ROOT="${LP_ROOT:-$BASE/lightprism}"
OUT="$BASE/out/a0"
LOGS="$OUT/logs"
mkdir -p "$OUT" "$LOGS"

export PYTHONPATH="$ROOT/src:$ROOT/lightprism_runs/300m_v2_a0"
PY=/public/home/skywalk/venv-lp/bin/python
TORCHRUN=/public/home/skywalk/venv-lp/bin/torchrun
NPROC="${NPROC:-8}"
SEQ=1024
BATCH=4
GRAD_ACCUM=4
PORT=29611

# 与 A1 同为 300M token：每步 token = SEQ*BATCH*GRAD_ACCUM*NPROC
TPS=$((SEQ*BATCH*GRAD_ACCUM*NPROC))
STEPS_TOTAL=$(( (300000000 + TPS - 1) / TPS ))
echo "== plan == NPROC=$NPROC tokens/step=$TPS total=$STEPS_TOTAL"

echo "== host =="; hostname; date
"$PY" -c "import torch;print(torch.__version__, torch.version.hip, torch.cuda.device_count())"
cd "$ROOT" || exit 4

echo "== A0 单段：${STEPS_TOTAL} 步 = 300M token（v1 数据重复）=="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=$PORT -m lightprism.demo.train_demo \
  --config configs/300m.json --steps "$STEPS_TOTAL" --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
  --data-dir data/unified --out-dir "$OUT" \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 200 \
  --keep-best 1 --keep-last 1 2>&1 | tee "$LOGS/train.log"
echo "TRAIN_RC=${PIPESTATUS[0]}"

"$PY" - <<PY
import json, pathlib
p = pathlib.Path("$OUT/train_log.json")
if p.is_file():
    d = json.loads(p.read_text(encoding="utf-8"))
    print(json.dumps({k: d.get(k) for k in ("steps","step_count","tokens_seen","world_size","device","amp","elapsed_s","peak_mem_mb","final_loss","val_history")}, ensure_ascii=False))
PY

echo "== eval: 四级阶梯 + 36 条连续性集 =="
"$PY" -m lightprism.demo.eval_ladder --tasks data/eval/ladder --matrix \
  --ckpt "$OUT/model.pt" --out "$OUT/ladder" --max-new-tokens 160 \
  --seeds "" --json "$OUT/ladder_matrix.json" 2>&1 | tail -20
echo "LADDER_RC=${PIPESTATUS[0]}"
"$PY" -m lightprism.demo.eval_ladder --tasks data/eval/ladder \
  --continuity data/eval/unconstrained_tasks.json --ckpt "$OUT/model.pt" \
  --max-new-tokens 160 --json "$OUT/continuity36.json" 2>&1 | tail -20
echo "CONT_RC=${PIPESTATUS[0]}"

tar -czf "$BASE/a0_results.tar.gz" -C "$BASE" out/a0 2>/dev/null || true
echo "PIPELINE_DONE"
