#!/usr/bin/env bash
# T-0579 · A1 臂真训流水线（v2 数据 300M token：Stage A 240M + Stage B 60M → 评测 → 打包）
#
# 口径（与 reports/真训第一轮_2026-12.md 一致）：
#   * configs/300m.json，seq 2048，batch 8/卡，8 卡 → 131072 token/步
#   * Stage A 1831 步 ≈ 240.0M token（v2 去重池 corpus）
#   * Stage B 458 步 ≈ 60.0M token（任务/决策/翻译/工程体 SFT，续训）
#   * 合计 2289 步 = 300,024,000 token；判定不看 val loss
#
# 全量训练只跑一次：脚本开头先跑 5 步自检（落到 _selfcheck 目录），
# 自检不过就直接退出，不进入长跑。
#
# 用法（作业内）：bash run_a1.sh <BASE>
set -uo pipefail

BASE="${1:-/work1/share/ac7sc1ejvp/t0579}"
ROOT="${LP_ROOT:-$BASE/lightprism}"
DATA="$BASE/a1data"
OUT="$BASE/out/a1"
LOGS="$OUT/logs"
mkdir -p "$OUT" "$LOGS"

export PYTHONPATH="$ROOT/src:$ROOT/lightprism_runs/300m_v2_a1/tools"
PY=/public/home/skywalk/venv-lp/bin/python
TORCHRUN=/public/home/skywalk/venv-lp/bin/torchrun
NPROC="${NPROC:-8}"
SEQ=1024
BATCH=4
GRAD_ACCUM=4
PORT=29601

# 300M token 目标按实际卡数换算步数（每步 token = SEQ*BATCH*GRAD_ACCUM*NPROC）
TPS=$((SEQ*BATCH*GRAD_ACCUM*NPROC))
STEPS_TOTAL=$(( (300000000 + TPS - 1) / TPS ))
STEPS_A=$(( (240000000 + TPS - 1) / TPS ))
echo "== plan == NPROC=$NPROC tokens/step=$TPS stageA=$STEPS_A total=$STEPS_TOTAL"

echo "== host =="; hostname; date
echo "== torch =="; "$PY" -c "import torch;print(torch.__version__, torch.version.hip, torch.cuda.device_count())"
cd "$ROOT" || exit 4

echo "== 自检：5 步（不进正式产物目录）=="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=$PORT -m lightprism.demo.train_demo \
  --config configs/300m.json --steps 5 --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
  --data-dir "$DATA/stage_a" --out-dir "$OUT/_selfcheck" \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --seed 20261112 --log-every 1 --eval-every 0 \
  --keep-best 0 --keep-last 0 2>&1 | tail -25
SELF_RC=${PIPESTATUS[0]}
echo "SELFCHECK_RC=$SELF_RC"
if [ "$SELF_RC" -ne 0 ]; then
  echo "【中止】5 步自检失败，不进入全量训练。"
  exit 9
fi
rm -rf "$OUT/_selfcheck"

echo "== stage A: ${STEPS_A} steps (240M tokens) =="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=$PORT -m lightprism.demo.train_demo \
  --config configs/300m.json --steps "$STEPS_A" --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
  --data-dir "$DATA/stage_a" --out-dir "$OUT" \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 250 \
  --keep-best 1 --keep-last 1 2>&1 | tee "$LOGS/stage_a.log"
echo "STAGE_A_RC=${PIPESTATUS[0]}"

echo "== stage B: 续训到 ${STEPS_TOTAL} 步（+60M tokens，任务/决策 SFT）=="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=$((PORT+1)) -m lightprism.demo.train_demo \
  --config configs/300m.json --steps "$STEPS_TOTAL" --seq-len $SEQ --batch-size $BATCH --grad-accum $GRAD_ACCUM \
  --data-dir "$DATA/stage_b" --out-dir "$OUT" --resume auto \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 250 \
  --keep-best 1 --keep-last 1 2>&1 | tee "$LOGS/stage_b.log"
echo "STAGE_B_RC=${PIPESTATUS[0]}"

echo "== 产物 =="
ls -lh "$OUT"/*.pt "$OUT"/train_log.json 2>/dev/null
"$PY" - <<PY
import json, pathlib
p = pathlib.Path("$OUT/train_log.json")
if p.is_file():
    d = json.loads(p.read_text(encoding="utf-8"))
    print(json.dumps({k: d.get(k) for k in ("steps","step_count","tokens_seen","world_size","device","amp","elapsed_s","peak_mem_mb","final_loss","val_history")}, ensure_ascii=False))
    ds = d.get("dataset") or {}
    print("dataset:", json.dumps({k: ds.get(k) for k in ("corpus_tokens","sample_tokens","train_tokens","train_blocks","val_blocks","sample_counts","loss_mask","structure_weight","control_ratio","decision_ratio","masked_prompt_tokens")}, ensure_ascii=False))
PY

echo "== eval: 四级阶梯（L0~L3，全量）=="
"$PY" -m lightprism.demo.eval_ladder --tasks data/eval/ladder --matrix \
  --ckpt "$OUT/model.pt" --out "$OUT/ladder" --max-new-tokens 160 \
  --seeds "" --json "$OUT/ladder_matrix.json" 2>&1 | tail -30
echo "LADDER_RC=${PIPESTATUS[0]}"

echo "== eval: 旧 36 条连续性集 =="
"$PY" -m lightprism.demo.eval_ladder --tasks data/eval/ladder \
  --continuity data/eval/unconstrained_tasks.json --ckpt "$OUT/model.pt" \
  --max-new-tokens 160 --json "$OUT/continuity36.json" 2>&1 | tail -30
echo "CONT_RC=${PIPESTATUS[0]}"

echo "== pack =="
tar -czf "$BASE/a1_results.tar.gz" -C "$BASE" out/a1 2>/dev/null || true
ls -lh "$BASE/a1_results.tar.gz" 2>/dev/null
echo "PIPELINE_DONE"
