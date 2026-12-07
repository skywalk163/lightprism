#!/usr/bin/env bash
# T-0671：正文塌缩探针（同题 30 道 L0，预算 480，约束开）× 两臂
#
# 依赖：仓库 scripts/probe_filler_collapse.py 已上传到集群；
#       $BASE/out/{S3,S3W}/model.pt 已存在（T-0612 / T-0630 产物）。
# 红线：每次探针写不同结果文件名（T-0630 因三次共用一个文件名丢了行级数据）。
set -uo pipefail
set +u
source /public/software/compiler/dtk-26.04/env.sh
set -u
BASE=${BASE:-/work1/share/ac7sc1ejvp/t0612}
ROOT=${ROOT:-/work1/share/ac7sc1ejvp/t0579/lightprism}
OUT=$BASE/out
cd "$ROOT" || { echo NO_REPO; exit 4; }
export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1
PY=${PY:-/public/home/skywalk/venv-lp/bin/python}
LIMIT=${LIMIT:-30}
BUDGET=${BUDGET:-480}

test -f "$ROOT/scripts/probe_filler_collapse.py" || { echo MISSING_PROBE; exit 4; }
test -f "$OUT/S3W/model.pt" || { echo MISSING_S3W; exit 4; }
test -f "$OUT/S3/model.pt" || { echo MISSING_S3; exit 4; }

echo "== selftest =="
$PY -u scripts/probe_filler_collapse.py --selftest || { echo SELFTEST_FAIL; exit 5; }

echo "== S3W L0 x${LIMIT} @${BUDGET} 约束开 =="
timeout 2400 $PY -u scripts/probe_filler_collapse.py \
  --ckpt "$OUT/S3W/model.pt" --label S3W --level L0 \
  --limit "$LIMIT" --budget "$BUDGET" \
  --out "$OUT/S3W/filler_L0_${BUDGET}_constrained.json" \
  > "$OUT/logs/filler_S3W.log" 2>&1
echo "-- S3W rc=$? --"
grep -E "^RESULT|^\[写入\]" "$OUT/logs/filler_S3W.log" | tail -2

echo "== S3 L0 x${LIMIT} @${BUDGET} 约束开（基线对照）=="
timeout 2400 $PY -u scripts/probe_filler_collapse.py \
  --ckpt "$OUT/S3/model.pt" --label S3 --level L0 \
  --limit "$LIMIT" --budget "$BUDGET" \
  --out "$OUT/S3/filler_L0_${BUDGET}_constrained.json" \
  > "$OUT/logs/filler_S3.log" 2>&1
echo "-- S3 rc=$? --"
grep -E "^RESULT|^\[写入\]" "$OUT/logs/filler_S3.log" | tail -2
echo "SCNET_PHASE=completed"
