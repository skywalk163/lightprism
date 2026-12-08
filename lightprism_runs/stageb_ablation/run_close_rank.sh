#!/usr/bin/env bash
# T-0701：收尾概率诊断（只诊断，不改训练 / 不改约束 / 不带守卫）
#
# 对 S3 / S3W 两臂各跑一遍「长文吃满」题（T-0671 的 filler 结果里
# truncated=True 且 longest_same_id_run<100），逐步记录 </CODE> 的名次与概率。
#
# 用法：
#   bash lightprism_runs/stageb_ablation/run_close_rank.sh
#   STAMP=20261208b BUDGET=480 LIMIT=10 bash lightprism_runs/stageb_ablation/run_close_rank.sh
#
# 红线：不动 max_same_token_run（保持 0）、不动结构约束、不改题/checker；
# 每次运行必须换 STAMP，探针自身也会拒绝覆盖同名结果。
set -uo pipefail

REPO=${REPO:-/work1/share/ac7sc1ejvp/t0579/lightprism}
OUT=${OUT:-/work1/share/ac7sc1ejvp/t0612/out}
PY=${PY:-/public/home/skywalk/venv-lp/bin/python}
TASKS=${TASKS:-data/eval/ladder}
LEVEL=${LEVEL:-L0}
BUDGET=${BUDGET:-480}
STAMP=${STAMP:-20261208}
LIMIT=${LIMIT:-0}
ARMS=${ARMS:-"S3 S3W"}

cd "$REPO" || { echo "NO_REPO $REPO"; exit 4; }
export PYTHONPATH=src
export PYTHONIOENCODING=utf-8

echo "close_rank_hits=$(grep -c 'def rank_of' scripts/probe_close_rank.py)"
echo "guard_default=$(grep -c 'max_same_token_run=0' scripts/probe_close_rank.py)"
"$PY" -c 'import sys; print("py", sys.version.split()[0])' || { echo "BAD_PY $PY"; exit 5; }

"$PY" scripts/probe_close_rank.py --selftest || { echo "SELFTEST_FAIL"; exit 5; }

for arm in $ARMS; do
  ckpt="$OUT/$arm/model.pt"
  pick="$OUT/$arm/filler_L0_480_constrained.json"
  res="$OUT/$arm/close_rank_${LEVEL}_${BUDGET}_${STAMP}.json"
  echo "== $arm =="
  if [ ! -f "$ckpt" ]; then echo "MISSING_CKPT $ckpt"; continue; fi
  if [ ! -f "$pick" ]; then echo "MISSING_PICK $pick"; continue; fi
  if [ -f "$res" ]; then echo "EXISTS_SKIP $res"; continue; fi
  "$PY" scripts/probe_close_rank.py \
    --ckpt "$ckpt" --tasks "$TASKS" --level "$LEVEL" \
    --budget "$BUDGET" --pick-json "$pick" --limit "$LIMIT" \
    --out "$res"
  echo "-- rc=$? file=$res --"
done

echo "DONE_CLOSE_RANK"
