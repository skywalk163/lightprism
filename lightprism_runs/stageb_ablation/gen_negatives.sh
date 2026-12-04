#!/usr/bin/env bash
# T-0614 · 在集群上批量生成 Stage B 的 FAIL 负例（真 checker 取证）
#
# 输入：T-0579 的 Stage B 样本（35,325 条 task→code，含 light 代码）
# 输出：$BASE/negatives.jsonl + negatives.audit.json
#
# 规模参考（本地实测，6 并发）：
#   * 132 候选 / 20 源，95 次 check，20 条通过（21%）
#   * 2000 条约需 ~9,500 次 check；16 并发预计 1–1.5 h
#   * 15,100 条（35k 正例的 30%）约需 ~7 万次 check，建议分片跑
#
# 用法（作业内）：
#   TARGET=2000 JOBS=16 bash lightprism_runs/stageb_ablation/gen_negatives.sh /work1/share/ac7sc1ejvp/t0612
set -uo pipefail

BASE="${1:-/work1/share/ac7sc1ejvp/t0612}"
ROOT="${LP_ROOT:-$BASE/lightprism}"
SRC="${SRC:-$BASE/a1data/stage_b/translation_tasks.jsonl}"
OUT="${OUT:-$BASE/negatives.jsonl}"
LIGHT="${LIGHT_ROOT:-$BASE/light}"
TARGET="${TARGET:-2000}"
JOBS="${JOBS:-16}"
TIMEOUT="${TIMEOUT:-6}"
PY=/public/home/skywalk/venv-lp/bin/python

[ -f "$SRC" ] || { echo "【中止】缺输入：$SRC"; exit 4; }
[ -d "$LIGHT/cli" ] || { echo "【中止】light 仓不完整：$LIGHT"; exit 4; }

cd "$ROOT" || exit 4
echo "== gen negatives == source=$SRC target=$TARGET jobs=$JOBS light=$LIGHT"
"$PY" scripts/gen_stageb_negatives.py \
  --source "$SRC" --out "$OUT" \
  --target "$TARGET" --jobs "$JOBS" --timeout "$TIMEOUT" \
  --light-root "$LIGHT" --eval-dir "$ROOT/data/eval/ladder" 2>&1 | tee "$BASE/gen_negatives.log"
RC=${PIPESTATUS[0]}
echo "GEN_RC=$RC"
[ -f "$OUT" ] && wc -l "$OUT"
[ -f "${OUT%.jsonl}.audit.json" ] && cat "${OUT%.jsonl}.audit.json"
exit "$RC"