#!/usr/bin/env bash
# T-0700：同 id 长跑抑制（空格循环止血）N 扫描
#
# 扫 N ∈ {0,8,16,32} × 两臂（S3 / S3W）× 30 道 L0 @480，约束开、贪心。
# N=0 是「与旧行为逐步一致」的对照列，必须和守卫列同表并列。
#
# 红线：不执行生成代码；每次运行写不同结果文件名。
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
NS=${NS:-"0 8 16 32"}

test -f "$OUT/S3W/model.pt" || { echo MISSING_S3W; exit 4; }
test -f "$OUT/S3/model.pt" || { echo MISSING_S3; exit 4; }

DRIVER=$OUT/guard_scan.py
cat > "$DRIVER" <<'PYEOF'
"""T-0700 N 扫描驱动：只生成、不执行生成代码。"""
import json
import sys
import time
from pathlib import Path

from lightprism.demo.eval_ladder import load_tasks
from lightprism.demo.eval_unconstrained import extract_code
from lightprism.demo.infer_demo import load_demo_generator


def longest_run(ids):
    best = run = 1 if ids else 0
    for a, b in zip(ids, ids[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def main(ckpt, tasks_dir, level, limit, budget, guard, out_path):
    limit, budget, guard = int(limit), int(budget), int(guard)
    tasks = [t for t in load_tasks(tasks_dir) if t["level"] == level][:limit]
    gen = load_demo_generator(ckpt, max_new_tokens=budget,
                              constrain_structure=True,
                              max_same_token_run=guard)
    vocab = gen.vocab
    blank = {i for i, t in enumerate(vocab.tokens) if t and not t.strip()}
    rows = []
    t0 = time.time()
    for i, task in enumerate(tasks, 1):
        out = gen.generate(task.get("prompt", ""), max_new_tokens=budget)
        ids = list(out.get("ids") or [])
        text = str(out.get("text") or "")
        code = extract_code(text)
        blanks = sum(1 for tid in ids if int(tid) in blank)
        rows.append({
            "id": task.get("id"),
            "structure_ok": bool(out.get("structure_ok")),
            "truncated": bool(out.get("truncated")),
            "counts_toward": bool(out.get("structure_ok")) and not out.get("truncated"),
            "has_vote": "<V:" in text,
            "empty_code": len(code) == 0,
            "code_len": len(code),
            "tokens": len(ids),
            "max_run": longest_run(ids),
            "blank_ratio": round(blanks / len(ids), 4) if ids else 0.0,
        })
        if i % 10 == 0:
            print(f"  …{i}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)

    def p50(vals):
        vals = sorted(vals)
        return vals[len(vals) // 2] if vals else 0

    n = len(rows)
    summary = {
        "ckpt": ckpt,
        "level": level,
        "budget": budget,
        "guard_n": int(guard),
        "n": n,
        "counts_toward": sum(1 for r in rows if r["counts_toward"]),
        "truncated": sum(1 for r in rows if r["truncated"]),
        "loop_ge100": sum(1 for r in rows if r["max_run"] >= 100),
        "max_run": max((r["max_run"] for r in rows), default=0),
        "empty_code": sum(1 for r in rows if r["empty_code"]),
        "has_vote": sum(1 for r in rows if r["has_vote"]),
        "code_len_p50": p50([r["code_len"] for r in rows]),
        "blank_ratio_mean": round(sum(r["blank_ratio"] for r in rows) / n, 4) if n else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        "rows": rows,
    }
    Path(out_path).write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print("RESULT " + json.dumps({k: v for k, v in summary.items() if k != "rows"},
                                 ensure_ascii=False), flush=True)
    print(f"[写入] {out_path}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
PYEOF

run_one () {
  local arm=$1 ckpt=$2 n=$3
  local log="$OUT/logs/guard_${arm}_n${n}.log"
  mkdir -p "$OUT/logs"
  echo "== ${arm} guard_n=${n} =="
  timeout 2400 $PY -u "$DRIVER" "$ckpt" data/eval/ladder L0 "$LIMIT" "$BUDGET" "$n" \
    "$OUT/${arm}/guard_L0_480_n${n}.json" > "$log" 2>&1
  local rc=$?
  echo "-- rc=${rc} --"
  grep -E "^RESULT|^\[写入\]" "$log" | tail -2
  if [ "$rc" -ne 0 ]; then
    echo "---- tail ----"
    tail -18 "$log"
  fi
}

for n in $NS; do
  run_one S3W "$OUT/S3W/model.pt" "$n"
done
for n in $NS; do
  run_one S3 "$OUT/S3/model.pt" "$n"
done
echo "SCNET_PHASE=completed"
