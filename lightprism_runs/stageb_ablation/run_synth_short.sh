#!/usr/bin/env bash
# T-1358 · 短解 25% 混入 Stage B：单变量 4×DCU 真训与收尾闸门口
#
# 对齐 T-0715/T-0721：base 起点、20M token / 306 步、--seq-len 1024、batch 4 /
# grad_accum 4 / nproc 4、seed 20261112、structure_weight 0.3、prompt 风格 task、
# 解码守卫 0、评测题与 G2 门槛。唯一变量：Stage B 里 T-1357 合成短解占比 25%。
#
# 用法（作业内）：
#   bash lightprism_runs/stageb_ablation/run_synth_short.sh /work1/share/ac7sc1ejvp/t0612
set -uo pipefail
set +u
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH-}"
source /public/software/compiler/dtk-26.04/env.sh
set -u

BASE="${1:-/work1/share/ac7sc1ejvp/t0612}"
ROOT="${LP_ROOT:-/work1/share/ac7sc1ejvp/t0579/lightprism}"
OUT="$BASE/out"
ARM="${ARM_NAME:-SYN}"
WEIGHT="${STRUCTURE_WEIGHT:-0.3}"
NPROC="${NPROC:-4}"
SHARE="${SHORT_SHARE:-0.25}"
SEQ=1024
BATCH=4
GRAD_ACCUM=4
STEPS_A=$(( (240000000 + SEQ*BATCH*GRAD_ACCUM*NPROC - 1) / (SEQ*BATCH*GRAD_ACCUM*NPROC) ))
STEPS_ARM=$(( (20000000 + SEQ*BATCH*GRAD_ACCUM*NPROC - 1) / (SEQ*BATCH*GRAD_ACCUM*NPROC) ))
STEPS=$(( STEPS_A + STEPS_ARM ))

PY=/public/home/skywalk/venv-lp/bin/python
TORCHRUN=/public/home/skywalk/venv-lp/bin/torchrun
mkdir -p "$OUT/logs"
cd "$ROOT" || { echo NO_REPO; exit 4; }
export PYTHONPATH="$ROOT/src"
export PYTHONIOENCODING=utf-8

SRC_DATA="$OUT/ablation_data/S3/stage_b"
SHORT_SAMPLES="$ROOT/reports/short_solutions_summary_2026-12.json"
DATA="$OUT/synthshort_data/short${SHARE//./}"
for f in "$OUT/base/model.pt" "$SRC_DATA/translation_tasks.jsonl" "$SHORT_SAMPLES"; do
  [ -f "$f" ] || { echo "MISSING $f"; exit 4; }
done

echo "py=$("$PY" -c 'import sys;print(sys.version.split()[0])') steps=$STEPS share=$SHARE weight=$WEIGHT"
"$PY" scripts/build_synth_short_stageb.py --selftest || { echo SELFTEST_FAIL_SYNTH; exit 5; }

# ---- 1) 造数据（唯一变量） ------------------------------------------------
if [ -f "$DATA/manifest.json" ]; then
  echo "== 数据已存在，复用 $DATA =="
else
  echo "== 合成 Stage B → $DATA =="
  "$PY" scripts/build_synth_short_stageb.py \
    --samples "$SHORT_SAMPLES" \
    --base-stage-b "$SRC_DATA/translation_tasks.jsonl" \
    --out "$DATA" --target-short-share "$SHARE" --total 35325 \
    --seed 20261112 --decisions "$SRC_DATA/decisions.jsonl" || { echo BUILD_FAIL; exit 5; }
fi
"$PY" - <<PYEOF
import json
m = json.load(open("$DATA/manifest.json", encoding="utf-8"))
print("PLAN " + json.dumps(m["plan"], ensure_ascii=False))
print("OUT  " + json.dumps(m["output"], ensure_ascii=False))
PYEOF

# ---- 2) 训练（20M token / 306 步，其余对齐 T-0715） ----------------------
echo "== 训练 $ARM：steps=$STEPS structure_weight=$WEIGHT =="
"$TORCHRUN" --nproc_per_node="$NPROC" --master_port=29671 -m lightprism.demo.train_demo \
  --config configs/300m.json --steps "$STEPS" \
  --seq-len "$SEQ" --batch-size "$BATCH" --grad-accum "$GRAD_ACCUM" \
  --data-dir "$DATA" --out-dir "$OUT/$ARM" \
  --resume "$OUT/base/model.pt" --prompt-style task --structure-weight "$WEIGHT" \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 \
  --keep-best 0 --keep-last 1 2>&1 | tee "$OUT/logs/${ARM}_train.log" | tail -12

if [ ! -f "$OUT/$ARM/model.pt" ]; then echo "TRAIN_FAIL $ARM"; exit 6; fi

# ---- 3) 同口径评测：30 题 L0 @480，贪心，约束开，守卫 0 -------------------
DRIVER=$OUT/synthshort_scan.py
cat > "$DRIVER" <<'PYEOF'
"""T-1358 评测驱动：与 T-0715 同口径，记自然收尾/结构率/循环/空白/指纹。"""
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


def main(ckpt, tasks_dir, level, limit, budget, close_id, out_path):
    limit, budget, close_id = int(limit), int(budget), int(close_id)
    tasks = [t for t in load_tasks(tasks_dir) if t["level"] == level][:limit]
    gen = load_demo_generator(ckpt, max_new_tokens=budget,
                              constrain_structure=True,
                              max_same_token_run=0)
    vocab = gen.vocab
    blank = {i for i, t in enumerate(vocab.tokens) if t and not t.strip()}
    rows = []
    t0 = time.time()
    for i, task in enumerate(tasks, 1):
        out = gen.generate(task.get("prompt", ""), max_new_tokens=budget)
        ids = [int(x) for x in (out.get("ids") or [])]
        text = str(out.get("text") or "")
        code = extract_code(text)
        blanks = sum(1 for tid in ids if tid in blank)
        close_positions = [j for j, tid in enumerate(ids) if tid == close_id]
        natural = any(j <= len(ids) - 3 for j in close_positions)
        rows.append({
            "id": task.get("id"),
            "structure_ok": bool(out.get("structure_ok")),
            "truncated": bool(out.get("truncated")),
            "counts_toward": bool(out.get("structure_ok")) and not out.get("truncated"),
            "has_vote": "<V:" in text,
            "natural_close": natural,
            "close_pos": close_positions[:3],
            "empty_code": len(code) == 0,
            "code_len": len(code),
            "tokens": len(ids),
            "max_run": longest_run(ids),
            "blank_ratio": round(blanks / len(ids), 4) if ids else 0.0,
            "fingerprint": [len(code), len(ids), round(blanks / len(ids), 2) if ids else 0.0],
        })
        if i % 10 == 0:
            print(f"  …{i}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)

    def p50(vals):
        vals = sorted(vals)
        return vals[len(vals) // 2] if vals else 0

    n = len(rows)
    summary = {
        "ckpt": ckpt, "level": level, "budget": budget, "guard_n": 0, "n": n,
        "counts_toward": sum(1 for r in rows if r["counts_toward"]),
        "truncated": sum(1 for r in rows if r["truncated"]),
        "natural_close": sum(1 for r in rows if r["natural_close"]),
        "loop_ge100": sum(1 for r in rows if r["max_run"] >= 100),
        "max_run": max((r["max_run"] for r in rows), default=0),
        "empty_code": sum(1 for r in rows if r["empty_code"]),
        "has_vote": sum(1 for r in rows if r["has_vote"]),
        "unique_fingerprints": len({tuple(r["fingerprint"]) for r in rows}),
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

echo "== 评测 $ARM：30 题 L0 @480 =="
timeout 2400 "$PY" -u "$DRIVER" "$OUT/$ARM/model.pt" "$ROOT/data/eval/ladder" L0 30 480 2871 \
  "$OUT/$ARM/guard_L0_480_n0.json" 2>&1 | tail -6 || echo EVAL_FAIL $ARM

echo "SCNET_PHASE=completed"
