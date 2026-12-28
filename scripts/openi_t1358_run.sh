#!/usr/bin/env bash
# T-1358 · OpenI 云脑「训练任务」单变量真训入口（1×A100 40G 先导）
#
# 做什么：
#   1. c2net 上下文取 code/dataset/output 路径；
#   2. 数据集里取 translation_tasks.jsonl.gz + model_fp16_nop/ 分片；
#   3. 合并分片 → resume 续训 306 步（20M token 口径同 T-0715）；
#   4. 30 题 L0 @480 评测（同 T-0715 驱动口径），结果 upload_output。
#
# 启动文件（OpenI 训练任务表单「启动文件」）：scripts/openi_entry_t1358.py
set -uo pipefail

say() { echo "[t1358-openi] $*"; }

# ---- 1) c2net 路径 ---------------------------------------------------------
eval "$(python3 - <<'PYEOF'
try:
    from c2net.context import prepare
    ctx = prepare()
    print("C2_CODE=%s" % (getattr(ctx, "code_path", "") or ""))
    print("C2_DATA=%s" % (getattr(ctx, "dataset_path", "") or ""))
    print("C2_OUT=%s" % (getattr(ctx, "output_path", "") or ""))
except Exception as e:
    print("C2_CODE=")
    print("C2_DATA=")
    print("C2_OUT=")
PYEOF
)"

ROOT="${LP_ROOT:-${C2_CODE:-/code}/lightprism}"
[ -d "$ROOT" ] || ROOT="${C2_CODE:-/code}"
[ -d "$ROOT" ] || ROOT="$(dirname "$(dirname "$0")")"
say "ROOT=$ROOT C2_DATA=$C2_DATA C2_OUT=$C2_OUT"
[ -d "$ROOT/src/lightprism" ] || { say "no lightprism src under $ROOT"; exit 2; }
cd "$ROOT" || exit 2
export PYTHONPATH="$ROOT/src"
export PYTHONIOENCODING=utf-8

PY=python3
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available());raise SystemExit(0 if torch.cuda.is_available() else 1)" || { say "CUDA not available"; exit 2; }

DATA_ROOT="${C2_DATA:-/tmp/data}"
say "dataset_path roots:"
ls -la "$DATA_ROOT" 2>/dev/null | head -20

# 找到数据集里的 translation_tasks.jsonl.gz 与 model_fp16_nop 分片（递归找）
TGZ="$(find "$DATA_ROOT" -name 'translation_tasks.jsonl.gz' 2>/dev/null | head -1)"
PARTS_DIR="$(find "$DATA_ROOT" -type d -name 'model_fp16_nop' 2>/dev/null | head -1)"
[ -n "$TGZ" ] || { say "translation_tasks.jsonl.gz not found under $DATA_ROOT"; find "$DATA_ROOT" -maxdepth 3 | head -30; exit 3; }
say "TGZ=$TGZ PARTS_DIR=$PARTS_DIR"

WORK="${C2_OUT:-/tmp}/t1358_work"
mkdir -p "$WORK/data" "$WORK/out"
DATA_DIR="$WORK/data/short25"
if [ ! -f "$DATA_DIR/translation_tasks.jsonl" ]; then
  mkdir -p "$DATA_DIR"
  gunzip -c "$TGZ" > "$DATA_DIR/translation_tasks.jsonl" || { say "gunzip failed"; exit 3; }
fi
say "data rows: $(wc -l < "$DATA_DIR/translation_tasks.jsonl")"

RESUME="$WORK/model_fp16_nop.pt"
if [ ! -f "$RESUME" ] && [ -n "$PARTS_DIR" ]; then
  cat "$PARTS_DIR"/model_fp16_nop.part* > "$RESUME" || { say "concat parts failed"; exit 3; }
fi
if [ -f "$RESUME" ]; then
  say "resume ckpt bytes: $(stat -c%s "$RESUME")"
else
  say "WARN: no resume ckpt found (PARTS_DIR=$PARTS_DIR) — 将从零训练，结论不可与 SCNet 对比"
fi

# ---- 2) 训练：续训 306 步（累计 steps=3969），口径对齐 T-0715 ---------------
STEPS="${LP_STEPS:-3969}"
NPROC_LOCAL="${NPROC_SINGLE:-1}"
say "train: steps=$STEPS seq=1024 batch=4 grad_accum=4 amp=auto"
$PY -m lightprism.demo.train_demo \
  --config configs/300m.json --steps "$STEPS" \
  --seq-len 1024 --batch-size 4 --grad-accum 4 \
  --data-dir "$DATA_DIR" --out-dir "$WORK/out/SYN" \
  $( [ -f "$RESUME" ] && echo "--resume $RESUME" ) \
  --prompt-style task --structure-weight 0.3 \
  --device cuda --amp auto --activation-checkpointing \
  --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 \
  --keep-best 0 --keep-last 1 2>&1 | tee "$WORK/out/train.log" | tail -15

if [ ! -f "$WORK/out/SYN/model.pt" ]; then say "TRAIN_FAIL no model.pt"; exit 4; fi

# ---- 3) 30 题 L0 @480 评测（同 T-0715 驱动口径） ----------------------------
$PY - "$WORK/out/SYN/model.pt" "$ROOT/data/eval/ladder" L0 30 480 2871 "$WORK/out/guard_L0_480_n0.json" <<'PYEOF'
import json, sys, time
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

ckpt, tasks_dir, level, limit, budget, close_id, out_path = sys.argv[1:8]
limit, budget, close_id = int(limit), int(budget), int(close_id)
tasks = [t for t in load_tasks(tasks_dir) if t["level"] == level][:limit]
gen = load_demo_generator(ckpt, max_new_tokens=budget, constrain_structure=True, max_same_token_run=0)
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
        "id": task.get("id"), "structure_ok": bool(out.get("structure_ok")),
        "truncated": bool(out.get("truncated")),
        "counts_toward": bool(out.get("structure_ok")) and not out.get("truncated"),
        "has_vote": "<V:" in text, "natural_close": natural,
        "close_pos": close_positions[:3], "empty_code": len(code) == 0,
        "code_len": len(code), "tokens": len(ids), "max_run": longest_run(ids),
        "blank_ratio": round(blanks / len(ids), 4) if ids else 0.0,
        "fingerprint": [len(code), len(ids), round(blanks / len(ids), 2) if ids else 0.0],
    })
    if i % 10 == 0:
        print(f"  …{i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)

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
Path(out_path).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print("RESULT " + json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False), flush=True)
PYEOF
EVAL_RC=$?
say "eval rc=$EVAL_RC"

# ---- 4) 回传产物 ------------------------------------------------------------
if [ -n "${C2_OUT:-}" ] && command -v python3 >/dev/null 2>&1; then
  mkdir -p "$C2_OUT"
  cp -f "$WORK/out/train.log" "$C2_OUT/" 2>/dev/null || true
  cp -f "$WORK/out/guard_L0_480_n0.json" "$C2_OUT/" 2>/dev/null || true
  cp -f "$WORK/out/SYN/model.pt" "$C2_OUT/model_SYN.pt" 2>/dev/null || true
  python3 -c "
from c2net.context import upload_output
try:
    upload_output()
    print('[t1358-openi] upload_output ok')
except Exception as e:
    print('[t1358-openi] upload_output skip:', e)
" || true
fi
echo "T1358_OPENI_DONE eval_rc=$EVAL_RC"
