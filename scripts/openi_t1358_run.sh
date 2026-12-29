#!/usr/bin/env bash
# T-1358 · OpenI 云脑「训练任务」单变量真训入口（1×A100 40G 先导）
#
# 做什么：
#   1. c2net 上下文取 code/dataset/output 路径（只解析 stdout 里的路径行，屏蔽 c2net banner）；
#   2. 数据集里取 translation_tasks.jsonl.gz + model_fp16_nop_small/part* 分片；缺 decisions.jsonl 时用仓库同源文件补齐；
#   3. 合并分片 → 校验 checkpoint（必须是有 step=3663 的 base，且可无 optim）→ 续训 306 步；
#      单卡时 grad_accum 自动补到 16，保持 T-0715 的 65,536 token/步 / 20M token 口径；
#   4. 30 题 L0 @480 评测（同 T-0715 驱动口径），结果 upload_output。
#
# 启动文件（OpenI 训练任务表单「启动文件」）：scripts/openi_entry_t1358.py
#
# 本地排障用环境变量（生产默认值不变）：
#   LP_ALLOW_CPU=1   允许无 GPU 的 CPU/off 冒烟（数字不可当 GPU 结论）
#   LP_CONFIG / LP_SEQ / LP_BATCH / LP_GRAD_ACCUM / LP_TOKENS_PER_STEP
#   LP_BASE_STEP / LP_RUN_STEPS / LP_STEPS
#   LP_EVAL_LEVEL / LP_EVAL_LIMIT / LP_EVAL_BUDGET / LP_SKIP_CKPT_CHECK
set -uo pipefail

say() { echo "[t1358-openi] $*"; }

# ---- 0) Python 解释器 -------------------------------------------------------
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
else
  PY=""
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys" >/dev/null 2>&1; then
      PY="$c"
      break
    fi
  done
  [ -n "$PY" ] || { say "no usable python3/python"; exit 2; }
fi
say "python=$PY ($("$PY" -V 2>&1))"

# ---- 1) c2net 路径 ----------------------------------------------------------
# 注意：c2net.context.prepare() 会向 stdout 打印 ASCII banner；直接 eval 会把 banner 当 shell 命令执行，
# 导致 eval 语法错误、C2_* 全部落空。这里把 prepare 的 stdout 重定向到 stderr，只让 stdout 输出路径行。
C2_CODE=""
C2_DATA=""
C2_OUT=""
if [ -z "${LP_DATA_ROOT:-}" ]; then
  C2_ENV="$("$PY" - <<'PYEOF'
import contextlib
import shlex
import sys

code = data = out = ""
try:
    from c2net.context import prepare
    with contextlib.redirect_stdout(sys.stderr):
        ctx = prepare()
    code = getattr(ctx, "code_path", "") or ""
    data = getattr(ctx, "dataset_path", "") or ""
    out = getattr(ctx, "output_path", "") or ""
except Exception as exc:  # c2net 不在镜像里 / 平台变量缺失时退回本地路径
    print("[t1358-openi] c2net prepare failed: %r" % (exc,), file=sys.stderr)
for key, value in (("C2_CODE", code), ("C2_DATA", data), ("C2_OUT", out)):
    print("%s=%s" % (key, shlex.quote(str(value))))
PYEOF
)" || C2_ENV=""
  eval "$C2_ENV"
else
  say "LP_DATA_ROOT=$LP_DATA_ROOT（本地模式：跳过 c2net）"
fi

ROOT="${LP_ROOT:-${C2_CODE:-/code}/lightprism}"
[ -d "$ROOT" ] || ROOT="${C2_CODE:-/code}"
[ -d "$ROOT" ] || ROOT="$(dirname "$(dirname "$0")")"
ROOT="$(cd "$ROOT" 2>/dev/null && pwd || echo "$ROOT")"
say "ROOT=$ROOT C2_DATA=$C2_DATA C2_OUT=$C2_OUT"
[ -d "$ROOT/src/lightprism" ] || { say "no lightprism src under $ROOT"; exit 2; }
cd "$ROOT" || exit 2
export PYTHONPATH="$ROOT/src"
export PYTHONIOENCODING=utf-8

# ---- 1.5) 设备自检（正式跑必须 CUDA；仅 LP_ALLOW_CPU=1 允许本地冒烟） ----
DEVICE="cuda"
AMP="auto"
if "$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available());raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
  say "device=cuda amp=auto"
elif [ "${LP_ALLOW_CPU:-0}" = "1" ]; then
  say "WARN: CUDA not available, LP_ALLOW_CPU=1 -> device=cpu amp=off（仅验流程，数字不可当 GPU 结论）"
  DEVICE="cpu"
  AMP="off"
else
  say "CUDA not available — 正式训练拒绝启动（确要验流程：LP_ALLOW_CPU=1）"
  exit 2
fi

WORK="${LP_WORK:-/tmp/t1358_work}"
OUT_ART="${LP_OUT_ART:-${C2_OUT:-$WORK/artifacts}}"
mkdir -p "$WORK/data" "$WORK/out" "$OUT_ART"
rm -f "$OUT_ART/model_SYN.pt" "$OUT_ART/guard_L0_480_n0.json" "$OUT_ART/train.log" "$OUT_ART/eval.log" "$OUT_ART/train_log.json"

DATA_ROOT="${LP_DATA_ROOT:-${C2_DATA:-/tmp/data}}"
say "data root: $DATA_ROOT"
if [ -n "${LP_DATA_ROOT:-}" ] && [ -f "$LP_DATA_ROOT/translation_tasks.jsonl" ]; then
  # 本地/C500 直跑：目录里已有 translation_tasks.jsonl 与 model_fp16_nop.pt
  DATA_DIR="$DATA_ROOT"
  RESUME="${LP_RESUME:-$DATA_ROOT/model_fp16_nop.pt}"
else
  # OpenI c2net 数据集：递归找 translation_tasks.jsonl.gz 与 model_fp16_nop_small 分片（-L 兼容软链）
  TGZ="$(find -L "$DATA_ROOT" -name 'translation_tasks.jsonl.gz' 2>/dev/null | head -1)"
  PARTS_DIR="$(find -L "$DATA_ROOT" -type d -name 'model_fp16_nop_small' 2>/dev/null | head -1)"
  [ -n "$TGZ" ] || { say "translation_tasks.jsonl.gz not found under $DATA_ROOT"; find -L "$DATA_ROOT" -maxdepth 3 2>/dev/null | head -30; exit 3; }
  say "TGZ=$TGZ PARTS_DIR=$PARTS_DIR"
  DATA_DIR="$WORK/data/short25"
  mkdir -p "$DATA_DIR"
  if [ ! -s "$DATA_DIR/translation_tasks.jsonl" ]; then
    gunzip -c "$TGZ" > "$DATA_DIR/translation_tasks.jsonl.tmp" && mv "$DATA_DIR/translation_tasks.jsonl.tmp" "$DATA_DIR/translation_tasks.jsonl" \
      || { say "gunzip failed"; rm -f "$DATA_DIR/translation_tasks.jsonl.tmp"; exit 3; }
  fi
  RESUME="${LP_RESUME:-$WORK/model_fp16_nop.pt}"
  if [ -z "${LP_RESUME:-}" ] && [ ! -s "$RESUME" ]; then
    [ -n "$PARTS_DIR" ] || { say "no model_fp16_nop_small dir under $DATA_ROOT"; exit 3; }
    "$PY" - "$PARTS_DIR" "$RESUME" <<'PYEOF' || { say "concat parts failed"; exit 3; }
import pathlib
import shutil
import sys

parts_dir = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
parts = sorted(p for p in parts_dir.glob("part*") if p.is_file())
if not parts:
    print("[t1358-openi] no part* files under %s" % parts_dir, flush=True)
    sys.exit(3)
print("[t1358-openi] concat %d parts: %s .. %s" % (len(parts), parts[0].name, parts[-1].name), flush=True)
tmp = out.with_name(out.name + ".tmp")
with tmp.open("wb") as w:
    for p in parts:
        with p.open("rb") as r:
            shutil.copyfileobj(r, w)
tmp.replace(out)
print("[t1358-openi] concat bytes=%d" % out.stat().st_size, flush=True)
PYEOF
  fi
fi

say "DATA_DIR=$DATA_DIR RESUME=$RESUME"
[ -s "$DATA_DIR/translation_tasks.jsonl" ] || { say "missing translation_tasks.jsonl in $DATA_DIR"; exit 3; }
say "data rows: $(wc -l < "$DATA_DIR/translation_tasks.jsonl")"
if [ ! -f "$DATA_DIR/decisions.jsonl" ]; then
  # OpenI 数据集只上传了 translation_tasks.jsonl.gz；SCNet S3 口径还带 241 条 decisions.jsonl（同 data/unified）
  DEC_SRC="$(find -L "$DATA_ROOT" -name 'decisions.jsonl' 2>/dev/null | head -1)"
  if [ -z "$DEC_SRC" ] && [ -f "$ROOT/data/unified/decisions.jsonl" ]; then
    DEC_SRC="$ROOT/data/unified/decisions.jsonl"
  fi
  if [ -n "$DEC_SRC" ]; then
    cp -f "$DEC_SRC" "$DATA_DIR/decisions.jsonl" || { say "copy decisions failed"; exit 3; }
    say "decisions.jsonl 从 $DEC_SRC 补齐（SCNet S3 同源）"
  else
    say "WARN: decisions.jsonl 缺失，训练数据将少 241 条决策样本（与 S3 口径不一致）"
  fi
fi
say "decisions rows: $(wc -l < "$DATA_DIR/decisions.jsonl" 2>/dev/null || echo 0)"
[ -s "$RESUME" ] || { say "MISSING resume ckpt $RESUME (需要 523MB base 权重，禁止从零训练)"; exit 3; }
say "resume ckpt bytes: $(stat -c%s "$RESUME")"

# ---- 2) 步数 / token 口径 ---------------------------------------------------
BASE_STEP="${LP_BASE_STEP:-3663}"
RUN_STEPS="${LP_RUN_STEPS:-306}"
STEPS="${LP_STEPS:-$((BASE_STEP + RUN_STEPS))}"
SEQ_LEN="${LP_SEQ:-1024}"
BATCH_SIZE="${LP_BATCH:-4}"
WORLD_SIZE=1
TARGET_TOKENS="${LP_TOKENS_PER_STEP:-65536}"
GRAD_ACCUM="${LP_GRAD_ACCUM:-$((TARGET_TOKENS / (SEQ_LEN * BATCH_SIZE * WORLD_SIZE)))}"
[ "$GRAD_ACCUM" -ge 1 ] || GRAD_ACCUM=1
ACTUAL_TOKENS=$((SEQ_LEN * BATCH_SIZE * GRAD_ACCUM * WORLD_SIZE))
if [ "$ACTUAL_TOKENS" -ne "$TARGET_TOKENS" ]; then
  say "WARN: tokens/step=$ACTUAL_TOKENS != target $TARGET_TOKENS（降 seq/batch 后口径已变，须记录）"
fi

# 预检 checkpoint：必须含 model / model_config / tokenizer_layout，且 step 与续训起点一致；
# 没有 optim 键是正常的（fp16 去优化器版），train_demo.load_checkpoint 会跳过优化器状态。
if [ "${LP_SKIP_CKPT_CHECK:-0}" != "1" ]; then
  "$PY" - "$RESUME" "$BASE_STEP" <<'PYEOF' || { say "resume checkpoint preflight failed"; exit 3; }
import sys

import torch

path, expected = sys.argv[1], int(sys.argv[2])
blob = torch.load(path, map_location="cpu", weights_only=False)
if not isinstance(blob, dict):
    print("[t1358-preflight] FAIL: checkpoint 不是 dict: %r" % type(blob), flush=True)
    sys.exit(3)
state = blob.get("model") or blob.get("state_dict") or {}
step = int(blob.get("step") or 0)
dtypes = sorted({str(v.dtype) for v in state.values() if hasattr(v, "dtype")}) if isinstance(state, dict) else []
print("[t1358-preflight] keys=%s step=%d optim=%s tensors=%d dtypes=%s"
      % (sorted(blob.keys()), step, bool(blob.get("optim")),
         len(state) if isinstance(state, dict) else 0, dtypes), flush=True)
missing = [k for k in ("model", "model_config", "tokenizer_layout") if k not in blob]
if missing or not state:
    print("[t1358-preflight] FAIL: 缺关键字段 %s" % (missing or ["model(empty)"]), flush=True)
    sys.exit(3)
if step != expected:
    print("[t1358-preflight] FAIL: checkpoint step=%d != expected %d（必须从 base 续训 306 步，否则口径不可比）"
          % (step, expected), flush=True)
    sys.exit(3)
print("[t1358-preflight] OK (fp16 base / 无 optim 可接受)", flush=True)
PYEOF
else
  say "WARN: LP_SKIP_CKPT_CHECK=1，跳过 checkpoint 预检"
fi

# ---- 3) 训练：续训 306 步（累计 steps=3969），单卡 grad_accum=16 补回 20M token 口径 ----
CONFIG="${LP_CONFIG:-configs/300m.json}"
OUT_DIR="$WORK/out/SYN"
mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR/model.pt"

upload_artifacts() {
  mkdir -p "$OUT_ART" || true
  for f in "$WORK/out/train.log" "$WORK/out/eval.log" "$WORK/out/guard_L0_480_n0.json" "$OUT_DIR/train_log.json"; do
    [ -f "$f" ] && cp -f "$f" "$OUT_ART/" 2>/dev/null || true
  done
  if [ -f "$OUT_DIR/model.pt" ]; then
    ln -f "$OUT_DIR/model.pt" "$OUT_ART/model_SYN.pt" 2>/dev/null || cp -f "$OUT_DIR/model.pt" "$OUT_ART/model_SYN.pt" 2>/dev/null || true
  fi
  if [ -z "${C2_OUT:-}" ]; then
    return 0
  fi
  "$PY" - <<'PYEOF' || true
try:
    from c2net.context import upload_output
    upload_output()
    print("[t1358-openi] upload_output ok")
except Exception as e:
    print("[t1358-openi] upload_output skip:", e)
PYEOF
}

say "train: config=$CONFIG steps=$STEPS (start=$BASE_STEP run=$RUN_STEPS) seq=$SEQ_LEN batch=$BATCH_SIZE grad_accum=$GRAD_ACCUM tokens/step=$ACTUAL_TOKENS device=$DEVICE amp=$AMP"
"$PY" -m lightprism.demo.train_demo \
  --config "$CONFIG" --steps "$STEPS" \
  --seq-len "$SEQ_LEN" --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" \
  --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" \
  --resume "$RESUME" \
  --prompt-style task --structure-weight 0.3 \
  --device "$DEVICE" --amp "$AMP" --activation-checkpointing \
  --lr 3e-4 --warmup 0 --seed 20261112 --log-every 25 --eval-every 0 \
  --keep-best 0 --keep-last 1 2>&1 | tee "$WORK/out/train.log"
TRAIN_RC=${PIPESTATUS[0]}
say "train rc=$TRAIN_RC"
if [ "$TRAIN_RC" -ne 0 ] || [ ! -f "$OUT_DIR/model.pt" ]; then
  say "TRAIN_FAIL rc=$TRAIN_RC"
  upload_artifacts 2>/dev/null || true
  exit 4
fi

# ---- 4) 30 题 L0 @480 评测（同 T-0715 驱动口径） ----------------------------
EVAL_LEVEL="${LP_EVAL_LEVEL:-L0}"
EVAL_LIMIT="${LP_EVAL_LIMIT:-30}"
EVAL_BUDGET="${LP_EVAL_BUDGET:-480}"
EVAL_OUT="$WORK/out/guard_L0_480_n0.json"
rm -f "$EVAL_OUT"
say "eval: level=$EVAL_LEVEL limit=$EVAL_LIMIT budget=$EVAL_BUDGET guard=0"
"$PY" -u - "$OUT_DIR/model.pt" "$ROOT/data/eval/ladder" "$EVAL_LEVEL" "$EVAL_LIMIT" "$EVAL_BUDGET" 2871 "$EVAL_OUT" <<'PYEOF' 2>&1 | tee "$WORK/out/eval.log"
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
if not tasks:
    raise SystemExit(f"no tasks for level={level}")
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
print(f"[写入] {out_path}", flush=True)
PYEOF
EVAL_RC=${PIPESTATUS[0]}
say "eval rc=$EVAL_RC"
[ -f "$EVAL_OUT" ] || say "EVAL_FAIL no guard json: $EVAL_OUT"

# ---- 5) 回传产物 ------------------------------------------------------------
upload_artifacts

FINAL_RC=$EVAL_RC
if [ "$EVAL_RC" -ne 0 ] || [ ! -f "$EVAL_OUT" ]; then
  FINAL_RC=5
fi
echo "T1358_OPENI_DONE eval_rc=$EVAL_RC"
exit "$FINAL_RC"
