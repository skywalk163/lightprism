#!/usr/bin/env bash
# T-1838：LightPrism PAIRCAUSAL_MASKDEC 306 步 C500 真训与全量评测（可重复执行入口）
#
# 严格按 T-1837 预注册（唯一变量：PAIRCAUSAL_MASKDEC —— 仅 4,500 条配对修复行的
# decision/validation token loss weight 置 0，共 27,000 个位置；其余与 T-1773/T-1819 完全一致）：
#   校验 → 训练（mixed_train.py，PAIRCAUSAL_MASKDEC=1，306 步 / 单变量 / 不叠加第二变量）→ 全量 G2 → 三面板 → 留出 500 edit-F1。
#
# 输出后缀 2027-01c，不覆盖旧 2027-01 / 2027-01b 产物；不放权重/大文件。
# 任何输入缺失 / sha 不匹配都直接退出非零，不启动训练、不伪造数字。
# 用法（C500）：bash scripts/run_paircausal_maskdec_c500.sh
set -uo pipefail

REPO="${LP_REPO:-/workspace/lp}"
WORK="${PAIRCAUSAL_MASKDEC_WORK:-/workspace/work/paircausal_maskdec}"
DATA_DIR="${PAIRCAUSAL_MASKDEC_DATA_DIR:-${PAIRCAUSAL_DATA_DIR:-/workspace/work/paircausal/data}}"
INIT_CKPT="${PAIRCAUSAL_MASKDEC_INIT:-${PAIRCAUSAL_INIT:-/workspace/work/MIX2_best.pt}}"
PY="${LP_PYTHON:-/opt/conda/bin/python}"
export LP_REPO="$REPO"
export PAIRCAUSAL_MASKDEC=1

MIX2_SHA="b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"
MIX2_ROWS=79311
PAIR_SHA="ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2"
PAIR_ROWS=4500
MERGED_ROWS=$((MIX2_ROWS + PAIR_ROWS))
DECISIONS_SHA="c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668"
INIT_SOURCE_SHA="f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
INIT_STEP=4900

blocked() { echo "PAIRCAUSAL_MASKDEC_BLOCKED: $*" >&2; exit 3; }

[ -d "$REPO" ] || blocked "repo missing: $REPO"
DATA="$DATA_DIR/translation_tasks.jsonl"
DEC="$DATA_DIR/decisions.jsonl"
[ -f "$DATA" ] || blocked "merged training data missing: $DATA (MIX2 79,311 rows sha $MIX2_SHA + 4,500 pairs)"
[ -f "$INIT_CKPT" ] || blocked "init checkpoint missing: $INIT_CKPT (weights-only slim MIX2_best.pt, file sha fcacc0cb…)"
[ -f "$REPO/scripts/pairfix_mask.py" ] || blocked "scripts/pairfix_mask.py missing (T-1838 mask module)"
[ "$PAIRCAUSAL_MASKDEC" = "1" ] || blocked "PAIRCAUSAL_MASKDEC must be 1 for this experiment"

# ---- 1) 数据校验：合并文件 = MIX2 79,311 行 + 仅追加 4,500 配对训练 -----------
ROWS=$(wc -l < "$DATA" | tr -d ' ')
[ "$ROWS" = "$MERGED_ROWS" ] || blocked "merged rows=$ROWS != $MERGED_ROWS"
HEAD_SHA=$(head -n "$MIX2_ROWS" "$DATA" | sha256sum | awk '{print $1}')
TAIL_SHA=$(tail -n "+$((MIX2_ROWS + 1))" "$DATA" | sha256sum | awk '{print $1}')
[ "$HEAD_SHA" = "$MIX2_SHA" ] || blocked "MIX2 前 79,311 行 sha=$HEAD_SHA != $MIX2_SHA"
[ "$TAIL_SHA" = "$PAIR_SHA" ] || blocked "追加 4,500 行 sha=$TAIL_SHA != $PAIR_SHA"
MERGED_SHA=$(sha256sum "$DATA" | awk '{print $1}')
if [ -f "$DEC" ]; then
  DSHA=$(sha256sum "$DEC" | awk '{print $1}')
  [ "$DSHA" = "$DECISIONS_SHA" ] || blocked "decisions.jsonl sha=$DSHA != $DECISIONS_SHA"
else
  blocked "decisions.jsonl missing in $DATA_DIR (sha $DECISIONS_SHA)"
fi

# ---- 2) init checkpoint provenance：slim 文件 sha + source_sha256 / step 4900 --
"$PY" - "$INIT_CKPT" "$INIT_SOURCE_SHA" "$INIT_STEP" <<'PYEOF' || blocked "init checkpoint provenance check failed"
import hashlib, sys, torch
p, src, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
blob = torch.load(p, map_location="cpu", weights_only=False)
meta = {}
for m in (blob, blob.get("meta") or {}):
    if isinstance(m, dict):
        for k in ("source_sha256", "step", "slim"):
            if m.get(k) is not None and k not in meta:
                meta[k] = m.get(k)
ok = (meta.get("source_sha256") == src and int(meta.get("step") or 0) == step
      and (meta.get("slim") is None or bool(meta.get("slim"))))
print(f"[paircausal] init file_sha={h} source_sha={meta.get('source_sha256')} step={meta.get('step')} slim={meta.get('slim')} ok={ok}")
sys.exit(0 if ok else 4)
PYEOF

echo "[paircausal] data ok: merged_rows=$MERGED_ROWS merged_sha=$MERGED_SHA"

# ---- 3) 训练：mixed_train.py（306 步；init 清空 best_val/best_step；超参写死预注册）---
# trainer 会从 data_dir 读 decisions.jsonl 额外追加 decision 样本；MIX2 原配方目录无 decisions，
# 为保持唯一变量，训练目录只暴露冻结的 translation_tasks.jsonl（decisions 仅用于校验/诊断）。
TRAIN_DATA_DIR="$WORK/train_data"
mkdir -p "$TRAIN_DATA_DIR"
ln -sfn "$DATA" "$TRAIN_DATA_DIR/translation_tasks.jsonl"
rm -f "$TRAIN_DATA_DIR/decisions.jsonl"
"$PY" "$REPO/scripts/mixed_train.py" \
  --name PAIRCAUSAL_MASKDEC --task T-1838 \
  --data-dir "$TRAIN_DATA_DIR" --data-sha "$MERGED_SHA" --data-rows "$MERGED_ROWS" \
  --steps 306 --additional-steps --lr 3e-4 --base-step "$INIT_STEP" --init "$INIT_CKPT" --eval-every 25 \
  || blocked "mixed_train.py failed"
OUTDIR="${PAIRCAUSAL_MASKDEC_OUTDIR:-$REPO/exp_work/out/PAIRCAUSAL_MASKDEC}"

# ---- 4) 全量 G2（L0 60 + L1 60；贪心 480 / constrain_structure / max_same_token_run=0）---
"$PY" - "$REPO" "$OUTDIR/best.pt" "$REPO/reports/t1358_paircausal_maskdec_g2_eval_2027-01c.json" <<'PYEOF' || blocked "G2 eval failed"
import hashlib, json, sys, time
from pathlib import Path
repo = Path(sys.argv[1]); ckpt = Path(sys.argv[2]); out = Path(sys.argv[3])
sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(repo / "scripts"))
from lightprism.demo.infer_demo import load_demo_generator, extract_code
from lightprism.demo.eval_ladder import InProcChecker, _norm_stdout, load_tasks
light_root = Path("/workspace/light_root")
checker = InProcChecker(light_root, timeout=10.0)
if not checker.available():
    raise SystemExit("checker unavailable")
tasks = [t for t in load_tasks(repo / "data/eval/ladder") if t["level"] in ("L0", "L1")]
gen = load_demo_generator(str(ckpt), max_new_tokens=480, device="cuda",
                          constrain_structure=True, max_same_token_run=0)
rows = {"L0": [], "L1": []}
t0 = time.time()
for i, task in enumerate(tasks, 1):
    o = gen.generate(task["prompt"], max_new_tokens=480)
    text = o.get("text") or ""; ids = o.get("ids") or []
    code = extract_code(text); ok = bool(o.get("structure_ok")) and not bool(o.get("truncated"))
    chk = checker.check(code) if code else {"check_pass": False, "stdout": None, "error": "empty_code"}
    cp = bool(chk.get("check_pass"))
    sem = bool(cp and _norm_stdout(chk.get("stdout")) == _norm_stdout(task.get("expect")))
    rows[task["level"]].append({"id": task["id"], "level": task["level"], "category": task.get("category", ""),
        "structure_ok": bool(o.get("structure_ok")), "truncated": bool(o.get("truncated")),
        "counts_toward": ok, "empty_code": not bool(code), "tokens": len(ids), "text": text, "code": code,
        "check_pass": cp, "check_stdout": chk.get("stdout"), "expect": task.get("expect"),
        "semantic_ok": sem, "reference": task.get("reference")})
    if i % 20 == 0:
        print(f"  [G2] {i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
L0 = rows["L0"]; L1 = rows["L1"]
doc = {"schema_version": 1, "task": "T-1838", "name": "PAIRCAUSAL_MASKDEC",
       "model": {"ckpt": str(ckpt), "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()},
       "eval_config": {"budget": 480, "decoding": "greedy",
       "constrain_structure": True, "max_same_token_run": 0},
       "summary": {"L0": {"n": len(L0), "counts_toward": sum(1 for r in L0 if r["counts_toward"]),
                          "truncated": sum(1 for r in L0 if r["truncated"]), "empty_code": sum(1 for r in L0 if r["empty_code"])},
                   "L1": {"n": len(L1), "counts_toward": sum(1 for r in L1 if r["counts_toward"]),
                          "check_pass": sum(1 for r in L1 if r["check_pass"]), "semantic_ok": sum(1 for r in L1 if r["semantic_ok"]),
                          "truncated": sum(1 for r in L1 if r["truncated"])}},
       "L0_rows": L0, "L1_rows": L1, "elapsed_s": round(time.time() - t0, 1)}
L0c = doc["summary"]["L0"]["counts_toward"]; L1s = doc["summary"]["L1"]["semantic_ok"]
doc["g2"] = {"L0_min": 51, "L1_min": 15, "L0_pass": L0c >= 51, "L1_pass": L1s >= 15, "pass": L0c >= 51 and L1s >= 15}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
print("G2", doc["summary"], doc["g2"], flush=True)
PYEOF

# ---- 5) PAIRCAUSAL_MASKDEC best 三面板（真机加载新 checkpoint，不修改 run_diag_c500 的 MIX2 provenance 校验）----
"$PY" - "$REPO" "$OUTDIR/best.pt" "$WORK" <<'PYEOF' || blocked "diag on PAIRCAUSAL_MASKDEC best failed"
import hashlib, json, sys, time
from pathlib import Path
repo = Path(sys.argv[1]); ckpt = Path(sys.argv[2]); work = Path(sys.argv[3])
sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(repo / "scripts"))
import run_diag_c500 as dc
import diag_l1_breakdown as dg
ck_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
t0 = time.time()
gen = dc._load_generator(str(ckpt), max_new_tokens=480, device="cuda")
model = gen.core.model; max_seq = int(model.cfg.max_seq)

decs = [json.loads(l) for l in (repo / "data/runtime/decisions_probe_balanced.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
dec_preds, dec_skipped = dc.predict_decisions(gen, decs, device="cuda", max_seq=max_seq)
p1a = dg.compute_panel1a(dec_preds); p1a["status"] = "measured"; p1a["n_skipped"] = len(dec_skipped)

tasks = json.loads((repo / "data/eval/ladder/L1.json").read_text(encoding="utf-8"))
checker = dc._load_light_checker("/workspace/light_root")
probe_rows = dc.run_probe_eval(gen, tasks, checker=checker, max_new_tokens=480, probe_n=30)
gen_rows = [{"id": r.get("id"), "generated_text": r.get("text", ""), "total_tokens": r.get("tokens"), "level": "L1"} for r in probe_rows]
p1b = dg.compute_panel1b(gen_rows); p1b["status"] = "measured"
val_rows = [{"id": r.get("id"), "text": r.get("text", ""), "semantic_ok": r.get("semantic_ok"),
             "check_pass": r.get("check_pass"), "probs": r.get("probs")} for r in probe_rows]
p2 = dg.compute_panel2(val_rows); p2["status"] = "measured"

smoke = [json.loads(l) for l in (repo / "data/eval/repair_pairs_smoke.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
smoke_preds = dc.run_repair_smoke(gen, smoke, max_new_tokens=480)
p3 = dg.compute_panel3(smoke_preds); p3["status"] = "measured"

doc = {"schema_version": 1, "task": "T-1838", "name": "PAIRCAUSAL_MASKDEC",
       "checkpoint": {"path": str(ckpt), "file_sha256": ck_sha},
       "elapsed_s": round(time.time() - t0, 1),
       "panels": {"1a_decision_teacher_forced": p1a, "1b_decision_free_generation": p1b,
                  "2_validation_calibration": p2, "3_repair_edit_f1": p3}}
(work / "diag_paircausal_maskdec_2027-01c.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("DIAG", json.dumps({"p1a_acc": p1a.get("accuracy_micro"), "p1b_density": p1b.get("decision_density_pooled"),
                          "p2_ece": p2.get("ece"), "p3_micro_f1": p3.get("micro_f1")}, ensure_ascii=False), flush=True)
PYEOF

# ---- 6) 留出 500 条 eval_pairs：PAIRCAUSAL_MASKDEC best vs MIX2 slim 基线的 edit-level F1 ----
"$PY" - "$REPO" "$OUTDIR/best.pt" "$INIT_CKPT" "$WORK" <<'PYEOF' || blocked "heldout 500 eval failed"
import hashlib, json, sys, time
from pathlib import Path
repo = Path(sys.argv[1]); pc_ckpt = Path(sys.argv[2]); base_ckpt = Path(sys.argv[3]); work = Path(sys.argv[4])
sys.path.insert(0, str(repo / "src")); sys.path.insert(0, str(repo / "scripts"))
import run_diag_c500 as dc
import diag_l1_breakdown as dg
pairs_path = work / "eval_pairs.jsonl"
pairs = [json.loads(l) for l in pairs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(pairs) == 500, len(pairs)

def eval_one(tag, ckpt):
    t0 = time.time()
    gen = dc._load_generator(str(ckpt), max_new_tokens=480, device="cuda")
    preds = dc.run_repair_smoke(gen, pairs, max_new_tokens=480)
    p3 = dg.compute_panel3(preds); p3["status"] = "measured"
    print(f"  [heldout] {tag} done {time.time()-t0:.0f}s micro_f1={p3.get('micro_f1')}", flush=True)
    return {"tag": tag, "checkpoint": {"path": str(ckpt), "file_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()},
            "panel3": p3}

out = {"schema_version": 1, "task": "T-1838", "variant": "T-1839", "pairs_rows": len(pairs),
       "pairs_sha256": dc.sha256_file(pairs_path)}
out["paircausal"] = eval_one("PAIRCAUSAL_MASKDEC", pc_ckpt)
# T-1839：MIX2 基线沿用 T-1819 已实测的留出 500 结果（同一 eval_pairs sha / 同一 slim checkpoint sha / 同一协议），避免重复计费
base_summary = json.loads((repo / "reports" / ("paircausal_summary_" "2027-01b" ".json")).read_text(encoding="utf-8"))
pe = base_summary["paired_eval"]
base_sha = hashlib.sha256(base_ckpt.read_bytes()).hexdigest()
assert pe["n"] == 500 and pe["mix2_checkpoint_sha256"] == base_sha, "MIX2 baseline provenance mismatch"
out["mix2_baseline"] = {
    "tag": "MIX2",
    "checkpoint": {"path": str(base_ckpt), "file_sha256": base_sha},
    "reused_from": "T-1819 reports/paircausal_summary_2027-01b (same eval_pairs sha 15f8f877… and same slim MIX2 checkpoint sha fcacc0cb…)",
    "panel3": {"status": "measured", "n": 500,
               "micro_precision": pe["mix2_baseline_micro_precision"],
               "micro_recall": pe["mix2_baseline_micro_recall"],
               "micro_f1": pe["mix2_baseline_edit_f1_micro"],
               "macro_f1": pe["mix2_baseline_edit_f1_macro"]},
}
(work / "heldout_500_2027-01c.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("HELDOUT", json.dumps({"paircausal_f1": out["paircausal"]["panel3"].get("micro_f1"),
                             "mix2_f1": out["mix2_baseline"]["panel3"].get("micro_f1")}, ensure_ascii=False), flush=True)
PYEOF

echo "[paircausal_maskdec] DONE outdir=$OUTDIR"
