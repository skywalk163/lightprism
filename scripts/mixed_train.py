#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Target-only / focused training driver on C500 (same fixed hyperparams as T-1358)."""
import argparse, datetime, hashlib, json, os, subprocess, sys, time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import pairfix_mask as _pairfix_mask

REPO = Path(os.environ.get("LP_REPO", "/workspace/lp"))
MASKDEC_ENABLED = _pairfix_mask.maskdec_enabled()
DECW_ENABLED = _pairfix_mask.decw_enabled()
if MASKDEC_ENABLED and DECW_ENABLED:
    raise SystemExit(
        "PAIRCAUSAL_MASKDEC and PAIRCAUSAL_DECW=0.25 are mutually exclusive; enable at most one")
DECW_WEIGHT = _pairfix_mask.DECW_TARGET_WEIGHT
DECW_EXPECTED = {
    "pair_rows_seen": 4500,
    "masked_decision_tokens": 18000,
    "masked_validation_tokens": 9000,
    "weighted_total": 27000,
    "weight": 0.25,
}
MASKDEC_EXPECTED = {
    "pair_rows_seen": 4500,
    "masked_decision_tokens": 18000,
    "masked_validation_tokens": 9000,
    "masked_total": 27000,
}
MASKDEC_SHIM_TEMPLATE = '''
# ---- T-1838 PAIRCAUSAL_MASKDEC runtime shim (enabled only when PAIRCAUSAL_MASKDEC=1) ----
import atexit as _maskdec_atexit
_MASKDEC_SCRIPTS = __SCRIPTS_DIR__
if _MASKDEC_SCRIPTS not in sys.path:
    sys.path.insert(0, _MASKDEC_SCRIPTS)
import pairfix_mask as _pairfix_mask
_MASKDEC_STATS_PATH = __STATS_PATH__
_MASKDEC_STATS = {
    "enabled": True,
    "pair_rows_seen": 0,
    "masked_decision_tokens": 0,
    "masked_validation_tokens": 0,
    "masked_total": 0,
    "masked_rows": 0,
    "texts_seen": 0,
    "rule": "is_pair_repair_sequence",
}
_orig_encode_with_weights = td.encode_with_weights


def encode_with_weights(vocab, text, control_weight=0.35,
                        literal_loss_weight=1.0, copy_loss_weight=1.0):
    ids, weights = _orig_encode_with_weights(
        vocab, text, control_weight,
        literal_loss_weight=literal_loss_weight,
        copy_loss_weight=copy_loss_weight)
    _MASKDEC_STATS["texts_seen"] += 1
    if not _pairfix_mask.is_pair_repair_sequence(text):
        return ids, weights
    _MASKDEC_STATS["pair_rows_seen"] += 1
    new_weights, counts = _pairfix_mask.apply_maskdec_weights(vocab, ids, weights)
    dec = int(counts.get("decision", 0))
    val = int(counts.get("validation", 0))
    if dec or val:
        _MASKDEC_STATS["masked_decision_tokens"] += dec
        _MASKDEC_STATS["masked_validation_tokens"] += val
        _MASKDEC_STATS["masked_total"] += int(counts.get("total", dec + val))
        _MASKDEC_STATS["masked_rows"] += 1
        return ids, new_weights
    return ids, weights


td.encode_with_weights = encode_with_weights


def _maskdec_dump_stats():
    Path(_MASKDEC_STATS_PATH).write_text(
        json.dumps(_MASKDEC_STATS, ensure_ascii=False, indent=1), encoding="utf-8")


_maskdec_atexit.register(_maskdec_dump_stats)
# ---- end T-1838 PAIRCAUSAL_MASKDEC ----
'''

DECW_SHIM_TEMPLATE = '''
# ---- T-1888 PAIRCAUSAL_DECW runtime shim (enabled only when PAIRCAUSAL_DECW=0.25) ----
import atexit as _decw_atexit
_DECW_SCRIPTS = __SCRIPTS_DIR__
if _DECW_SCRIPTS not in sys.path:
    sys.path.insert(0, _DECW_SCRIPTS)
import pairfix_mask as _pairfix_mask
_DECW_STATS_PATH = __STATS_PATH__
_DECW_WEIGHT = __WEIGHT__
_DECW_STATS = {
    "enabled": True,
    "weight": _DECW_WEIGHT,
    "pair_rows_seen": 0,
    "masked_decision_tokens": 0,
    "masked_validation_tokens": 0,
    "weighted_total": 0,
    "rows": 0,
    "texts_seen": 0,
    "rule": "is_pair_repair_sequence",
}
_orig_encode_with_weights = td.encode_with_weights


def encode_with_weights(vocab, text, control_weight=0.35,
                        literal_loss_weight=1.0, copy_loss_weight=1.0):
    ids, weights = _orig_encode_with_weights(
        vocab, text, control_weight,
        literal_loss_weight=literal_loss_weight,
        copy_loss_weight=copy_loss_weight)
    _DECW_STATS["texts_seen"] += 1
    if not _pairfix_mask.is_pair_repair_sequence(text):
        return ids, weights
    _DECW_STATS["pair_rows_seen"] += 1
    new_weights, counts = _pairfix_mask.apply_decw_weights(vocab, ids, weights)
    dec = int(counts.get("masked_decision_tokens", 0))
    val = int(counts.get("masked_validation_tokens", 0))
    tot = int(counts.get("weighted_total", dec + val))
    if dec or val:
        _DECW_STATS["masked_decision_tokens"] += dec
        _DECW_STATS["masked_validation_tokens"] += val
        _DECW_STATS["weighted_total"] += tot
        _DECW_STATS["rows"] += 1
        return ids, new_weights
    return ids, weights


td.encode_with_weights = encode_with_weights


def _decw_dump_stats():
    Path(_DECW_STATS_PATH).write_text(
        json.dumps(_DECW_STATS, ensure_ascii=False, indent=1), encoding="utf-8")


_decw_atexit.register(_decw_dump_stats)
# ---- end T-1888 PAIRCAUSAL_DECW ----
'''
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True, help="experiment short name, e.g. C3TONLY")
ap.add_argument("--task", required=True)
ap.add_argument("--data-dir", required=True)
ap.add_argument("--data-sha", required=True)
ap.add_argument("--data-rows", type=int, required=True)
ap.add_argument("--steps", type=int, default=3969)
ap.add_argument("--lr", default="3e-4")
ap.add_argument("--extra", default="")
ap.add_argument("--init", default="")
ap.add_argument("--base-step", type=int, default=3663)
ap.add_argument("--eval-every", type=int, default=25)
ap.add_argument("--additional-steps", action="store_true",
                help="treat --steps as additional steps on top of --base-step (trainer --steps is total target)")
args = ap.parse_args()
TRAIN_STEPS = int(args.steps) + int(args.base_step) if args.additional_steps else int(args.steps)

WORK = REPO / "exp_work"
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / f"{args.name}_train.log"
META = OUT / f"{args.name}_train_meta.json"
DONE = OUT / f"{args.name}_train_done.json"
DATA_DIR = Path(args.data_dir)
DATA = DATA_DIR / "translation_tasks.jsonl"
DECISIONS = DATA_DIR / "decisions.jsonl"
RESUME = Path(args.init) if args.init else REPO / "t1358_data/model_fp16_nop.pt"
OUTDIR = OUT / args.name
OUTDIR.mkdir(parents=True, exist_ok=True)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

print(f"[{args.name}-train] start", now(), flush=True)
data_sha = sha(DATA)
ckpt_sha = sha(RESUME)
decisions_sha = sha(DECISIONS) if DECISIONS.is_file() else None
print("[focus] data_sha", data_sha, "ckpt_sha", ckpt_sha, "decisions_sha", decisions_sha, flush=True)
assert data_sha == args.data_sha, f"data sha mismatch {data_sha}"
if not args.init:
    assert ckpt_sha == "c5ec3971bba8981716944e17aafaf27e688e07de125ac77c98ecff819cda055c", "ckpt sha mismatch"
if decisions_sha is not None:
    assert decisions_sha == "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668", "decisions sha mismatch"
import torch
blob = torch.load(RESUME, map_location="cpu", weights_only=False)
step = int(blob.get("step") or 0)
assert step == args.base_step, f"base step {step} != {args.base_step}"
TRAIN_INIT = RESUME
if args.init:
    # 换验证集/数据继续训练时，清掉继承的 best_val/best_step，否则新 val 永远打不破旧 best，best.pt 不落盘
    blob["best_val"] = None
    blob["best_step"] = 0
    TRAIN_INIT = OUT / f"{args.name}_init_reset.pt"
    torch.save(blob, TRAIN_INIT)
    print(f"[{args.name}-train] sanitized init -> {TRAIN_INIT} (best_val/best_step cleared)", flush=True)
del blob
data_rows = sum(1 for _ in open(DATA, encoding="utf-8"))
assert data_rows == args.data_rows, f"data rows {data_rows} != {args.data_rows}"
dec_rows = sum(1 for _ in open(DECISIONS, encoding="utf-8")) if DECISIONS.is_file() else 0
trainer_path = REPO / "src/lightprism/demo/train_demo.py"
trainer_sha = sha(trainer_path)
meta = {
    "task": args.task, "name": args.name, "start_iso": now(), "start_epoch": time.time(),
    "data_sha256": data_sha, "ckpt_sha256": ckpt_sha, "base_step": step,
    "steps": TRAIN_STEPS, "steps_requested": int(args.steps), "additional_steps": bool(args.additional_steps),
    "decisions_sha256": decisions_sha, "data_rows": data_rows, "decisions_rows": dec_rows, "eval_every": args.eval_every,
    "trainer_sha256": trainer_sha, "literal_loss_weight": 1.0, "copy_loss_weight": 1.0,
    "loss_mask": False, "data_path": str(DATA), "data_dir": str(DATA_DIR),
    "resume": str(TRAIN_INIT), "out_dir": str(OUTDIR),
    "pairfix_maskdec": {
        "enabled": bool(MASKDEC_ENABLED),
        "env": "PAIRCAUSAL_MASKDEC",
        "value": os.environ.get("PAIRCAUSAL_MASKDEC", "0"),
        "module": "scripts/pairfix_mask.py",
        "rule": "is_pair_repair_sequence(text): text.count('</CODE>') >= 2 and '<D:' in text",
        "mask_kinds": ["decision", "validation"],
        "stats_path": str(OUTDIR / "pairfix_maskdec_stats.json"),
        "expected": dict(MASKDEC_EXPECTED),
    },
    "pairfix_decw": {
        "enabled": bool(DECW_ENABLED),
        "env": _pairfix_mask.DECW_ENV,
        "value": os.environ.get("PAIRCAUSAL_DECW", ""),
        "module": "scripts/pairfix_mask.py",
        "weight": DECW_WEIGHT,
        "rule": "is_pair_repair_sequence(text): text.count('</CODE>') >= 2 and '<D:' in text",
        "weighted_kinds": ["decision", "validation"],
        "others_weight": 1.0,
        "stats_path": str(OUTDIR / "pairfix_decw_stats.json"),
        "expected": dict(DECW_EXPECTED),
    },
}
SHIM = OUTDIR / "_paircausal_entry.py"
SHIM_TEMPLATE = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1819: train the frozen MIX2+4,500 pair recipe without changing train_demo.py.

* 4,500 pair rows carry their validated multi-<CODE>/<V> `sequence_marked`; train them
  verbatim instead of calling the single-block render_translation_sequence() on them.
* Keep MIX2's original last-32 held-out rows at the tail of rendered translation samples,
  because the trainer falls back to weighted[-32:] as validation when no corpus is split.
"""
import json, sys
from pathlib import Path
import lightprism.demo.train_demo as td

_orig = td.render_translation_samples

def render_translation_samples(data_dir=None, *, prompt_style="format"):
    path = Path(data_dir) / "translation_tasks.jsonl" if data_dir else None
    if path is None or not path.is_file():
        return _orig(data_dir, prompt_style=prompt_style)
    non_pair, pairs = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("pre_code") is not None and rec.get("gold_post_code") is not None:
            seq = str(rec.get("sequence_marked") or "").strip()
            if not seq:
                raise RuntimeError("pair row missing sequence_marked: %s" % rec.get("sample_id"))
            pairs.append(("pair", seq))
        else:
            seq = td.render_translation_sequence(rec, prompt_style=prompt_style)
            non_pair.append((str(rec.get("kind") or "pair"), seq))
    if len(pairs) != 4500 or len(non_pair) != 79311:
        raise RuntimeError("unexpected frozen row counts pair=%d non_pair=%d" % (len(pairs), len(non_pair)))
    return non_pair[:-32] + pairs + non_pair[-32:]

td.render_translation_samples = render_translation_samples

# T-1775 给 Block.forward 加了 block_selector 关键字，但 train.py 的激活重算包装 _fwd
# 只接受 (x, cos, sin)（T-1819 不在 paths 内无法改 src）。这里在运行期把包装器改为
# 接受并透传 block_selector，保持 --activation-checkpointing 语义不变。
def _ac_compat(model, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    ckpt = getattr(getattr(torch_module, "utils", None), "checkpoint", None)
    if ckpt is None:
        return 0
    n = 0
    for block in getattr(model, "blocks", []):
        orig = block.forward
        def _fwd(x, cos, sin, block_selector=None, _orig=orig):
            return ckpt.checkpoint(
                lambda _x, _c, _s: _orig(_x, _c, _s, block_selector=block_selector),
                x, cos, sin, use_reentrant=False)
        block.forward = _fwd
        n += 1
    return n

td.enable_activation_checkpointing = _ac_compat
__MASKDEC_SHIM__
sys.argv[0] = "lightprism.demo.train_demo"
raise SystemExit(td.main())
'''
if MASKDEC_ENABLED:
    _maskdec_block = (MASKDEC_SHIM_TEMPLATE
                      .replace("__SCRIPTS_DIR__", repr(str(SCRIPTS_DIR)))
                      .replace("__STATS_PATH__", repr(str(OUTDIR / "pairfix_maskdec_stats.json"))))
elif DECW_ENABLED:
    _maskdec_block = (DECW_SHIM_TEMPLATE
                      .replace("__SCRIPTS_DIR__", repr(str(SCRIPTS_DIR)))
                      .replace("__STATS_PATH__", repr(str(OUTDIR / "pairfix_decw_stats.json")))
                      .replace("__WEIGHT__", repr(DECW_WEIGHT)))
else:
    _maskdec_block = ""
SHIM.write_text(SHIM_TEMPLATE.replace("__MASKDEC_SHIM__", _maskdec_block), encoding="utf-8")
meta["train_entry"] = str(SHIM)
meta["pair_rows_trained_via"] = "sequence_marked"
meta["val_tail_rows_preserved"] = 32

cmd = ["/opt/conda/bin/python", str(SHIM),
       "--config", "configs/300m.json", "--steps", str(TRAIN_STEPS),
       "--seq-len", "1024", "--batch-size", "4", "--grad-accum", "16",
       "--data-dir", str(DATA_DIR), "--out-dir", str(OUTDIR),
       "--resume", str(TRAIN_INIT), "--prompt-style", "task", "--structure-weight", "0.3",
       "--no-loss-mask", "--literal-loss-weight", "1.0", "--copy-loss-weight", "1.0",
       "--device", "cuda", "--amp", "auto", "--activation-checkpointing",
       "--lr", str(args.lr), "--warmup", "0", "--seed", "20261112",
       "--log-every", "25", "--eval-every", str(args.eval_every), "--keep-best", "1", "--keep-last", "1"]
if args.extra:
    cmd += args.extra.split()
meta["command"] = cmd
META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
env = dict(os.environ); env["PYTHONPATH"] = str(REPO / "src"); env["PYTHONIOENCODING"] = "utf-8"
print(f"[{args.name}-train] launching:", " ".join(cmd), flush=True)
with open(LOG, "w", encoding="utf-8", buffering=1) as lf:
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"[{args.name}-train] child pid", p.pid, flush=True)
    rc = p.wait()
maskdec_status = dict(meta["pairfix_maskdec"])
maskdec_status["applied"] = bool(MASKDEC_ENABLED)
if MASKDEC_ENABLED:
    stats_path = Path(maskdec_status["stats_path"])
    stats = None
    if stats_path.is_file():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            stats = {"stats_error": str(exc)}
    if isinstance(stats, dict):
        maskdec_status.update(stats)
        maskdec_status["expected_ok"] = bool(
            all(stats.get(k) == v for k, v in MASKDEC_EXPECTED.items()))
    else:
        maskdec_status["expected_ok"] = False
        maskdec_status["stats"] = None
    if not maskdec_status["expected_ok"] and rc == 0:
        rc = 5
else:
    maskdec_status["expected_ok"] = None
    maskdec_status["note"] = "PAIRCAUSAL_MASKDEC != 1 (default): no token weights modified"
meta["pairfix_maskdec"] = maskdec_status
decw_status = dict(meta["pairfix_decw"])
decw_status["applied"] = bool(DECW_ENABLED)
if DECW_ENABLED:
    stats_path = Path(decw_status["stats_path"])
    stats = None
    if stats_path.is_file():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            stats = {"stats_error": str(exc)}
    if isinstance(stats, dict):
        decw_status.update(stats)
        decw_status["expected_ok"] = bool(
            stats.get("enabled") is True
            and all(stats.get(k) == v for k, v in DECW_EXPECTED.items()))
    else:
        decw_status["expected_ok"] = False
        decw_status["stats"] = None
    if not decw_status["expected_ok"] and rc == 0:
        rc = 5
else:
    decw_status["expected_ok"] = None
    decw_status["note"] = "PAIRCAUSAL_DECW != 0.25 (default): no token weights modified"
meta["pairfix_decw"] = decw_status
META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
with open(LOG, "a", encoding="utf-8") as lf:
    lf.write("[PAIRCAUSAL_MASKDEC] " + json.dumps(maskdec_status, ensure_ascii=False) + "\n")
    lf.write("[PAIRCAUSAL_DECW] " + json.dumps(decw_status, ensure_ascii=False) + "\n")
end = time.time()
done = {"rc": rc, "end_iso": now(), "end_epoch": end, "elapsed_s": round(end - meta["start_epoch"], 1),
        "model_path": str(OUTDIR / "model.pt"), "model_exists": (OUTDIR / "model.pt").is_file(),
        "model_sha256": sha(OUTDIR / "model.pt") if (OUTDIR / "model.pt").is_file() else None,
        "best_path": str(OUTDIR / "best.pt"), "best_exists": (OUTDIR / "best.pt").is_file(),
        "best_sha256": sha(OUTDIR / "best.pt") if (OUTDIR / "best.pt").is_file() else None,
        "train_log_json": str(OUTDIR / "train_log.json"),
        "train_log_json_exists": (OUTDIR / "train_log.json").is_file()}
DONE.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"[{args.name}-train] DONE", json.dumps(done, ensure_ascii=False), flush=True)
