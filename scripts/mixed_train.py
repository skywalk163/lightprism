#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Target-only / focused training driver on C500 (same fixed hyperparams as T-1358)."""
import argparse, datetime, hashlib, json, os, subprocess, time
from pathlib import Path

REPO = Path("/home/lightprism")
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
args = ap.parse_args()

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
    "decisions_sha256": decisions_sha, "data_rows": data_rows, "decisions_rows": dec_rows, "eval_every": args.eval_every,
    "trainer_sha256": trainer_sha, "literal_loss_weight": 1.0, "copy_loss_weight": 1.0,
    "loss_mask": False, "data_path": str(DATA), "data_dir": str(DATA_DIR),
    "resume": str(TRAIN_INIT), "out_dir": str(OUTDIR),
}
cmd = ["/opt/conda/bin/python", "-m", "lightprism.demo.train_demo",
       "--config", "configs/300m.json", "--steps", str(args.steps),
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
