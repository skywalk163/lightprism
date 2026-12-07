"""T-0630 第一步：量化 ``</CODE>`` 到底有多少真正进了 loss。

做法不是「照着读代码估」，而是**复用训练器本身的数据装配**：
把 ``DemoTrainer.train`` / ``save`` 换成桩，让 ``train_demo.main()`` 只跑到
``prepare_data()`` 就返回，然后直接数 ``train_blocks`` / ``train_weights``
（也就是真正喂给 loss 的那两个张量）。

统计口径：
- ``raw_close``   渲染后（未乘重复）的 ``</CODE>`` 出现次数
- ``exp_close``   乘上各类样本重复次数后的期望次数
- ``block_close`` 真正落在打包块里的次数（= 可能进 loss 的上限）
- ``sup_close``   其中权重 > 0 的次数（= 真正进 loss 的次数）
- ``w_share``     ``</CODE>`` 的权重和 / 全部监督权重和

用法：
  python scripts/measure_close_supervision.py <data_dir> <out.json> [prompt_style]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lightprism.demo import train_demo as td  # noqa: E402

CLOSE = "</CODE>"
OPEN = "<CODE>"
VERDICT_PREFIX = "<V:"


def _count_kind(tr) -> dict:
    v = tr.vocab
    close_id = v.encode(CLOSE)[0]
    open_id = v.encode(OPEN)[0]
    verdict_ids = set()
    for tok in ("</CODE>", "<V:PASS>", "<V:FAIL>"):
        try:
            verdict_ids.add(v.encode(tok)[0])
        except Exception:  # noqa: BLE001
            pass

    total_w = 0.0
    n_sup = 0
    close_n = close_w = 0
    open_n = open_w = 0
    close_zero = 0
    low_w: dict[int, int] = {}
    for block, weights in zip(tr.train_blocks, tr.train_weights):
        # 注意错位：loss 权重是按 target 排的，而 target[j] = input[j+1]，
        # 所以 input 第 j 个 token 的权重在 weights[j-1]（j=0 跨块，忽略）。
        for j, tid in enumerate(block):
            total_w += weights[j]
            if weights[j] > 0:
                n_sup += 1
            if j == 0:
                continue
            w = weights[j - 1]
            if 0 < w < 1:
                low_w[tid] = low_w.get(tid, 0) + 1
            if tid == close_id:
                close_n += 1
                close_w += w
                if w <= 0:
                    close_zero += 1
            elif tid == open_id:
                open_n += 1
                open_w += w

    return {
        "close_id": int(close_id),
        "block_close": close_n,
        "sup_close": close_n - close_zero,
        "close_masked": close_zero,
        "close_weight": round(close_w, 3),
        "open_block": open_n,
        "open_weight": round(open_w, 3),
        "low_weight_tokens": {int(k): int(v) for k, v in
                              sorted(low_w.items(), key=lambda kv: -kv[1])[:6]},
        "supervised_tokens": n_sup,
        "total_weight": round(total_w, 3),
        "close_share_of_weight": round(close_w / total_w, 8) if total_w else 0.0,
        "open_share_of_weight": round(open_w / total_w, 8) if total_w else 0.0,
    }


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    data_dir = argv[0]
    out_json = argv[1] if len(argv) > 1 else ""
    style = argv[2] if len(argv) > 2 else "task"

    captured: dict = {}

    def fake_train(self):  # noqa: ANN001
        captured["trainer"] = self
        captured["meta"] = self.prepare_data()
        return {"stub": True}

    def fake_save(self):  # noqa: ANN001
        return Path("/dev/null")

    td.DemoTrainer.train = fake_train  # type: ignore[assignment]
    td.DemoTrainer.save = fake_save  # type: ignore[assignment]

    rc = td.main([
        "--config", str(ROOT / "configs" / "300m.json"),
        "--data-dir", data_dir,
        "--seq-len", "1024",
        "--batch-size", "4",
        "--grad-accum", "4",
        "--seed", "20261112",
        "--prompt-style", style,
        "--steps", "1",
        "--device", "cuda",
        "--amp", "auto",
        "--out-dir", str(ROOT / ".t0630_measure_out"),
        "--keep-best", "0",
        "--keep-last", "0",
        "--eval-every", "0",
    ])
    if rc != 0 or "trainer" not in captured:
        print(f"FAIL 数据装配没跑通 rc={rc}")
        return 1

    tr = captured["trainer"]
    meta = captured["meta"]

    # 渲染侧：拿到「本该有多少个 </CODE>」的期望值（按各类重复次数加权）
    samples = td.render_unified_samples(Path(data_dir), prompt_style=style)
    reps = tr._repeats()
    raw_close = sum(text.count(CLOSE) for _, text in samples)
    exp_close = 0
    per_kind: dict[str, dict] = {}
    for kind, text in samples:
        c = text.count(CLOSE)
        rep = int(reps.get(kind, 1))
        exp_close += c * rep
        slot = per_kind.setdefault(kind, {"samples": 0, "close": 0, "repeat": rep})
        slot["samples"] += 1
        slot["close"] += c * rep

    stat = _count_kind(tr)
    stat.update({
        "data_dir": str(data_dir),
        "prompt_style": style,
        "structure_weight": tr.cfg.structure_weight,
        "seq_len": tr.cfg.seq_len,
        "raw_samples": len(samples),
        "raw_close": raw_close,
        "expected_close": exp_close,
        "per_kind": per_kind,
        "train_blocks": len(tr.train_blocks),
        "train_tokens": meta.get("train_tokens"),
        "sample_tokens": meta.get("sample_tokens"),
        "corpus_tokens": meta.get("corpus_tokens"),
        "masked_prompt_tokens": meta.get("masked_prompt_tokens"),
    })
    stat["dropped_close"] = exp_close - stat["block_close"]
    stat["dropped_ratio"] = round(stat["dropped_close"] / exp_close, 6) if exp_close else 0.0
    stat["close_per_sample"] = round(stat["block_close"] / max(stat["raw_samples"], 1), 4)

    print(json.dumps(stat, ensure_ascii=False, indent=2), flush=True)
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(stat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[写入] {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
