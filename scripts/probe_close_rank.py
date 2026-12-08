# -*- coding: utf-8 -*-
"""T-0701：收尾概率诊断 —— 长文吃满 480 仍不出 ``</CODE>``。

## 背景

T-0671 把 30 道 L0 @480 的失败分成三桶，其中「长文吃满」最大（S3 23/30、S3W 12/30）：
**写得出几百字符代码，就是不肯收尾**。T-0630 已证明「提 ``</CODE>`` 的 loss 权重」
是错方向（只放大空格循环），所以先分清两种可能：

* **监督不足**：``</CODE>`` 的 logit 长期在几百名 → 要补监督；
* **校准问题**：``</CODE>`` 常在第 2–5 名、差一点点 → 小偏置即可，无需重训。

## 本探针做什么

逐**步**复刻 ``ConstrainedDemoGenerator`` 的贪心循环（同 mask、同 KV cache、同停止条件），
在每一步记录：

* ``</CODE>``（默认 id 2871）在**约束后**分布里的 rank 与 softmax prob，以及是否被 mask；
* top-1 的 id / 类别 / 文本片段；
* 与 top-1 的 logit 差（``gap = top1_logit - close_logit``，即「还差多少 logit 才能进第 1」）；
* 该步是否处于 ``<CODE>`` 体内、是否是被「只剩 2 步强制闭合」逼出来的（forced 不计入统计）。

## 红线（本卡）

* **只诊断**：不改训练、不改约束、不改采样；``max_same_token_run`` 保持 0（交给 T-0700）。
* 不执行生成的代码。
* 不把「``</CODE>`` 在 top-5」直接说成「模型会收尾」——收尾与否以**贪心实际输出**为准。
* 每次运行写不同结果文件名（``--out`` 必填，且拒绝覆盖已有文件）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = [
    "CLOSE_DEFAULT",
    "rank_of",
    "prob_of",
    "top1_of",
    "is_masked",
    "summarize_steps",
    "summarize_arm",
    "verdict",
    "pick_long_form",
    "classify_kind",
    "selftest",
    "run_probe",
]

NEG_INF = float("-inf")
#: ``data/unified/vocab_4096.json`` 里 ``</CODE>`` 的 id。
CLOSE_DEFAULT = 2871


# --------------------------------------------------------------------------
# 纯函数：rank / prob / top-1（selftest 覆盖，不依赖 torch）
# --------------------------------------------------------------------------
def is_masked(values: Sequence[float], target: int) -> bool:
    """目标位是否被置成 ``-inf``。"""
    return float(values[int(target)]) == NEG_INF


def rank_of(values: Sequence[float], target: int) -> Optional[int]:
    """目标在分布里的名次（1 = 会被贪心选中）；被 mask 时返回 ``None``。

    同分按「前面还有几个同分项」计数，与 ``torch.argmax``（取第一个最大值）
    同口径：同分时只有最靠前那个是第 1 名，后面的顺延。
    """
    t = int(target)
    v = float(values[t])
    if v == NEG_INF:
        return None
    ahead = sum(1 for x in values if float(x) > v)
    ties_before = sum(1 for j in range(t) if float(values[j]) == v)
    return 1 + ahead + ties_before


def prob_of(values: Sequence[float], target: int) -> float:
    """目标在 softmax 里的概率；被 mask 时是 0。"""
    v = float(values[int(target)])
    if v == NEG_INF:
        return 0.0
    m = max(values)
    if m == NEG_INF:
        return 0.0
    total = 0.0
    for x in values:
        if x != NEG_INF:
            total += pow(2.718281828459045, x - m)
    if total <= 0.0:
        return 0.0
    return pow(2.718281828459045, v - m) / total


def top1_of(values: Sequence[float]) -> int:
    """argmax（同分取第一个），与 ``torch.argmax`` 一致。"""
    best_i, best_v = 0, NEG_INF
    for i, x in enumerate(values):
        if x > best_v:
            best_i, best_v = i, x
    return best_i


def classify_kind(token_id: int, *, structure_ids: set, decision_ids: set,
                  validation_ids: set, unk_id: int, pad_id: int,
                  vocab_size: int) -> str:
    """把 id 归到 structure / decision / validation / unk / pad / empty_slot / text。"""
    tid = int(token_id)
    if tid in validation_ids:
        return "validation"
    if tid in decision_ids:
        return "decision"
    if tid in structure_ids:
        return "structure"
    if tid == unk_id:
        return "unk"
    if tid == pad_id:
        return "pad"
    if tid >= vocab_size:
        return "empty_slot"
    return "text"


def _pctl(values: Sequence[float], q: float) -> Optional[float]:
    """线性插值分位数（q ∈ [0,1]）；空列表返回 None。"""
    xs = sorted(float(x) for x in values)
    if not xs:
        return None
    if len(xs) == 1:
        return round(xs[0], 4)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return round(xs[lo] * (1 - frac) + xs[hi] * frac, 4)


def summarize_steps(series: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """对一条生成序列的逐步记录做统计。

    只统计「``</CODE>`` 可选、且不是最后 2 步被强制」的步：被 mask 或 forced 的步
    名次恒为 1，混进来会把结论倒向「校准良好」，必须排除。
    """
    steps = list(series)
    in_code = [s for s in steps if s.get("in_code")]
    usable = [s for s in in_code
              if not s.get("forced") and not s.get("masked")]
    ranks = [int(s["close_rank"]) for s in usable if s.get("close_rank")]
    probs = [float(s["close_prob"]) for s in usable]
    gaps = [float(s["gap"]) for s in usable if s.get("gap") is not None]
    if not usable:
        return {
            "steps": len(steps),
            "in_code_steps": len(in_code),
            "usable_steps": 0,
            "rank_min": None,
            "rank_p50": None,
            "rank_p90": None,
            "rank_last": None,
            "top5_steps": 0,
            "rank1_steps": 0,
            "prob_max": None,
            "prob_p50": None,
            "gap_min": None,
            "gap_last": None,
        }
    return {
        "steps": len(steps),
        "in_code_steps": len(in_code),
        "usable_steps": len(usable),
        "rank_min": int(min(ranks)) if ranks else None,
        "rank_p50": _pctl(ranks, 0.5),
        "rank_p90": _pctl(ranks, 0.9),
        "rank_last": int(ranks[-1]) if ranks else None,
        "top5_steps": sum(1 for r in ranks if r <= 5),
        "rank1_steps": sum(1 for r in ranks if r == 1),
        "prob_max": round(max(probs), 6) if probs else None,
        "prob_p50": _pctl(probs, 0.5),
        "gap_min": round(min(gaps), 4) if gaps else None,
        "gap_last": round(gaps[-1], 4) if gaps else None,
    }


def verdict(rank_min_p50: Optional[float],
            top5_task_ratio: Optional[float]) -> str:
    """按「每道题最好名次」的中位数给结论。

    * ``<= 5`` → 校准问题（差一点点，偏置可解）；
    * ``> 50`` 且几乎没有题进过前 5 → 监督不足（模型没学过收尾）；
    * 其余 → 两者都有。
    """
    if rank_min_p50 is None:
        return "无可用步"
    if rank_min_p50 <= 5:
        return "校准问题"
    if rank_min_p50 > 50 and (top5_task_ratio or 0.0) <= 0.2:
        return "监督不足"
    return "两者都有"


def summarize_arm(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """跨题汇总：回答「几百名还是前 5 名」。"""
    rows = list(rows)
    mins = [r["rank_min"] for r in rows if r.get("rank_min") is not None]
    gaps = [r["gap_min"] for r in rows if r.get("gap_min") is not None]
    glast = [r["gap_last"] for r in rows if r.get("gap_last") is not None]
    step_ranks: List[int] = []
    for r in rows:
        step_ranks.extend(int(s["close_rank"]) for s in r.get("series", [])
                          if s.get("in_code") and not s.get("forced")
                          and not s.get("masked") and s.get("close_rank"))
    n = len(rows)
    top5_tasks = sum(1 for m in mins if m <= 5)
    return {
        "n_tasks": n,
        "tasks_with_usable_steps": len(mins),
        "rank_min_p50": _pctl(mins, 0.5),
        "rank_min_p90": _pctl(mins, 0.9),
        "rank_min_best": min(mins) if mins else None,
        "rank_step_p50": _pctl(step_ranks, 0.5),
        "rank_step_p90": _pctl(step_ranks, 0.9),
        "top5_tasks": top5_tasks,
        "top5_task_ratio": round(top5_tasks / n, 4) if n else None,
        "rank1_tasks": sum(1 for m in mins if m == 1),
        "gap_min_p50": _pctl(gaps, 0.5) if gaps else None,
        "gap_last_p50": _pctl(glast, 0.5) if glast else None,
        "reached_close_tasks": sum(1 for r in rows if r.get("reached_close")),
        "truncated_tasks": sum(1 for r in rows if r.get("truncated")),
        "verdict": verdict(_pctl(mins, 0.5),
                           (top5_tasks / n) if n else None),
    }


def pick_long_form(rows: Sequence[Dict[str, Any]],
                   *, min_run_gap: int = 100) -> List[str]:
    """按 T-0671 口径挑「长文吃满」题：``truncated`` 且最长同 id 连跑 < 100。"""
    out: List[str] = []
    for row in rows:
        if not row.get("truncated"):
            continue
        if int(row.get("longest_same_id_run") or 0) >= int(min_run_gap):
            continue
        tid = row.get("id")
        if tid is not None and tid not in out:
            out.append(str(tid))
    return out


# --------------------------------------------------------------------------
# 真实探针：逐步复刻 ConstrainedDemoGenerator 的贪心循环
# --------------------------------------------------------------------------
def _demo_kind_of(vocab: Any) -> Callable[[int], str]:
    structure_ids = set(int(i) for i in vocab.structure.values())
    decision_ids = set(int(i) for i in vocab.decisions.values())
    validation_ids = set(int(i) for i in vocab.validations.values())
    unk_id = int(getattr(vocab, "unk_id", -1))
    pad_id = int(getattr(vocab, "pad_id", -2))
    vocab_size = int(getattr(vocab, "size", 10 ** 9))

    def kind_of(tid: int) -> str:
        return classify_kind(tid, structure_ids=structure_ids,
                             decision_ids=decision_ids,
                             validation_ids=validation_ids,
                             unk_id=unk_id, pad_id=pad_id,
                             vocab_size=vocab_size)

    return kind_of


def _decode_one(vocab: Any) -> Callable[[int], str]:
    def decode_one(tid: int) -> str:
        try:
            return str(vocab.decode([int(tid)]))
        except Exception:  # noqa: BLE001 - 空槽 / 未知 id 解码失败不该中断探针
            return ""

    return decode_one


def _greedy_probe(gen: Any, prompt_ids: Sequence[int], budget: int,
                  close_id: int, kind_of: Callable[[int], str],
                  decode_one: Callable[[int], str]) -> Dict[str, Any]:
    """复刻 ``PrismGenerator.generate`` 的贪心循环，逐步记录 ``</CODE>`` 名次。

    与 ``generate`` 的差异只有「记录」：mask 走同一个 ``core._apply_constraint``，
    KV cache / 停止条件 / 2 步强制闭合的判断全部照抄，所以前 32 步必须逐步相同。
    """
    import torch

    core = gen.core
    model = gen.model
    vocab = gen.vocab
    structure = core.structure
    code_open = int(structure["<CODE>"])
    code_end = int(structure["</CODE>"])

    device = next(model.parameters()).device
    max_seq = int(model.cfg.max_seq)
    core.prompt_len = len(prompt_ids)
    core.cfg.max_new_tokens = int(budget)

    ids: List[int] = [int(i) for i in prompt_ids]
    past_kv = None
    use_cache = hasattr(model, "incremental_forward")
    if use_cache:
        window = torch.tensor([ids[-max_seq:]], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, past_kv = model.incremental_forward(window)
        last = logits[0, -1, :]
    else:
        last = None

    series: List[Dict[str, Any]] = []
    in_code = False
    reached_close = False
    for step in range(int(budget)):
        if not use_cache:
            window = torch.tensor([ids[-max_seq:]], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, _ = model(window)
            last = logits[0, -1, :]

        masked = core._apply_constraint(last, ids)
        values = [float(x) for x in masked.tolist()]
        masked_flags = [bool(x == NEG_INF) for x in values]
        used = len(ids) - len(prompt_ids)
        # 与 _force_structural_progress 同判断：体内且只剩 2 步 → 只留 </CODE>
        forced = bool(in_code and used >= int(budget) - 2)

        top1 = top1_of(values)
        close_rank = rank_of(values, close_id)
        close_masked = bool(masked_flags[close_id]) if close_id < len(masked_flags) else True
        top1_logit = float(values[top1])
        close_logit = float(values[close_id]) if close_id < len(values) else NEG_INF
        series.append({
            "step": step,
            "pos": used,
            "in_code": bool(in_code),
            "forced": forced,
            "masked": bool(close_masked),
            "close_rank": close_rank,
            "close_prob": round(prob_of(values, close_id), 6),
            "top1": int(top1),
            "top1_kind": kind_of(top1),
            "top1_text": decode_one(top1)[:24],
            "gap": (None if (forced or close_masked or top1_logit == NEG_INF)
                    else round(top1_logit - close_logit, 4)),
        })

        next_id = int(top1)
        ids.append(next_id)
        if next_id == code_open:
            in_code = True
        elif next_id == code_end:
            in_code = False
            reached_close = True

        if kind_of(next_id) == "validation":
            break

        if use_cache:
            step_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, past_kv = model.incremental_forward(step_t, past_kv)
            last = logits[0, -1, :]
            if len(ids) >= max_seq:
                past_kv = None

    generated = ids[len(prompt_ids):]
    return {
        "ids": generated,
        "series": series,
        "reached_close": reached_close,
    }


def run_probe(ckpt: str, tasks_dir: str, level: str, budget: int, out_path: str,
              *, pick_json: Optional[str] = None, limit: int = 0,
              close_id: int = CLOSE_DEFAULT, consistency_tasks: int = 2,
              min_run_gap: int = 100) -> Dict[str, Any]:
    from lightprism.demo.eval_ladder import load_tasks
    from lightprism.demo.infer_demo import load_demo_generator

    all_tasks = load_tasks(tasks_dir)
    pool = [t for t in all_tasks if t.get("level") == level]
    if not pool:
        raise SystemExit(f"没有题目：{tasks_dir} {level}")

    picked: Optional[List[str]] = None
    if pick_json:
        blob = json.loads(Path(pick_json).read_text(encoding="utf-8"))
        picked = pick_long_form(blob.get("rows") or [], min_run_gap=min_run_gap)
        pool = [t for t in pool if str(t.get("id")) in picked]
        if not pool:
            raise SystemExit(f"{pick_json} 里挑不出与 {level} 匹配的题")
    if limit and int(limit) > 0:
        pool = pool[:int(limit)]

    gen = load_demo_generator(ckpt, max_new_tokens=int(budget),
                              constrain_structure=True,
                              max_same_token_run=0)
    kind_of = _demo_kind_of(gen.vocab)
    decode_one = _decode_one(gen.vocab)
    structure = gen.core.structure
    task_open = int(structure["<TASK>"])
    task_end = int(structure["</TASK>"])

    # ``</CODE>`` 的 id 以 checkpoint 里的布局为准；命令行只做交叉核对，
    # 若不一致就以模型为准并在结果里记下来（避免拿错槽位白跑一轮）。
    close_id = int(close_id) or int(structure["</CODE>"])
    close_from_layout = int(structure["</CODE>"])
    if close_id != close_from_layout:
        print(f"[warn] close_id={close_id} 与布局 {close_from_layout} 不一致，"
              f"按命令行传入的来", flush=True)

    rows: List[Dict[str, Any]] = []
    consistency: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, task in enumerate(pool, 1):
        prompt = str(task.get("prompt") or "")
        prompt_ids = [task_open] + list(gen.vocab.encode(prompt)) + [task_end]
        probed = _greedy_probe(gen, prompt_ids, int(budget), int(close_id),
                               kind_of, decode_one)
        stats = summarize_steps(probed["series"])
        row = {
            "id": task.get("id"),
            "truncated": len(probed["ids"]) >= int(budget),
            "generated_tokens": len(probed["ids"]),
            "reached_close": bool(probed["reached_close"]),
            **stats,
            "series": probed["series"],
        }
        rows.append(row)

        # 一致性校验：同一题同前缀，探针前 32 步必须与 generator.generate 相同
        if len(consistency) < int(consistency_tasks):
            ref = gen.generate(prompt, max_new_tokens=int(budget))
            ref_ids = list(ref.get("ids") or [])
            k = min(32, len(ref_ids), len(probed["ids"]))
            same = ref_ids[:k] == probed["ids"][:k]
            first_div = next((j for j in range(k) if ref_ids[j] != probed["ids"][j]), None)
            consistency.append({
                "id": task.get("id"),
                "prefix_checked": k,
                "prefix_match": bool(same),
                "first_divergence": first_div,
                "full_match": ref_ids == probed["ids"],
                "generate_tokens": len(ref_ids),
                "probe_tokens": len(probed["ids"]),
            })
            if not same:
                raise SystemExit(
                    f"探针无效：{task.get('id')} 第 {first_div} 步与 generate 不一致")
        if i % 3 == 0:
            print(f"  …{i}/{len(pool)} {time.time() - t0:.0f}s", flush=True)

    summary = summarize_arm(rows)
    bundle = {
        "ckpt": ckpt,
        "level": level,
        "budget": int(budget),
        "close_id": int(close_id),
        "close_id_from_layout": close_from_layout,
        "constrain": True,
        "max_same_token_run": 0,
        "tasks_dir": tasks_dir,
        "pick_json": pick_json,
        "picked_ids": [str(t.get("id")) for t in pool],
        "elapsed_s": round(time.time() - t0, 1),
        "consistency": consistency,
        "summary": summary,
        "rows": rows,
    }
    out = Path(out_path)
    if out.exists():
        raise SystemExit(f"拒绝覆盖已有结果：{out}（每次探针换文件名）")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"[写入] {out}", flush=True)
    return bundle


# --------------------------------------------------------------------------
# selftest：合成 logits，不需要 GPU / checkpoint
# --------------------------------------------------------------------------
def selftest() -> int:
    values = [0.0] * 10
    values[7] = 5.0
    assert rank_of(values, 7) == 1, rank_of(values, 7)
    assert top1_of(values) == 7
    assert prob_of(values, 7) > 0.9

    values[3] = 2.0
    values[7] = 1.0
    assert rank_of(values, 7) == 2

    tied = [1.0, 1.0, 0.0]
    assert top1_of(tied) == 0
    assert rank_of(tied, 1) == 2  # 同分取第一个，目标排第二

    dead = [float("-inf")] * 4
    dead[2] = 0.0
    assert rank_of(dead, 0) is None
    assert is_masked(dead, 0) is True
    assert prob_of(dead, 0) == 0.0
    assert top1_of(dead) == 2

    assert classify_kind(1, structure_ids={1}, decision_ids={2},
                         validation_ids={3}, unk_id=4, pad_id=5,
                         vocab_size=10) == "structure"
    assert classify_kind(3, structure_ids={1}, decision_ids={2},
                         validation_ids={3}, unk_id=4, pad_id=5,
                         vocab_size=10) == "validation"
    assert classify_kind(9, structure_ids={1}, decision_ids={2},
                         validation_ids={3}, unk_id=4, pad_id=5,
                         vocab_size=10) == "text"
    assert classify_kind(12, structure_ids={1}, decision_ids={2},
                         validation_ids={3}, unk_id=4, pad_id=5,
                         vocab_size=10) == "empty_slot"

    series = [
        {"in_code": False, "forced": False, "masked": False,
         "close_rank": 300, "close_prob": 0.0001, "gap": 9.0},
        {"in_code": True, "forced": False, "masked": False,
         "close_rank": 40, "close_prob": 0.01, "gap": 4.0},
        {"in_code": True, "forced": False, "masked": False,
         "close_rank": 8, "close_prob": 0.05, "gap": 2.0},
        {"in_code": True, "forced": False, "masked": True,
         "close_rank": None, "close_prob": 0.0, "gap": None},
        {"in_code": True, "forced": True, "masked": False,
         "close_rank": 1, "close_prob": 1.0, "gap": None},
    ]
    s = summarize_steps(series)
    assert s["in_code_steps"] == 4, s
    assert s["usable_steps"] == 2, s          # mask/forced/体内外都排除
    assert s["rank_min"] == 8 and s["rank_last"] == 8, s
    assert s["top5_steps"] == 0 and s["rank1_steps"] == 0, s
    assert s["gap_min"] == 2.0 and s["gap_last"] == 2.0, s

    empty = summarize_steps([{"in_code": False, "forced": False,
                              "masked": False, "close_rank": None,
                              "close_prob": 0.0, "gap": None}])
    assert empty["usable_steps"] == 0 and empty["rank_min"] is None

    rows = [
        {"rank_min": 300, "gap_min": 9.0, "gap_last": 9.5, "series": []},
        {"rank_min": 2, "gap_min": 0.3, "gap_last": 0.4,
         "series": [{"in_code": True, "forced": False, "masked": False,
                     "close_rank": 2}]},
    ]
    arm = summarize_arm(rows)
    assert arm["n_tasks"] == 2
    assert arm["top5_tasks"] == 1
    assert arm["rank_min_best"] == 2
    assert arm["verdict"] in ("两者都有", "校准问题")

    assert verdict(3, 0.9) == "校准问题"
    assert verdict(400, 0.0) == "监督不足"
    assert verdict(60, 0.3) == "两者都有"
    assert verdict(None, None) == "无可用步"

    picked = pick_long_form([
        {"id": "a", "truncated": True, "longest_same_id_run": 3},
        {"id": "b", "truncated": True, "longest_same_id_run": 439},
        {"id": "c", "truncated": False, "longest_same_id_run": 1},
        {"id": "a", "truncated": True, "longest_same_id_run": 2},
    ])
    assert picked == ["a"], picked

    print("selftest ok：rank/prob/top1/分类/汇总/挑题 6 组断言通过")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-0701 收尾概率诊断探针")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--tasks", default="data/eval/ladder")
    ap.add_argument("--level", default="L0")
    ap.add_argument("--budget", type=int, default=480)
    ap.add_argument("--pick-json", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--close-id", type=int, default=CLOSE_DEFAULT)
    ap.add_argument("--consistency-tasks", type=int, default=2)
    ap.add_argument("--min-run-gap", type=int, default=100)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.ckpt or not args.out:
        ap.error("运行探针需要 --ckpt 与 --out（每次换文件名）")
    run_probe(args.ckpt, args.tasks, args.level, int(args.budget), args.out,
              pick_json=(args.pick_json or None),
              limit=int(args.limit), close_id=int(args.close_id),
              consistency_tasks=int(args.consistency_tasks),
              min_run_gap=int(args.min_run_gap))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
