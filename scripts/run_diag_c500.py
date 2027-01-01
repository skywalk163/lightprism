#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1804：LightPrism MIX2 best（weights-only slim）三面板真机诊断（C500）。

与 T-1770（2026-12，无 checkpoint 只能复用归档 JSON，1a/3 记 unavailable）不同：
本脚本在 C500 上**真实加载** slim ``MIX2_best.pt``（step 4900，
``source_sha256=f0acb520…``，文件 sha ``fcacc0cb…``）并执行三类推理：

1. **面板 1a（teacher-forced 决策预测）**：读 ``decisions_probe_balanced.jsonl``
   （402 条，sha ``ba323359…``），按训练口径渲染
   ``<TASK>…</TASK>\\n<D:…>\\n…\\n<CODE>…</CODE>\\n<V:…>`` 序列，对每个
   ``<D:POINT=OPTION>`` 位置取**前一位最终隐藏态**（即前一位的 logits）在
   该决策点合法选项集合上的 top-1 / 概率，输出 preds JSONL 供
   ``diag_l1_breakdown.compute_panel1a`` 计算。
2. **面板 3（配对修复 edit-level F1）**：对 ``repair_pairs_smoke.jsonl``（60 条）
   以配对协议前缀（``<TASK>task</TASK>\\n<D:EDIT=PATCH>\\n<D:RETRY=YES>\\n<CODE>pre…
   </CODE>\\n<V:pre_validation>\\n``）续写，冻结解码口径
   ``max_new_tokens=480 / 贪心 / constrain_structure=true / max_same_token_run=0``，
   抽 ``<CODE>…</CODE>`` 得 ``generated_post_code``。
3. **面板 1b/2（自由生成 + 验证校准）**：对冻结 30 题探针（``L1.json`` 前 30 题）
   同口径真实贪心生成，取 ``<V:…>`` 位置在 3 个可观测验证码上的概率（logits
   softmax），并用 ``InProcChecker(light)`` 判定 ``check_pass`` / ``semantic_ok``，
   供 ``compute_panel2`` 计算 ECE / Brier / 失败召回 / 盲 PASS；无概率不写 ECE。

最后调用 ``run_diag_l1_breakdown.run`` 产出 2027-01 诊断报告（JSON+MD）。
任何 provenance 不匹配（source_sha256 / step）都会拒绝加载，不写假数字。

用法（C500）::

    python scripts/run_diag_c500.py \\
        --checkpoint /workspace/lp/MIX2_best.pt \\
        --decisions data/runtime/decisions_probe_balanced.jsonl \\
        --smoke-pairs data/eval/repair_pairs_smoke.jsonl \\
        --eval-tasks data/eval/ladder/L1.json --probe-n 30 \\
        --light-root /workspace/light_root \\
        --out-dir reports --suffix 2027-01 --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(REPO / "src"), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TASK_ID = "T-1804"
EXPECTED_SOURCE_SHA256 = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
EXPECTED_STEP = 4900
EXPECTED_SLIM_FILE_SHA256 = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
EXPECTED_DECISIONS_SHA256 = "ba323359cab5f29e318d927b55b7e7b29c553347d00a3b74eb0202c3e9e9ea13"
EXPECTED_SMOKE_SHA256 = "28d9b0386bb1ed570acd1ef019f530d04c38d8ba4bd8ec95e3738951182e9277"
EXPECTED_L1_SOURCE_SHA256 = "512b529abb678101c1d677aa66ea5494861df402351219c34632024637d6a9ca"
DECODE_PROTOCOL = {
    "max_new_tokens": 480,
    "decoding": "greedy",
    "temperature": 0.0,
    "constrain_structure": True,
    "max_same_token_run": 0,
    "stop_after_validation": True,
}
OBSERVABLE_VALIDATION_CODES: Tuple[str, ...] = ("PASS", "ERR=RUNTIME", "ERR=CHECKER_FAIL")
DECISIONS_PROBE_SOURCE = "decisions_probe_balanced"


class CheckpointProvenanceError(RuntimeError):
    """checkpoint provenance（source_sha256 / step）不匹配。"""


# ---------------------------------------------------------------------------
# 纯逻辑（无 torch，可单测）
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_checkpoint_meta(blob: Mapping[str, Any]) -> Dict[str, Any]:
    """从 checkpoint blob 顶层或 ``blob['meta']`` 里取 provenance 元数据。"""
    out: Dict[str, Any] = {}
    for src in (blob, blob.get("meta") if isinstance(blob.get("meta"), Mapping) else {}):
        if not isinstance(src, Mapping):
            continue
        for key in ("source_sha256", "step", "best_val", "best_step", "slim", "source"):
            if key in src and out.get(key) is None:
                out[key] = src.get(key)
    return out


def verify_checkpoint_provenance(
    file_sha256: str,
    meta: Optional[Mapping[str, Any]] = None,
    *,
    expected_source_sha256: str = EXPECTED_SOURCE_SHA256,
    expected_step: int = EXPECTED_STEP,
) -> Dict[str, Any]:
    """校验 checkpoint provenance；不匹配抛 :class:`CheckpointProvenanceError`。

    * 文件 sha 等于 full sha（``f0acb520…``）→ 接受（记录 provenance=full）。
    * 否则必须是 weights-only slim：元数据 ``source_sha256 == f0acb520…`` 且
      ``step == 4900``（``slim`` 标志若存在必须为真）。
    * 缺元数据 / 不匹配 → 拒绝（不伪造 full sha）。
    """
    info: Dict[str, Any] = {
        "expected_full_sha256": expected_source_sha256,
        "expected_step": int(expected_step),
        "file_sha256": file_sha256,
        "slim_file_sha256_reference": EXPECTED_SLIM_FILE_SHA256,
        "mode": None,
        "verified": False,
        "source_sha256": None,
        "step": None,
        "slim": None,
        "best_val": None,
    }
    if file_sha256 == expected_source_sha256:
        info.update(mode="full", verified=True, source_sha256=file_sha256,
                    step=int(expected_step), slim=False)
        return info
    if not meta:
        raise CheckpointProvenanceError(
            f"checkpoint 文件 sha {file_sha256[:16]}… 不是 full sha，且缺少 slim provenance 元数据")
    src = meta.get("source_sha256")
    step = meta.get("step")
    slim = meta.get("slim")
    try:
        step_int = int(step) if step is not None else None
    except (TypeError, ValueError):
        step_int = None
    if src != expected_source_sha256:
        raise CheckpointProvenanceError(
            f"slim source_sha256 不匹配: {src!r} != {expected_source_sha256}")
    if step_int != int(expected_step):
        raise CheckpointProvenanceError(f"slim step 不匹配: {step!r} != {expected_step}")
    if slim is not None and not bool(slim):
        raise CheckpointProvenanceError(f"slim 标志为假: {slim!r}")
    info.update(
        mode="slim", verified=True, source_sha256=src, step=step_int,
        slim=True if slim is None else bool(slim), best_val=meta.get("best_val"),
    )
    return info


def verify_checkpoint(path: str | Path, *,
                      expected_source_sha256: str = EXPECTED_SOURCE_SHA256,
                      expected_step: int = EXPECTED_STEP) -> Dict[str, Any]:
    """计算文件 sha；非 full sha 时 torch-load 元数据后走纯逻辑校验。"""
    p = Path(path)
    if not p.is_file():
        raise CheckpointProvenanceError(f"checkpoint 不存在: {p}")
    actual = sha256_file(p)
    meta: Optional[Mapping[str, Any]] = None
    if actual != expected_source_sha256:
        try:
            import torch  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise CheckpointProvenanceError(
                f"checkpoint 非 full sha 且 torch 不可用，无法读取 slim 元数据: {exc}") from exc
        blob = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(blob, Mapping):
            raise CheckpointProvenanceError("checkpoint 不是 dict，无法读取 provenance")
        meta = extract_checkpoint_meta(blob)
        del blob
    info = verify_checkpoint_provenance(actual, meta, expected_source_sha256=expected_source_sha256,
                                        expected_step=expected_step)
    info["path"] = str(p)
    info["file_bytes"] = p.stat().st_size
    return info


def _softmax(values: Sequence[float]) -> List[float]:
    m = max(values)
    ex = [math.exp(v - m) for v in values]
    s = sum(ex)
    return [e / s for e in ex]


def select_option_from_option_logits(option_logits: Mapping[str, float],
                                     option_order: Sequence[str]) -> Tuple[str, Dict[str, float]]:
    """在合法选项集合里取 top-1（并列按 TokenSpace 选项顺序）；返回 (pred, probs)。"""
    opts = list(option_order)
    vals = [float(option_logits.get(o, float("-inf"))) for o in opts]
    probs_list = _softmax([v if math.isfinite(v) else -1e9 for v in vals])
    best_i = 0
    for i in range(1, len(opts)):
        if vals[i] > vals[best_i]:
            best_i = i
    probs = {o: round(p, 6) for o, p in zip(opts, probs_list)}
    return opts[best_i], probs


def build_decision_sequence_text(rec: Mapping[str, Any]) -> str:
    """按 ``train_demo.render_decision_sequence(prompt_style='task')`` 口径渲染。"""
    tokens = [str(t) for t in (rec.get("decision_tokens") or [])]
    task = str(rec.get("task_text") or rec.get("task_id") or "").strip()
    source = str(rec.get("source") or "").strip()
    val = str(rec.get("validation_token_text") or "").strip()
    if not val:
        code = str(rec.get("validation_code") or "").strip()
        val = f"<V:{code}>" if code else ""
    if not val:
        raise ValueError("决策记录缺少 validation token/码，拒绝渲染")
    body = "\n".join(tokens)
    return (
        f"<TASK>{task}</TASK>\n"
        f"{body}\n"
        f"<CODE>\n{source}\n</CODE>\n"
        f"{val}\n"
    )


def repair_prompt_text(rec: Mapping[str, Any]) -> str:
    """配对修复 smoke 的续写前缀（与 ``sequence_marked`` 前半段逐字一致）。"""
    task = str(rec.get("task") or "").strip()
    pre = str(rec.get("pre_code") or "").rstrip("\n")
    dec = rec.get("decisions") or {}
    pre_d = dec.get("pre") if isinstance(dec, Mapping) else None
    if not isinstance(pre_d, Mapping) or not pre_d:
        pre_d = {"EDIT": "PATCH", "RETRY": "YES"}
    d_tokens = [f"<D:{k}={pre_d[k]}>" for k in sorted(pre_d)]
    val = str(rec.get("pre_validation") or "").strip()
    if not val:
        raise ValueError("smoke 记录缺少 pre_validation，拒绝渲染")
    return (
        f"<TASK>{task}</TASK>\n"
        + "\n".join(d_tokens)
        + f"\n<CODE>\n{pre}\n</CODE>\n"
        f"<V:{val}>\n"
    )


def validation_probs_from_logits(
    logits_by_code: Mapping[str, float],
    codes: Sequence[str] = OBSERVABLE_VALIDATION_CODES,
) -> Dict[str, float]:
    """把 3 个可观测验证码的 logits 归一到和为 1 的概率字典。"""
    vals = [float(logits_by_code.get(c, float("-inf"))) for c in codes]
    probs = _softmax([v if math.isfinite(v) else -1e9 for v in vals])
    return {c: round(p, 6) for c, p in zip(codes, probs)}


# ---------------------------------------------------------------------------
# torch 推理（C500）
# ---------------------------------------------------------------------------
def _load_generator(ckpt_path: str, *, max_new_tokens: int, device: str):
    from lightprism.demo.infer_demo import load_demo_generator

    return load_demo_generator(
        ckpt_path, max_new_tokens=max_new_tokens, device=device,
        constrain_structure=True, mask_empty_slots=True, force_structure=True,
        max_blank_tokens=2, max_same_token_run=0)


def _option_token_options(vocab) -> Dict[str, Tuple[str, ...]]:
    from lightprism.tokens import DEFAULT_DECISION_POINTS

    return {p.name: tuple(p.options) for p in DEFAULT_DECISION_POINTS}


def predict_decisions(gen, records: Sequence[Mapping[str, Any]], *,
                      device: str, max_seq: int) -> List[Dict[str, Any]]:
    """面板 1a：teacher-forced 逐决策点预测（前一位最终隐藏态 → 合法选项 top-1）。"""
    import torch

    model = gen.core.model
    vocab = gen.vocab
    inv_decisions = {v: k for k, v in vocab.decisions.items()}
    options_by_point = _option_token_options(vocab)
    point_token_ids = {
        p: {o: vocab.decisions[f"<D:{p}={o}>"] for o in opts}
        for p, opts in options_by_point.items()
    }
    out: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    t0 = time.time()
    with torch.no_grad():
        for rec_i, rec in enumerate(records):
            rid = str(rec.get("probe_sample_id") or rec.get("source_record_id")
                      or rec.get("run_id") or f"rec-{rec_i}")
            try:
                text = build_decision_sequence_text(rec)
            except Exception as exc:  # noqa: BLE001
                skipped.append({"id": rid, "reason": f"render: {exc}"})
                continue
            ids = vocab.encode(text)
            if len(ids) > max_seq:
                skipped.append({"id": rid, "reason": f"len {len(ids)} > max_seq {max_seq}"})
                continue
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits, _ = model(x)
            logits = logits[0].float().cpu()
            for pos, tid in enumerate(ids):
                tok_text = inv_decisions.get(int(tid))
                if tok_text is None:
                    continue
                inner = tok_text[3:-1] if tok_text.startswith("<D:") else tok_text
                if "=" not in inner:
                    continue
                point, gold = inner.split("=", 1)
                if point not in options_by_point or gold not in options_by_point[point]:
                    skipped.append({"id": rid, "reason": f"illegal decision token {tok_text}"})
                    continue
                if pos == 0:
                    skipped.append({"id": rid, "reason": "decision token at position 0"})
                    continue
                prev_logits = logits[pos - 1]
                cand_ids = point_token_ids[point]
                option_logits = {o: float(prev_logits[int(cid)].item()) for o, cid in cand_ids.items()}
                pred, probs = select_option_from_option_logits(option_logits, options_by_point[point])
                out.append({
                    "id": rid,
                    "dataset": DECISIONS_PROBE_SOURCE,
                    "record_index": rec_i,
                    "point": point,
                    "gold": gold,
                    "pred": pred,
                    "pred_token": f"<D:{point}={pred}>",
                    "gold_token": f"<D:{point}={gold}>",
                    "probs": probs,
                    "token_index": int(pos),
                    "sequence_len": len(ids),
                    "sequence_sha256": sha256_text(text),
                })
            if (rec_i + 1) % 50 == 0:
                print(f"  [1a] {rec_i + 1}/{len(records)} decisions={len(out)} {time.time() - t0:.0f}s",
                      flush=True)
    # support：同一探针集内 (point, gold) 的出现次数
    counts: Dict[Tuple[str, str], int] = {}
    for r in out:
        key = (r["point"], r["gold"])
        counts[key] = counts.get(key, 0) + 1
    for r in out:
        r["support"] = counts[(r["point"], r["gold"])]
    return out, skipped


def _generate_with_prefix_ids(gen, prompt_ids: Sequence[int], *, max_new_tokens: int):
    """从任意 prompt token 序列按冻结约束解码口径续写（贪心）。"""
    import torch

    core = gen.core
    model = core.model
    tokenizer = core.tokenizer
    device = next(model.parameters()).device
    cfg = core.cfg
    model.eval()
    ids = [int(i) for i in prompt_ids]
    core.prompt_len = len(ids)
    generated: List[int] = []
    with torch.no_grad():
        window = torch.tensor([ids[-model.cfg.max_seq:]], dtype=torch.long, device=device)
        logits, past_kv = model.incremental_forward(window)
        last = logits[0, -1, :]
        for _ in range(int(max_new_tokens)):
            masked = core._apply_constraint(last, ids)
            next_id = int(torch.argmax(masked).item())
            ids.append(next_id)
            generated.append(next_id)
            if cfg.stop_after_validation and tokenizer.kind_of(next_id) == "validation":
                break
            step = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, past_kv = model.incremental_forward(step, past_kv)
            last = logits[0, -1, :]
            if len(ids) >= model.cfg.max_seq:
                break
    pieces = tokenizer.decode_tokens(generated)
    text = "".join(pieces)
    return {
        "ids": generated,
        "text": text,
        "truncated": len(generated) >= int(max_new_tokens),
        "generated_tokens": len(generated),
    }


def _structure_check(full_text: str) -> Tuple[bool, List[str]]:
    from lightprism.sequence import parse_sequence

    try:
        parsed = parse_sequence(full_text)
        problems = parsed.validate(require_task=True)
        return (not problems), list(problems)
    except Exception as exc:  # noqa: BLE001
        return False, [str(exc)]


def run_repair_smoke(gen, records: Sequence[Mapping[str, Any]], *, max_new_tokens: int,
                     limit: int = 0) -> List[Dict[str, Any]]:
    """面板 3：对 smoke 配对逐条续写生成 post 修复代码。"""
    from lightprism.demo.eval_unconstrained import extract_code

    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    sel = list(records)[:limit] if limit else list(records)
    vocab = gen.vocab
    for i, rec in enumerate(sel, 1):
        prompt = repair_prompt_text(rec)
        prompt_ids = vocab.encode(prompt)
        out = _generate_with_prefix_ids(gen, prompt_ids, max_new_tokens=max_new_tokens)
        gen_text = str(out.get("text") or "")
        code = extract_code(gen_text)
        full_text = prompt + gen_text
        structure_ok, problems = _structure_check(full_text)
        rows.append({
            "sample_id": rec.get("sample_id"),
            "family": rec.get("family"),
            "template_family": rec.get("template_family"),
            "task": rec.get("task"),
            "pre_code": rec.get("pre_code"),
            "gold_post_code": rec.get("gold_post_code"),
            "generated_post_code": code,
            "generated_text": gen_text,
            "generated_tokens": int(out.get("generated_tokens") or 0),
            "truncated": bool(out.get("truncated")),
            "empty_code": not bool(code.strip()),
            "structure_ok": bool(structure_ok),
            "structure_problems": problems[:5],
            "has_validation_token": "<V:" in gen_text,
            "prompt_kind": "repair_prefix_continuation",
        })
        if i % 10 == 0:
            print(f"  [3] {i}/{len(sel)} {time.time() - t0:.0f}s", flush=True)
    return rows


def run_probe_eval(gen, tasks: Sequence[Mapping[str, Any]], *, checker, max_new_tokens: int,
                   probe_n: int = 30) -> List[Dict[str, Any]]:
    """面板 1b/2：冻结 30 题真实贪心生成 + 验证 token 概率 + InProcChecker 判定。"""
    import torch

    from lightprism.demo.eval_ladder import _norm_stdout

    model = gen.core.model
    vocab = gen.vocab
    device = next(model.parameters()).device
    val_ids = {code: vocab.validations[f"<V:{code}>"] for code in OBSERVABLE_VALIDATION_CODES}
    rows: List[Dict[str, Any]] = []
    sel = list(tasks)[:probe_n]
    t0 = time.time()
    for i, task in enumerate(sel, 1):
        prompt = str(task.get("prompt") or "")
        out = gen.generate(prompt, max_new_tokens=max_new_tokens)
        ids = [int(x) for x in (out.get("ids") or [])]
        text = str(out.get("text") or "")
        # 验证 token 位置：生成序列里最后一个 validation kind 的 token
        v_pos = None
        v_tid = None
        for j, tid in enumerate(ids):
            if int(tid) in val_ids.values():
                v_pos, v_tid = j, int(tid)
        probs = None
        if v_pos is not None:
            prompt_ids = [vocab.structure["<TASK>"]] + vocab.encode(prompt) + [vocab.structure["</TASK>"]]
            prefix = prompt_ids + ids[:v_pos]
            prefix = prefix[-model.cfg.max_seq:]
            with torch.no_grad():
                x = torch.tensor([prefix], dtype=torch.long, device=device)
                logits, _ = model(x)
            last = logits[0, -1, :].float().cpu()
            logits_by_code = {c: float(last[int(tid)].item()) for c, tid in val_ids.items()}
            probs = validation_probs_from_logits(logits_by_code)
        code = extract_code_local(text)
        check = checker.check(code) if code else {"check_pass": False, "stdout": None, "error": "empty_code"}
        check_pass = bool(check.get("check_pass"))
        semantic_ok = bool(check_pass and _norm_stdout(check.get("stdout")) == _norm_stdout(task.get("expect")))
        row = {
            "id": task.get("id"),
            "level": task.get("level", "L1"),
            "category": task.get("category", ""),
            "text": text,
            "tokens": len(ids),
            "truncated": bool(out.get("truncated")),
            "structure_ok": bool(out.get("structure_ok")),
            "empty_code": not bool(code),
            "check_pass": check_pass,
            "check_error": str(check.get("error") or "")[:200],
            "check_stdout": check.get("stdout"),
            "expect": task.get("expect"),
            "semantic_ok": semantic_ok,
            "validation_token_id": v_tid,
            "validation_token_pos": v_pos,
            "probs": probs,
        }
        rows.append(row)
        if i % 5 == 0:
            print(f"  [1b/2] {i}/{len(sel)} {time.time() - t0:.0f}s", flush=True)
    return rows


def extract_code_local(text: str) -> str:
    import re

    m = re.search(r"<CODE>(.*?)</CODE>", text or "", re.S)
    return m.group(1).strip() if m else ""


def _longest_run(ids: Sequence[int]) -> int:
    best = run = 1 if ids else 0
    for a, b in zip(ids, ids[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def _alarm_check(checker, code: str, timeout_s: float = 10.0) -> Dict[str, Any]:
    """带 SIGALRM 超时保护的 checker.check（超时 → check_pass=False, error=TimeoutError）。"""
    import signal

    def _handler(signum, frame):  # noqa: ANN001
        raise TimeoutError(f"checker timeout {timeout_s}s")

    old = None
    try:
        old = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
    except Exception:  # noqa: BLE001
        old = None
    try:
        return checker.check(code)
    except Exception as exc:  # noqa: BLE001
        return {"check_pass": False, "stdout": None, "error": f"{type(exc).__name__}: {exc}"[:200]}
    finally:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old is not None:
                signal.signal(signal.SIGALRM, old)
        except Exception:  # noqa: BLE001
            pass


def eval_g2(gen, tasks: Sequence[Mapping[str, Any]], *, checker,
            max_new_tokens: int = 480, check_timeout_s: float = 10.0,
            progress_every: int = 15) -> Dict[str, Any]:
    """全量 G2 评测：L0 60 + L1 60（贪心 / constrain_structure / max_same_token_run=0）。

    返回逐题行与 summary / g2（与 T-1358/MIX2 同口径字段）。
    """
    from lightprism.demo.eval_ladder import _norm_stdout

    vocab = gen.vocab
    blank_ids = {i for i, t in enumerate(vocab.tokens) if t and not t.strip()}
    try:
        close_id = int(vocab.structure["</CODE>"])
    except Exception:  # noqa: BLE001
        close_id = 2871
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, task in enumerate(tasks, 1):
        out = gen.generate(str(task.get("prompt") or ""), max_new_tokens=max_new_tokens)
        ids = [int(x) for x in (out.get("ids") or [])]
        text = str(out.get("text") or "")
        code = extract_code_local(text)
        if code:
            chk = _alarm_check(checker, code, check_timeout_s)
        else:
            chk = {"check_pass": False, "stdout": None, "error": "empty_code"}
        check_pass = bool(chk.get("check_pass"))
        semantic_ok = bool(check_pass and _norm_stdout(chk.get("stdout")) == _norm_stdout(task.get("expect")))
        blanks = sum(1 for tid in ids if tid in blank_ids)
        close_pos = [j for j, tid in enumerate(ids) if tid == close_id]
        natural = any(j <= len(ids) - 3 for j in close_pos)
        structure_ok = bool(out.get("structure_ok"))
        truncated = bool(out.get("truncated"))
        rows.append({
            "id": task.get("id"), "level": task.get("level"), "category": task.get("category", ""),
            "structure_ok": structure_ok, "truncated": truncated,
            "counts_toward": structure_ok and not truncated,
            "natural_close": natural, "close_pos": close_pos[:3],
            "empty_code": not bool(code), "code_len": len(code), "tokens": len(ids),
            "blanks": blanks, "blank_ratio": round(blanks / len(ids), 4) if ids else 0.0,
            "max_run": _longest_run(ids), "has_vote": "<V:" in text,
            "text": text, "code": code,
            "prompt": task.get("prompt"), "check_pass": check_pass,
            "check_error": str(chk.get("error") or "")[:200],
            "check_stdout": chk.get("stdout"), "expect": task.get("expect"),
            "semantic_ok": semantic_ok, "reference": task.get("reference"),
        })
        if progress_every and i % progress_every == 0:
            print(f"  [g2] {i}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)

    def _sum(sel: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        n = len(sel)
        out = {
            "n": n,
            "counts_toward": sum(1 for r in sel if r["counts_toward"]),
            "natural_close": sum(1 for r in sel if r["natural_close"]),
            "truncated": sum(1 for r in sel if r["truncated"]),
            "loop_ge100": sum(1 for r in sel if r["max_run"] >= 100),
            "empty_code": sum(1 for r in sel if r["empty_code"]),
            "blank_ratio_mean": round(sum(r["blank_ratio"] for r in sel) / n, 4) if n else 0.0,
        }
        if any("semantic_ok" in r for r in sel):
            sem = sum(1 for r in sel if r["semantic_ok"])
            out.update({
                "check_pass": sum(1 for r in sel if r["check_pass"]),
                "semantic_ok": sem, "semantic_rate": round(sem / n, 4) if n else 0.0,
                "check_timeout": sum(1 for r in sel if "TimeoutError" in str(r.get("check_error") or "")),
            })
        return out

    by_level: Dict[str, Any] = {}
    for lv in ("L0", "L1"):
        sel = [r for r in rows if r["level"] == lv]
        if sel:
            by_level[lv] = _sum(sel)
    L0c = (by_level.get("L0") or {}).get("counts_toward")
    L1s = (by_level.get("L1") or {}).get("semantic_ok")
    g2 = {
        "L0_min": 51, "L1_min": 15,
        "L0_pass": (L0c >= 51) if L0c is not None else None,
        "L1_pass": (L1s >= 15) if L1s is not None else None,
    }
    g2["pass"] = (bool(g2["L0_pass"]) and bool(g2["L1_pass"])) if (L0c is not None and L1s is not None) else None
    return {
        "schema_version": 1, "eval_config": {
            "budget": max_new_tokens, "decoding": "greedy", "constrain_structure": True,
            "max_same_token_run": 0, "checker": "InProcChecker(light src) + _norm_stdout(stdout)==_norm_stdout(expect)",
            "check_timeout_s": check_timeout_s,
        },
        "summary": by_level, "g2": g2, "L0_rows": [r for r in rows if r["level"] == "L0"],
        "L1_rows": [r for r in rows if r["level"] == "L1"], "elapsed_s": round(time.time() - t0, 1),
    }



def _load_light_checker(light_root: str):
    from lightprism.demo.eval_ladder import InProcChecker

    checker = InProcChecker(light_root, timeout=20.0)
    if not checker.available():
        raise RuntimeError(f"InProcChecker 不可用: light_root={light_root} err={getattr(checker, '_error', '')}")
    return checker


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
    return n


def _load_diag_module():
    path = SCRIPTS / "run_diag_l1_breakdown.py"
    spec = importlib.util.spec_from_file_location("run_diag_l1_breakdown", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-1804 MIX2 slim 三面板真机诊断（C500）")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--decisions", default=str(REPO / "data" / "runtime" / "decisions_probe_balanced.jsonl"))
    ap.add_argument("--smoke-pairs", default=str(REPO / "data" / "eval" / "repair_pairs_smoke.jsonl"))
    ap.add_argument("--eval-tasks", default=str(REPO / "data" / "eval" / "ladder" / "L1.json"))
    ap.add_argument("--probe-audit", default=str(REPO / "reports" / "probe_power_audit_2026-12.json"))
    ap.add_argument("--light-root", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=DECODE_PROTOCOL["max_new_tokens"])
    ap.add_argument("--probe-n", type=int, default=30)
    ap.add_argument("--repair-limit", type=int, default=0)
    ap.add_argument("--out-dir", default=str(REPO / "reports"))
    ap.add_argument("--suffix", default="2027-01")
    ap.add_argument("--eval-out", default="", help="30 题探针真实生成结果 JSON（默认写 out-dir 外临时路径）")
    ap.add_argument("--skip-repair", action="store_true")
    ap.add_argument("--skip-decisions", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out_dir)
    suffix = args.suffix
    decisions_path = Path(args.decisions)
    smoke_path = Path(args.smoke_pairs)
    tasks_path = Path(args.eval_tasks)

    # ---- provenance 校验（任何不匹配直接拒绝） ---------------------------
    ckpt_info = verify_checkpoint(args.checkpoint)
    dec_sha = sha256_file(decisions_path)
    if dec_sha != EXPECTED_DECISIONS_SHA256:
        raise RuntimeError(f"decisions sha mismatch: {dec_sha} != {EXPECTED_DECISIONS_SHA256}")
    smoke_sha = sha256_file(smoke_path)
    if smoke_sha != EXPECTED_SMOKE_SHA256:
        raise RuntimeError(f"smoke sha mismatch: {smoke_sha} != {EXPECTED_SMOKE_SHA256}")
    l1_raw = tasks_path.read_bytes().replace(b"\r\n", b"\n")
    l1_sha = hashlib.sha256(l1_raw).hexdigest()
    if l1_sha != EXPECTED_L1_SOURCE_SHA256:
        raise RuntimeError(f"L1.json 源文件 sha(CRLF→LF) mismatch: {l1_sha}")
    print(f"[T-1804] checkpoint {ckpt_info['mode']} verified={ckpt_info['verified']} "
          f"file_sha={ckpt_info['file_sha256'][:16]}… source_sha={ckpt_info['source_sha256'][:16]}… "
          f"step={ckpt_info['step']}", flush=True)

    from lightprism.tokens import TokenSpace  # noqa: F401

    gen = _load_generator(str(args.checkpoint), max_new_tokens=args.max_new_tokens, device=args.device)
    model = gen.core.model
    max_seq = int(model.cfg.max_seq)
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"[T-1804] model loaded device={args.device} gpu={gpu} max_seq={max_seq}", flush=True)

    # ---- 面板 1a --------------------------------------------------------
    dec_preds: List[Dict[str, Any]] = []
    dec_skipped: List[Dict[str, Any]] = []
    if not args.skip_decisions:
        records = [json.loads(l) for l in decisions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        dec_preds, dec_skipped = predict_decisions(gen, records, device=args.device, max_seq=max_seq)
    dec_preds_path = out_dir / f"mix2_decision_preds_{suffix}.jsonl"
    _write_jsonl(dec_preds_path, dec_preds)

    # ---- 面板 3 --------------------------------------------------------
    repair_preds: List[Dict[str, Any]] = []
    if not args.skip_repair:
        smoke = [json.loads(l) for l in smoke_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        repair_preds = run_repair_smoke(gen, smoke, max_new_tokens=args.max_new_tokens,
                                        limit=args.repair_limit)
    repair_preds_path = out_dir / f"mix2_repair_smoke_preds_{suffix}.jsonl"
    _write_jsonl(repair_preds_path, repair_preds)

    # ---- 面板 1b/2（30 题探针真实生成 + 验证概率） ------------------------
    eval_payload_path = Path(args.eval_out) if args.eval_out else (
        Path("/tmp") / f"t1804_eval_probe_{suffix}.json")
    probe_rows: List[Dict[str, Any]] = []
    if args.light_root:
        tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        checker = _load_light_checker(args.light_root)
        probe_rows = run_probe_eval(gen, tasks, checker=checker, max_new_tokens=args.max_new_tokens,
                                    probe_n=args.probe_n)
    payload = {
        "schema_version": 1,
        "name": "MIX2",
        "task": TASK_ID,
        "model": {"path": str(args.checkpoint), "sha256": ckpt_info["source_sha256"],
                  "file_sha256": ckpt_info["file_sha256"],
                  "source_sha256": ckpt_info["source_sha256"], "step": ckpt_info["step"],
                  "mode": ckpt_info["mode"]},
        "eval_config": dict(DECODE_PROTOCOL, checker="InProcChecker(light src) + _norm_stdout(stdout)==_norm_stdout(expect)"),
        "L1_rows": probe_rows,
    }
    eval_payload_path.parent.mkdir(parents=True, exist_ok=True)
    eval_payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # ---- 三面板诊断（复用/扩展 T-1770 run_diag_l1_breakdown） -------------
    diagmod = _load_diag_module()
    res = diagmod.run(
        checkpoint=Path(args.checkpoint), eval_json=eval_payload_path,
        probe_audit=Path(args.probe_audit), preds_path=dec_preds_path,
        repair_preds_path=repair_preds_path, smoke_pairs=smoke_path,
        task_id=TASK_ID, title="LightPrism MIX2 best 三面板真机诊断与归因判定（T-1804，2027-01）",
        real_run=True,
    )
    res["prompt_audit"] = {
        "probe_n": len(probe_rows),
        "n_with_validation_probs": sum(1 for r in probe_rows if isinstance(r.get("probs"), Mapping)),
        "checker": "InProcChecker(light src)",
        "decisions_probe_path": str(decisions_path),
        "decisions_probe_sha256": dec_sha,
        "decisions_skipped": dec_skipped[:20],
        "smoke_pairs_sha256": smoke_sha,
        "l1_source_sha256_normalized": l1_sha,
        "repair_preds_count": len(repair_preds),
        "decision_preds_count": len(dec_preds),
    }
    res["elapsed_total_s"] = round(time.time() - t0, 1)
    res["gpu"] = gpu
    res["platform"] = f"{platform.system()} {platform.release()} {platform.machine()} {args.device}"
    out_json = out_dir / f"diag_l1_breakdown_{suffix}.json"
    out_md = out_dir / f"diag_l1_breakdown_{suffix}.md"
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(diagmod.render_markdown(res), encoding="utf-8")
    print(f"[T-1804] wrote {out_json.name} {out_md.name} dec_preds={len(dec_preds)} "
          f"repair_preds={len(repair_preds)} probe={len(probe_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
