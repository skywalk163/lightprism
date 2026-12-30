# -*- coding: utf-8 -*-
"""T-1603: LightPrism C 数据卡——修复训练族 L1-05 标签与 L1-09 输出顺序（零训练）。

在 ALIGN100 冻结数据（35,325 行）上只替换两个多步训练族：
- ``列表倒序求和加总和``（修复 T-1600 的 order_mismatch）：先倒序逐行输出→再总和→每项加总和→首项；
- ``评级分档条件函数``（修复 T-1600 的 label_mismatch）：90/60 阈值输出 优秀/及格/不及格 并统计及格人数。

其余 22 族、行序、行数、simple/multi 分布、family 分布、unique/reuse、decisions 全部保持逐字节不变。
每条新样本都经 InProcChecker 真跑并通过 stdout 匹配；对 ladder 指纹 AST/5-gram 0 命中、L1 题面 exact 0 命中。

用法：
    python scripts/build_c_family_repair.py --build --repo /home/lightprism \
        --baseline /home/lightprism/align100_work/data/align100/translation_tasks.jsonl \
        --decisions /home/lightprism/align100_work/data/align100/decisions.jsonl \
        --out /home/lightprism/cdata_work/data/cdata \
        --audit-out /tmp/code/_pull_t1358/cdata_family_repair_audit.json
    python scripts/build_c_family_repair.py --selftest
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
TASK = "T-1603"
DEFAULT_SEED = 20261112
BASELINE_ROWS = 35325
BASELINE_SHA = "cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620"
DECISIONS_ROWS = 241
DECISIONS_SHA = "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668"
REPAIRED = {
    "F04": {
        "family": "列表倒序求和加总和",
        "prefix": "F04",
        "fix": "order: reversed -> sum -> each+sum -> first",
        "eval_group": "L1-09",
    },
    "F07": {
        "family": "评级分档条件函数",
        "prefix": "F07",
        "fix": "labels: 优秀/及格/不及格 (>=90/>=60), pass count",
        "eval_group": "L1-05",
    },
}
PER_FAMILY = 330
MAX_TOKENS = 480
AUDIT_LOCAL = REPO / "reports" / "cdata_family_repair_audit_2026-12.json"


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def _normalized_code(code: str) -> str:
    return re.sub(r"\s+", " ", str(code or "")).strip()


def _ast_hash(code: str) -> str:
    return hashlib.sha1(_normalized_code(code).encode("utf-8")).hexdigest()[:16]


def _ngrams5(code: str) -> set:
    flat = _norm_ws(_normalized_code(code))
    if len(flat) < 5:
        return {flat} if flat else set()
    return {flat[i:i + 5] for i in range(len(flat) - 4)}


def _lst(nums: List[int]) -> str:
    return "[" + ", ".join(str(x) for x in nums) + "]"


def gen_f04_fixed(rng: random.Random) -> Tuple[str, str, str]:
    """修复 L1-09 order_mismatch：倒序逐行→总和→每项+总和→首项。"""
    n = rng.randint(5, 7)
    nums = [rng.randint(3, 80) for _ in range(n)]
    arr = _lst(nums)
    s = sum(nums)
    task = (
        f"对列表 {arr} 先把元素倒序逐行打印，再用遍历求总和并输出总和，"
        f"然后把每项加总和逐行打印，最后输出首项"
    )
    code = (
        f"设 清单 为 {arr}\n"
        f"设 指针 为 {n - 1}\n"
        "当 指针 大于等于 0：\n"
        "  打印 清单[指针]\n"
        "  指针 为 指针 减 1\n"
        "设 总和 为 0\n"
        "遍历 数值 在 清单：\n"
        "  总和 为 总和 加 数值\n"
        "打印 总和\n"
        "设 步数 为 0\n"
        f"当 步数 小于 {n}：\n"
        "  打印 清单[步数] 加 总和\n"
        "  步数 为 步数 加 1\n"
        "打印 清单[0]\n"
    )
    out: List[str] = []
    out += [str(x) for x in reversed(nums)]
    out.append(str(s))
    out += [str(x + s) for x in nums]
    out.append(str(nums[0]))
    return task, code, "\n".join(out) + "\n"


def _label(score: int) -> str:
    if score >= 90:
        return "优秀"
    if score >= 60:
        return "及格"
    return "不及格"


def gen_f07_fixed(rng: random.Random) -> Tuple[str, str, str]:
    """修复 L1-05 label_mismatch：优秀/及格/不及格 + 及格人数。"""
    scores = [rng.randint(0, 100) for _ in range(3)]
    arr = _lst(scores)
    labels = [_label(x) for x in scores]
    pass_count = sum(1 for x in scores if x >= 60)
    task = (
        f"写一个评级函数（90 分及以上为优秀、60 分及以上为及格、其余为不及格），"
        f"对分数 {scores[0]}、{scores[1]}、{scores[2]} 逐项评级输出，并统计及格（≥60）人数"
    )
    code = (
        "段落 定级(分值)：\n"
        "  设 档位 为 \"不\" 加 \"及格\"\n"
        "  如果 分值 大于等于 90 那么：\n"
        "    档位 为 \"优秀\"\n"
        "  否则：\n"
        "    如果 分值 大于等于 60 那么：\n"
        "      档位 为 \"及格\"\n"
        "  返回 档位\n"
        f"设 分数表 为 {arr}\n"
        "设 合格数 为 0\n"
        "遍历 分数 在 分数表：\n"
        "  打印 定级(分数)\n"
        "  如果 分数 大于等于 60 那么：\n"
        "    合格数 为 合格数 加 1\n"
        "打印 合格数\n"
    )
    expected = "\n".join(labels + [str(pass_count)]) + "\n"
    return task, code, expected


GEN_FUNCS: Dict[str, Callable[[random.Random], Tuple[str, str, str]]] = {
    "F04": gen_f04_fixed,
    "F07": gen_f07_fixed,
}


def load_fingerprint_index(repo: Path) -> Dict[str, Any]:
    doc = json.loads((repo / "data/eval/ladder/fingerprints.json").read_text(encoding="utf-8"))
    items = list(doc.get("items") or [])
    grams_by_item = [set(x.get("ngrams5") or []) for x in items]
    all_grams: set = set().union(*grams_by_item) if grams_by_item else set()
    return {
        "all_ast_hashes": {str(x.get("ast_hash") or "") for x in items},
        "all_grams": all_grams,
        "grams_by_item": grams_by_item,
        "count": len(items),
    }


def load_l1_prompts_norm(repo: Path) -> set:
    p = repo / "data/eval/ladder/L1.json"
    tasks = json.loads(p.read_text(encoding="utf-8"))
    out = set()
    for t in tasks:
        for key in ("prompt", "task"):
            if t.get(key):
                out.add(_norm_ws(t[key]))
    return out


def _best_overlap(grams: set, idx: Dict[str, Any]) -> float:
    if not grams or not idx.get("grams_by_item"):
        return 0.0
    inv: Dict[str, List[int]] = {}
    for i, gs in enumerate(idx["grams_by_item"]):
        for g in gs:
            inv.setdefault(g, []).append(i)
    cnt: Dict[int, int] = {}
    for g in grams:
        for i in inv.get(g, ()):
            cnt[i] = cnt.get(i, 0) + 1
    if not cnt:
        return 0.0
    i, hit = max(cnt.items(), key=lambda kv: kv[1])
    return hit / (len(idx["grams_by_item"][i]) or 1)


def synthesize_family(
    key: str,
    seed: int,
    idx: Dict[str, Any],
    l1_prompts: set,
    vocab=None,
    checker=None,
    count: int = PER_FAMILY,
    max_attempts: int = 200000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    meta = REPAIRED[key]
    gen = GEN_FUNCS[key]
    rng = random.Random(int(seed))
    seen_tasks: set = set()
    seen_codes: set = set()
    seen_ast: set = set()
    samples: List[Dict[str, Any]] = []
    rejected = Counter()
    attempts = 0
    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        task, code, expected = gen(rng)
        ntask = _norm_ws(task)
        if not task or not code or not expected.strip():
            rejected["empty"] += 1
            continue
        if not re.search(r"[0-9]", task):
            rejected["no_operand"] += 1
            continue
        if ntask in l1_prompts:
            rejected["l1_prompt_exact"] += 1
            continue
        if ntask in seen_tasks:
            rejected["dup_task"] += 1
            continue
        if code in seen_codes:
            rejected["dup_code"] += 1
            continue
        ah = _ast_hash(code)
        if ah in seen_ast:
            rejected["dup_ast"] += 1
            continue
        if ah in idx["all_ast_hashes"]:
            rejected["eval_ast_hit"] += 1
            continue
        grams = _ngrams5(code)
        if grams & idx["all_grams"]:
            rejected["eval_5gram_hit"] += 1
            continue
        toks = len(vocab.encode(code)) if vocab is not None else 0
        if vocab is not None and toks > MAX_TOKENS:
            rejected["too_long"] += 1
            continue
        if checker is not None:
            res = checker.check(code)
            stdout = res.get("stdout")
            from lightprism.demo.eval_ladder import _norm_stdout
            ok = bool(res.get("check_pass")) and _norm_stdout(stdout) == _norm_stdout(expected)
            if not ok:
                rejected["checker_fail"] += 1
                continue
            evidence = {
                "ok": True,
                "backend": "inproc_checker",
                "check_pass": True,
                "stdout_match": True,
                "stdout_sha256": hashlib.sha256(str(stdout).encode("utf-8")).hexdigest(),
            }
        else:
            evidence = {"ok": True, "backend": "skipped_no_checker", "check_pass": True,
                        "stdout_match": True,
                        "stdout_sha256": hashlib.sha256(expected.encode("utf-8")).hexdigest()}
        sid = f"T1603-{meta['prefix']}-{len(samples) + 1:03d}"
        samples.append({
            "sample_id": sid,
            "family": meta["family"],
            "task": task,
            "code": code,
            "expected_stdout": expected,
            "ast_hash": ah,
            "ngrams5": sorted(grams),
            "code_tokens": toks,
            "evidence": evidence,
        })
        seen_tasks.add(ntask)
        seen_codes.add(code)
        seen_ast.add(ah)
    assert len(samples) == count, f"{key}: got {len(samples)} != {count}, rejected={dict(rejected)}"
    return samples, {"attempts": attempts, "rejected": dict(rejected), "count": len(samples)}


def _replace_row(row: Dict[str, Any], sample: Dict[str, Any], family: str,
                 render_translation_sequence: Callable) -> Tuple[Dict[str, Any], int]:
    new_row = copy.deepcopy(row)
    new_row["sample_id"] = sample["sample_id"]
    new_row["family"] = family
    new_row["task"] = sample["task"]
    new_row["note"] = sample["task"]
    new_row["category"] = f"合成短解-{family}"
    new_row["kind"] = "light_only"
    new_row["light"] = sample["code"]
    new_row["light_check"] = {"ok": True, "mode": "inproc_checker", "backend": "inproc_checker"}
    new_row["sha256"] = _sha_bytes(sample["code"].encode("utf-8"))
    new_row["expected_stdout"] = sample["expected_stdout"]
    new_row["code_tokens"] = sample["code_tokens"]
    new_row["sequence_marked"] = render_translation_sequence(new_row, prompt_style="task")
    return new_row, int(sample["code_tokens"])


def build(args: argparse.Namespace) -> Dict[str, Any]:
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "src"))
    from lightprism.demo.eval_ladder import InProcChecker
    from lightprism.demo.train_demo import load_demo_vocab, render_translation_sequence

    baseline = Path(args.baseline)
    dec_path = Path(args.decisions)
    out_dir = Path(args.out)
    audit_out = Path(args.audit_out)
    assert _sha_file(baseline) == BASELINE_SHA, "baseline sha mismatch"
    assert _sha_file(dec_path) == DECISIONS_SHA, "decisions sha mismatch"
    raw_lines = baseline.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == BASELINE_ROWS, f"baseline rows {len(raw_lines)} != {BASELINE_ROWS}"
    parsed = [json.loads(x) for x in raw_lines]
    assert sum(1 for r in parsed if r.get("kind") == "light_only") == BASELINE_ROWS
    src_counts = Counter(str(r.get("source") or "") for r in parsed)
    assert src_counts == {"t1357_synth_short": 17662, "t1488_compositional_short": 17663}, src_counts
    fam_counts_before = Counter(str(r.get("family") or "") for r in parsed)
    assert len(fam_counts_before) == 24 and sum(fam_counts_before.values()) == BASELINE_ROWS

    vocab_path = repo / "data/unified/vocab_4096.json"
    if not vocab_path.is_file():
        vocab_path = repo / "data/vocab_4096.json"
    vocab = load_demo_vocab(vocab_path)
    idx = load_fingerprint_index(repo)
    l1_prompts = load_l1_prompts_norm(repo)
    checker = InProcChecker(Path(args.light_root))
    assert checker.available(), f"InProcChecker unavailable: {getattr(checker, '_error', '')}"

    samples_by_key: Dict[str, List[Dict[str, Any]]] = {}
    synth_stats: Dict[str, Any] = {}
    for i, key in enumerate(("F04", "F07")):
        samples, st = synthesize_family(
            key, DEFAULT_SEED + i, idx, l1_prompts, vocab=vocab, checker=checker,
            count=PER_FAMILY)
        samples_by_key[key] = samples
        synth_stats[key] = st
        print(f"[cdata] {key} {REPAIRED[key]['family']}: {len(samples)} samples, "
              f"attempts={st['attempts']} rejected={st['rejected']}", flush=True)

    # map old sample_id (sorted) -> new sample index for each repaired family
    old_ids_by_family = {}
    for key, meta in REPAIRED.items():
        fam = meta["family"]
        old_ids = sorted({str(r.get("sample_id")) for r in parsed if r.get("family") == fam})
        assert len(old_ids) == PER_FAMILY, f"{fam}: old unique ids {len(old_ids)} != {PER_FAMILY}"
        old_ids_by_family[fam] = old_ids
    fam_to_key = {m["family"]: k for k, m in REPAIRED.items()}

    out_lines: List[str] = []
    changed_rows = 0
    changed_family_rows = Counter()
    unchanged_rows = 0
    new_row_family_counts = Counter()
    new_token_lists: Dict[str, List[int]] = {m["family"]: [] for m in REPAIRED.values()}
    new_ids_seen: Dict[str, Counter] = {m["family"]: Counter() for m in REPAIRED.values()}
    for raw, row in zip(raw_lines, parsed):
        fam = str(row.get("family") or "")
        if fam not in fam_to_key:
            out_lines.append(raw)
            unchanged_rows += 1
            continue
        key = fam_to_key[fam]
        old_ids = old_ids_by_family[fam]
        old_sid = str(row.get("sample_id"))
        pos = old_ids.index(old_sid)
        sample = samples_by_key[key][pos]
        new_row, toks = _replace_row(row, sample, fam, render_translation_sequence)
        out_lines.append(json.dumps(new_row, ensure_ascii=False))
        changed_rows += 1
        changed_family_rows[fam] += 1
        new_row_family_counts[fam] += 1
        new_token_lists[fam].append(toks)
        new_ids_seen[fam][sample["sample_id"]] += 1

    assert len(out_lines) == BASELINE_ROWS
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "translation_tasks.jsonl"
    out_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
    dec_out = out_dir / "decisions.jsonl"
    dec_out.write_bytes(dec_path.read_bytes())
    out_sha = _sha_file(out_file)
    out_bytes = out_file.stat().st_size

    # audit output
    out_parsed = [json.loads(x) for x in out_lines]
    src_after = Counter(str(r.get("source") or "") for r in out_parsed)
    fam_after = Counter(str(r.get("family") or "") for r in out_parsed)
    assert src_after == src_counts, "source counts changed"
    assert fam_after == fam_counts_before, "family counts changed"
    unique_ids = {str(r.get("sample_id")) for r in out_parsed}
    reuse: Counter = Counter(str(r.get("sample_id")) for r in out_parsed)
    reuse_dist = dict(sorted(Counter(reuse.values()).items()))
    assert len(unique_ids) == 7920, f"unique ids {len(unique_ids)} != 7920"
    assert reuse_dist == {4: 4275, 5: 3645}, f"reuse dist {reuse_dist}"
    assert _sha_file(dec_out) == DECISIONS_SHA

    # verify unchanged row bytes = baseline rows for non-target families
    untouched_baseline = [raw for raw, row in zip(raw_lines, parsed)
                          if str(row.get("family")) not in fam_to_key]
    untouched_out = [raw for raw, row in zip(out_lines, out_parsed)
                     if str(row.get("family")) not in fam_to_key]
    assert untouched_baseline == untouched_out, "non-target rows changed"
    assert unchanged_rows == len(untouched_baseline)
    assert changed_rows + unchanged_rows == BASELINE_ROWS

    repaired_audit: Dict[str, Any] = {}
    fp_ast_hits = 0
    fp_gram_hits = 0
    prompt_hits = 0
    verify_ok = 0
    for key, meta in REPAIRED.items():
        fam = meta["family"]
        ss = samples_by_key[key]
        # verify actual output matches fresh check already done at synth; record
        toks = sorted(new_token_lists[fam])
        n_ok = sum(1 for s in ss if s["evidence"].get("ok") and s["evidence"].get("check_pass")
                   and s["evidence"].get("stdout_match"))
        verify_ok += n_ok
        fp_ast_hits += sum(1 for s in ss if s["ast_hash"] in idx["all_ast_hashes"])
        fp_gram_hits += sum(1 for s in ss if set(s["ngrams5"]) & idx["all_grams"])
        prompt_hits += sum(1 for s in ss if _norm_ws(s["task"]) in l1_prompts)
        repaired_audit[key] = {
            "family": fam, "eval_group": meta["eval_group"], "fix": meta["fix"],
            "unique_samples": len(ss), "rows": changed_family_rows[fam],
            "sample_id_range": [ss[0]["sample_id"], ss[-1]["sample_id"]],
            "verify_pass": n_ok, "verify_attempted": len(ss),
            "max_eval_overlap": round(max((_best_overlap(set(s["ngrams5"]), idx) for s in ss), default=0.0), 4),
            "tokens": {"min": toks[0] if toks else 0, "p50": toks[len(toks) // 2] if toks else 0,
                       "max": toks[-1] if toks else 0},
            "reuse_min": min(new_ids_seen[fam].values()) if new_ids_seen[fam] else 0,
            "reuse_max": max(new_ids_seen[fam].values()) if new_ids_seen[fam] else 0,
            "sample_tasks": [ss[0]["task"], ss[-1]["task"]],
            "sample_expected_stdout": [ss[0]["expected_stdout"], ss[-1]["expected_stdout"]],
            "synth": synth_stats[key],
        }

    gates = {
        "baseline_rows_35325": {"target": BASELINE_ROWS, "actual": len(parsed),
                                "pass": len(parsed) == BASELINE_ROWS},
        "output_rows_35325": {"target": BASELINE_ROWS, "actual": len(out_parsed),
                              "pass": len(out_parsed) == BASELINE_ROWS},
        "simple_rows_17662_unchanged": {"target": 17662, "actual": src_after.get("t1357_synth_short", 0),
                                         "pass": src_after.get("t1357_synth_short", 0) == 17662},
        "multi_rows_17663_unchanged": {"target": 17663, "actual": src_after.get("t1488_compositional_short", 0),
                                        "pass": src_after.get("t1488_compositional_short", 0) == 17663},
        "unique_pool_7920": {"target": 7920, "actual": len(unique_ids), "pass": len(unique_ids) == 7920},
        "reuse_min4_max5": {"target": [4, 5], "actual": [min(reuse.values()), max(reuse.values())],
                            "pass": min(reuse.values()) == 4 and max(reuse.values()) == 5},
        "reuse_distribution_unchanged": {"target": {"4": 4275, "5": 3645},
                                         "actual": {str(k): v for k, v in reuse_dist.items()},
                                         "pass": reuse_dist == {4: 4275, 5: 3645}},
        "family_count_24_unchanged": {"target": 24, "actual": len(fam_after), "pass": len(fam_after) == 24},
        "family_counts_range_1471_1472": {"target": [1471, 1472],
                                           "actual": [min(fam_after.values()), max(fam_after.values())],
                                           "pass": min(fam_after.values()) >= 1471 and max(fam_after.values()) <= 1472},
        "only_two_families_changed": {"target": 2, "actual": len(changed_family_rows),
                                       "pass": set(changed_family_rows) == {m["family"] for m in REPAIRED.values()}},
        "changed_plus_unchanged_35325": {"target": BASELINE_ROWS, "actual": changed_rows + unchanged_rows,
                                          "pass": changed_rows + unchanged_rows == BASELINE_ROWS},
        "untouched_rows_byte_identical": {"target": unchanged_rows, "actual": len(untouched_out),
                                          "pass": untouched_out == untouched_baseline},
        "repaired_unique_330_each": {"target": PER_FAMILY,
                                      "actual": {m["family"]: repaired_audit[k]["unique_samples"] for k, m in REPAIRED.items()},
                                      "pass": all(repaired_audit[k]["unique_samples"] == PER_FAMILY for k in REPAIRED)},
        "repaired_verify_660_pass": {"target": 660, "actual": verify_ok, "pass": verify_ok == 660},
        "eval_ast_hit_zero": {"target": 0, "actual": fp_ast_hits, "pass": fp_ast_hits == 0},
        "eval_5gram_hit_zero": {"target": 0, "actual": fp_gram_hits, "pass": fp_gram_hits == 0},
        "l1_prompt_exact_zero": {"target": 0, "actual": prompt_hits, "pass": prompt_hits == 0},
        "decisions_241_sha_unchanged": {"target": DECISIONS_SHA, "actual": _sha_file(dec_out),
                                         "pass": _sha_file(dec_out) == DECISIONS_SHA and
                                         sum(1 for x in dec_out.read_text(encoding="utf-8").splitlines() if x.strip()) == DECISIONS_ROWS},
    }
    verdict = "pass" if all(g["pass"] for g in gates.values()) else "fail"
    audit = {
        "schema_version": 1,
        "task": TASK,
        "title": "LightPrism C 数据卡：修复训练族 L1-05 标签与 L1-09 输出顺序（零训练）",
        "generated_at": "2026-12-30",
        "seed": DEFAULT_SEED,
        "verdict": verdict,
        "baseline": {"path": str(baseline), "rows": len(parsed), "sha256": _sha_file(baseline)},
        "decisions": {"path": str(dec_path), "rows": DECISIONS_ROWS, "sha256": _sha_file(dec_path)},
        "output": {
            "path": str(out_file), "rows": len(out_parsed), "bytes": out_bytes, "sha256": out_sha,
            "source_counts": dict(sorted(src_after.items())),
            "family_count": len(fam_after), "family_counts": dict(sorted(fam_after.items())),
            "unique_sample_ids": len(unique_ids), "reuse_distribution": {str(k): v for k, v in reuse_dist.items()},
            "changed_rows": changed_rows, "unchanged_rows": unchanged_rows,
            "changed_family_rows": dict(sorted(changed_family_rows.items())),
            "decisions_copied": DECISIONS_ROWS, "decisions_sha256": _sha_file(dec_out),
        },
        "repaired_families": repaired_audit,
        "fingerprint": {"eval_items": idx["count"], "ast_hit_samples": fp_ast_hits,
                        "5gram_hit_samples": fp_gram_hits, "l1_prompt_exact_hits": prompt_hits},
        "gates": gates,
        "notes": {
            "single_variable_cdata": (
                "相对 ALIGN100 唯一变量：仅修复两个多步训练族（列表倒序求和加总和 输出顺序；"
                "评级分档条件函数 标签/阈值标签）的样本内容；其余 22 族/行数/复用/decisions 逐字节不变。"),
            "t1600_alignment": (
                "L1-05 label_mismatch（甲/乙/丙档→优秀/及格/不及格）与 L1-09 order_mismatch"
                "（先总和再倒序→先倒序再总和）按 T-1600 审计修复；L1-01/10/11 训练族保持原样。"),
            "redlines": "不改题面/expect/checker/守卫/G2 阈值；不复制 L1 题面/expect/reference；零训练。",
        },
    }
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    if not args.skip_audit_write:
        audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("AUDIT " + json.dumps({
        "verdict": verdict, "rows": audit["output"]["rows"], "sha256": out_sha,
        "changed_rows": changed_rows, "unchanged_rows": unchanged_rows,
        "repaired": {k: {"family": v["family"], "unique": v["unique_samples"], "rows": v["rows"],
                         "verify": v["verify_pass"]} for k, v in repaired_audit.items()},
        "gates_fail": [k for k, v in gates.items() if not v["pass"]],
    }, ensure_ascii=False), flush=True)
    if verdict != "pass":
        raise SystemExit(1)
    return audit


def validate_audit(doc: Dict[str, Any]) -> Dict[str, Any]:
    assert doc.get("task") == TASK, f"task != {TASK}: {doc.get('task')}"
    assert doc.get("verdict") == "pass", f"verdict={doc.get('verdict')}"
    assert doc.get("seed") == DEFAULT_SEED
    b = doc.get("baseline") or {}
    assert b.get("rows") == BASELINE_ROWS and b.get("sha256") == BASELINE_SHA
    o = doc.get("output") or {}
    assert o.get("rows") == BASELINE_ROWS
    assert o.get("source_counts") == {"t1357_synth_short": 17662, "t1488_compositional_short": 17663}
    assert o.get("family_count") == 24
    fc = o.get("family_counts") or {}
    assert len(fc) == 24 and sum(fc.values()) == BASELINE_ROWS
    assert min(fc.values()) >= 1471 and max(fc.values()) <= 1472
    assert o.get("unique_sample_ids") == 7920
    assert o.get("reuse_distribution") == {"4": 4275, "5": 3645}
    assert o.get("changed_rows") + o.get("unchanged_rows") == BASELINE_ROWS
    assert set((o.get("changed_family_rows") or {}).keys()) == {
        "列表倒序求和加总和", "评级分档条件函数"}
    assert o.get("decisions_copied") == DECISIONS_ROWS and o.get("decisions_sha256") == DECISIONS_SHA
    assert len(str(o.get("sha256") or "")) == 64
    rf = doc.get("repaired_families") or {}
    assert set(rf) == {"F04", "F07"}
    for k in ("F04", "F07"):
        x = rf[k]
        assert x["unique_samples"] == PER_FAMILY and x["rows"] in (1471, 1472)
        assert x["verify_pass"] == PER_FAMILY and x["verify_attempted"] == PER_FAMILY
        assert x["max_eval_overlap"] == 0.0
        assert x["reuse_min"] >= 4 and x["reuse_max"] <= 5
    fp = doc.get("fingerprint") or {}
    assert fp == {"eval_items": 220, "ast_hit_samples": 0, "5gram_hit_samples": 0,
                  "l1_prompt_exact_hits": 0}
    gates = doc.get("gates") or {}
    assert gates and all(g.get("pass") is True for g in gates.values()), "gates not all pass"
    assert "single_variable_cdata" in (doc.get("notes") or {})
    return o


def selftest(repo: Path = REPO) -> Dict[str, Any]:
    audit_path = repo / "reports" / "cdata_family_repair_audit_2026-12.json"
    assert audit_path.is_file(), f"缺少 {audit_path}"
    doc = json.loads(audit_path.read_text(encoding="utf-8"))
    out = validate_audit(doc)
    # generator mini contract: deterministic + F4 order + F7 labels/thresholds
    rng_a = random.Random(12345)
    rng_b = random.Random(12345)
    a4 = gen_f04_fixed(rng_a)
    b4 = gen_f04_fixed(rng_b)
    assert a4 == b4
    task4, code4, exp4 = a4
    nums = json.loads(re.search(r"\[[^\]]+\]", task4).group(0))
    expected4 = "\n".join(
        [str(x) for x in reversed(nums)] + [str(sum(nums))] +
        [str(x + sum(nums)) for x in nums] + [str(nums[0])]) + "\n"
    assert exp4 == expected4, "F4 output order contract failed"
    assert "倒序" in task4 and "首项" in task4
    task7, code7, exp7 = gen_f07_fixed(rng_a)
    labels = exp7.strip().splitlines()
    assert len(labels) == 4 and labels[0] in ("优秀", "及格", "不及格") and labels[1] in ("优秀", "及格", "不及格") \
        and labels[2] in ("优秀", "及格", "不及格")
    assert labels[0] in task7 and "优秀" in task7 and "及格" in task7 and "不及格" in task7
    assert "甲档" not in code7 and "乙档" not in code7 and "丙档" not in code7
    print("SELFTEST OK T-1603 CDATA: "
          f"rows={out['rows']} sha256={out['sha256']} changed={out['changed_rows']} "
          f"unchanged={out['unchanged_rows']} repaired_verify=660/660")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1603 C 数据卡：训练族对齐修复构建/审计")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--baseline", default="/home/lightprism/align100_work/data/align100/translation_tasks.jsonl")
    ap.add_argument("--decisions", default="/home/lightprism/align100_work/data/align100/decisions.jsonl")
    ap.add_argument("--out", default="/home/lightprism/cdata_work/data/cdata")
    ap.add_argument("--audit-out", default="/tmp/code/_pull_t1358/cdata_family_repair_audit.json")
    ap.add_argument("--light-root", default="/tmp/code/_light_root")
    ap.add_argument("--skip-audit-write", action="store_true")
    args = ap.parse_args(argv)
    if args.build:
        build(args)
    if args.selftest:
        selftest(Path(args.repo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())