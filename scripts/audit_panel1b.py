#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1882：面板 1b 自由生成零决策审计（静态 prompt/format/constrain 审查 + 可选 C500 受控对比）。

设计：
* 静态部分只读仓库文件并计算 sha256，不依赖 torch/GPU；
* C500 部分（--run-c500）加载已持久化 MIX2 slim，对 L1 前 N 题做「原始 prompt」vs
  「明确要求先输出 `<D:...>` 决策 token 再输出代码」受控对比，记录决策 token 命中率、
  生成总 token、首个生成 token/类型与失败原因；绝不改 checker/题面/G2 阈值；
* C500 不可用时报告明确写 blocked，不伪造任何实测数字。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(REPO / "src"), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TASK_ID = "T-1882"
EXPECTED_SLIM_SHA256 = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"
EXPECTED_L1_SHA256 = "512b529abb678101c1d677aa66ea5494861df402351219c34632024637d6a9ca"
EXPECTED_DECISIONS_PROBE_SHA256 = "ba323359cab5f29e318d927b55b7e7b29c553347d00a3b74eb0202c3e9e9ea13"
PROBE_N = 30
DECISION_TOKEN_RE = re.compile(r"<D:([A-Za-z_]+)=([A-Za-z0-9_]+)>")
VCODE_RE = re.compile(r"<V:([^>]+)>")
CODE_RE = re.compile(r"<CODE>(.*?)</CODE>", re.S)
EXPLICIT_INSTRUCTION = (
    "\n请先输出至少一条决策 token（格式 <D:点=选项>，例如 <D:EDIT=PATCH>），"
    "再输出 <CODE>...</CODE> 代码和 <V:...> 验证。"
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _grep_lines(path: Path, patterns: Sequence[str], limit: int = 4) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines, 1):
        if any(pat in line for pat in patterns):
            out.append({"line": i, "text": line.strip()})
            if len(out) >= limit:
                break
    return out


def static_audit(repo: Path = REPO, *, diag_override: Optional[Path] = None) -> Dict[str, Any]:
    """静态分析 panel1b 生成入口/prompt/format/constrain 与训练序列模板。"""
    diag_c500 = repo / "scripts" / "run_diag_c500.py"
    l1_path = repo / "data" / "eval" / "ladder" / "L1.json"
    dec_path = repo / "data" / "runtime" / "decisions_probe_balanced.jsonl"
    train_demo = repo / "src" / "lightprism" / "demo" / "train_demo.py"
    tokenizer = repo / "src" / "lightprism" / "tokenizer.py"
    pair_builder = repo / "scripts" / "build_repair_pairs.py"
    smoke_path = repo / "data" / "eval" / "repair_pairs_smoke.jsonl"
    infer_demo = repo / "src" / "lightprism" / "demo" / "infer_demo.py"

    sources: Dict[str, Any] = {}

    def _rec(name: str, p: Path) -> None:
        if p.is_file():
            sources[name] = {"path": str(p.relative_to(repo)).replace("\\", "/"),
                             "sha256": sha256_file(p), "bytes": p.stat().st_size}
        else:
            sources[name] = {"path": str(p), "missing": True}

    for name, p in (("run_diag_c500.py", diag_c500), ("L1.json", l1_path),
                    ("decisions_probe_balanced.jsonl", dec_path),
                    ("train_demo.py", train_demo), ("tokenizer.py", tokenizer),
                    ("build_repair_pairs.py", pair_builder),
                    ("repair_pairs_smoke.jsonl", smoke_path),
                    ("infer_demo.py", infer_demo)):
        _rec(name, p)

    l1_tasks = _load_json(l1_path) if l1_path.is_file() else []
    dec_rows = _load_jsonl(dec_path) if dec_path.is_file() else []
    smoke_rows = _load_jsonl(smoke_path) if smoke_path.is_file() else []

    panel1b_code = _grep_lines(diag_c500, [
        "def run_probe_eval", "prompt = str(task.get(\"prompt\")",
        "gen.generate(prompt", "def _load_generator",
        "constrain_structure=True", "force_structure=True", "max_blank_tokens=2",
        "max_same_token_run=0", "stop_after_validation",
        "DECODE_PROTOCOL = {", "\"max_new_tokens\": 480",
    ], limit=24)
    tokenizer_code = _grep_lines(tokenizer, [
        "def allowed_next", "if in_task:", "if in_code:",
        "# </TASK> / <D:…> / <V:…> 之后", "free_decisions = [i for i in all_decisions",
        "return sorted(free_decisions + [st[\"<CODE>\"]])",
    ], limit=12)
    infer_demo_code = _grep_lines(infer_demo, [
        "def generate(self, task", "self.core.generate(task)",
        "prompt_len = 1 + len(self.vocab.encode(task)) + 1",
        "def _force_structural_progress", "_only_allow",
    ], limit=12)
    train_demo_code = _grep_lines(train_demo, [
        "def render_decision_sequence", "def render_pair_sequence",
        "prefix = \"\" if prompt_style", "f\"{prefix}<TASK>{task}</TASK>\\n\"",
        "f\"{body}\\n\"", "f\"<CODE>\\n{source}\\n</CODE>\\n\"",
    ], limit=12)
    pair_code = _grep_lines(pair_builder, [
        "def render_pair_sequence", "lines: List[str] = [f\"<TASK>{rec['task']}</TASK>\"]",
        "PRE_DECISIONS", "ON_FAIL_DECISIONS",
    ], limit=10)

    prompts_with_decision_instruction = sum(
        1 for t in l1_tasks if ("<D:" in str(t.get("prompt") or "") or "决策" in str(t.get("prompt") or ""))
    )
    l1_prompt_keys = sorted({k for t in l1_tasks for k in (t.keys() if isinstance(t, dict) else [])})
    dec_prompt_with_decision_token = sum(1 for r in dec_rows if r.get("decision_tokens"))
    smoke_with_decision = sum(1 for r in smoke_rows if "<D:" in str(r.get("sequence_marked") or ""))

    # 训练模板事实：决策/配对序列在 </TASK> 后有换行，紧接 <D:...>
    train_decision_prefix = "f\"{prefix}<TASK>{task}</TASK>\\n\""
    train_demo_text = train_demo.read_text(encoding="utf-8") if train_demo.is_file() else ""
    train_decision_has_newline_before_d = train_decision_prefix in train_demo_text and "f\"{body}\\n\"" in train_demo_text
    pair_text = pair_builder.read_text(encoding="utf-8") if pair_builder.is_file() else ""
    pair_task_then_decisions = "f\"<TASK>{rec['task']}</TASK>\"" in pair_text and "PRE_DECISIONS" in pair_text
    tokenizer_text = tokenizer.read_text(encoding="utf-8") if tokenizer.is_file() else ""
    state_after_task_allows_code = (
        "free_decisions + [st[\"<CODE\"]" in tokenizer_text
        or "free_decisions + [st[\"<CODE>\"]]" in tokenizer_text
    )

    # 已公开的 MIX2 基线实测（静态只引用报告中的已有数字，不重算成新实测）
    baseline_panel1b = None
    baseline_diag_path = diag_override or (repo / "reports" / "diag_l1_breakdown_2027-01.json")
    if baseline_diag_path.is_file():
        try:
            d = json.loads(baseline_diag_path.read_text(encoding="utf-8"))
            p = (d.get("panels") or {}).get("1b_decision_free_generation") or {}
            baseline_panel1b = {
                "source": str(baseline_diag_path),
                "source_sha256": sha256_file(baseline_diag_path),
                "n": p.get("n"), "total_tokens": p.get("total_tokens"),
                "decision_token_count": p.get("decision_token_count"),
                "decision_density_pooled": p.get("decision_density_pooled"),
                "per_task": p.get("per_task"),
            }
        except Exception:  # noqa: BLE001
            baseline_panel1b = None

    static_findings = {
        "panel1b_entry": {
            "generator": "scripts/run_diag_c500.py::run_probe_eval",
            "prompt_construction": "<TASK> + task['prompt'] + </TASK>（gen.generate(prompt) 内部包装，无额外决策指令）",
            "decoding": {"max_new_tokens": 480, "decoding": "greedy", "temperature": 0.0,
                         "constrain_structure": True, "force_structure": True,
                         "max_blank_tokens": 2, "max_same_token_run": 0,
                         "stop_after_validation": True},
            "probe_source": "data/eval/ladder/L1.json 前 30 题（不是 decisions_probe_balanced）",
            "code_evidence": panel1b_code,
        },
        "l1_prompt_audit": {
            "n_tasks": len(l1_tasks), "field_keys": l1_prompt_keys,
            "prompts_with_decision_instruction": prompts_with_decision_instruction,
            "prompts_with_literal_decision_token": sum(1 for t in l1_tasks if "<D:" in str(t.get("prompt") or "")),
            "first_prompt_excerpt": str(l1_tasks[0].get("prompt") or "")[:160] if l1_tasks else "",
        },
        "decisions_probe_audit": {
            "n_rows": len(dec_rows),
            "rows_with_decision_tokens": dec_prompt_with_decision_token,
            "role": "仅用于面板 1a teacher-forced 决策预测；面板 1b 不读取此文件",
            "note": "1a 是给完整决策序列上下文逐点判选项；与 1b 从裸任务自由生成不是同一信息条件",
        },
        "training_template_audit": {
            "decision_sequence_uses_task_then_newline_then_decision": bool(train_decision_has_newline_before_d),
            "pair_sequence_uses_task_then_decisions_then_code": bool(pair_task_then_decisions),
            "smoke_rows_with_decision_in_sequence": smoke_with_decision,
            "smoke_rows": len(smoke_rows),
            "train_demo_code_evidence": train_demo_code,
            "pair_builder_code_evidence": pair_code,
        },
        "constrain_state_machine_audit": {
            "after_task_allows_decisions_and_code": bool(state_after_task_allows_code),
            "whitelist_rule": "</TASK> / <D:…> / <V:…> 之后允许『尚未出现的决策 token』与 <CODE>；"
                              "force_structure 用白名单 _only_allow，既不强制先决策，也允许直接选 <CODE>",
            "allows_free_text_after_task": False,
            "max_blank_tokens": 2,
            "tokenizer_code_evidence": tokenizer_code,
            "infer_demo_code_evidence": infer_demo_code,
        },
    }

    root_cause_categories = [
        {
            "category": "prompt_not_requesting_decisions",
            "status": "static_confirmed",
            "evidence": f"L1 共 {len(l1_tasks)} 题，prompt 含决策指令/字面 <D: 的题数为 "
                        f"{prompts_with_decision_instruction}/"
                        f"{sum(1 for t in l1_tasks if '<D:' in str(t.get('prompt') or ''))}；"
                        "panel1b 直接把 task['prompt'] 喂给 gen.generate，无任何『先输出 <D:...>』要求。",
        },
        {
            "category": "generation_constraint_does_not_force_decision_first",
            "status": "static_confirmed",
            "evidence": "tokenizer.allowed_next 在 </TASK> 后返回全部未出现决策 token + <CODE>；"
                        "infer_demo._force_structural_progress 只做白名单 _only_allow，"
                        "不会在 </TASK> 后强制先出决策；因此模型第一步若选 <CODE>，"
                        "进入 <CODE> 状态后只能输出 </CODE>，决策 token 被状态机挡住，必然 0 决策。",
        },
        {
            "category": "training_missing_or_distribution_mismatch",
            "status": "hypothesis_requires_measurement",
            "evidence": "训练模板确实含 <TASK>task</TASK>\\n<D:...>... 的决策/配对序列"
                        f"（decision_newline={bool(train_decision_has_newline_before_d)}, "
                        f"pair_task_then_decisions={bool(pair_task_then_decisions)}, "
                        f"smoke_with_decision={smoke_with_decision}/{len(smoke_rows)}），"
                        "但 MIX2 训练混合中普通 task→<CODE> 样本也很多；"
                        "L1 题面自由生成时首个 allowed 控制 token 的分布是否偏向 <CODE> 需实机 logits 验证。",
        },
        {
            "category": "probability_low_at_first_allowed_token",
            "status": "hypothesis_requires_measurement",
            "evidence": "teacher-forced 1a 准确率 0.8668 是在已给出前序上下文的决策序列上测的；"
                        "自由生成首 token 没有决策上下文，概率是否低需 C500 受控对比（原始 vs 明确要求）记录。",
        },
    ]

    fixes = [
        {"priority": "P0", "action": "评测 prompt 显式要求先输出决策/验证再输出代码（不改题面/checker/G2 阈值，仅改变评估输入），"
                                    "作为受控对比的 experimental arm；观察决策 token 命中率是否从 0 变正。"},
        {"priority": "P0", "action": "在诊断解码器加『</TASK> 后至少先输出 1 条合法 <D:...>』的约束开关（仅诊断用，默认关闭），"
                                    "区分『模型不想出决策（概率问题）』与『状态机允许跳过决策（约束问题）』。"},
        {"priority": "P1", "action": "若受控对比证明 prompt 可唤醒决策，则在下一单变量预注册中把『自由生成训练/评测任务模板统一为 "
                                    "TASK → 决策 → CODE → V』列为候选变量；否则优先补数据/课程，不直接改 G2 阈值。"},
        {"priority": "P1", "action": "保留 1a teacher-forced 与 1b free-generation 双面板口径，不把 1a 0.8668 当成自由生成能力。"},
    ]

    conclusion = {
        "primary_root_cause": "prompt_not_requesting_decisions + generation_constraint_not_forcing_decision_first",
        "summary": "静态可确认：panel1b 的 prompt 是纯任务文本、没有要求输出 <D:...>；"
                   "约束状态机在 </TASK> 后允许直接选 <CODE>，一旦模型首 token 选 <CODE>，"
                   "后续状态只允许 </CODE>，决策 token 在结构上不可能再出现。"
                   "训练/概率因素（数据占比、首 token logit 偏低）尚需 C500 受控对比实测，不写成已证实。",
        "not_claimed": ["不把静态推测写成实测", "不声称已修改 checker/题面/阈值", "不声称 950M 已解锁"],
    }

    return {
        "schema_version": 1,
        "task": TASK_ID,
        "sources": sources,
        "static_findings": static_findings,
        "baseline_existing_measurement": baseline_panel1b,
        "root_cause_categories": root_cause_categories,
        "conclusion": conclusion,
        "fix_recommendations": fixes,
        "measurement": None,
        "measurement_status": "not_run_static_only",
    }


def _safe_first_token(gen, out: Mapping[str, Any]) -> Dict[str, Any]:
    ids = [int(x) for x in (out.get("ids") or [])]
    if not ids:
        return {"token": "", "kind": "none"}
    tid = ids[0]
    try:
        tok = gen.core.tokenizer
        kind = tok.kind_of(tid)
        if kind != "text":
            text = tok._text_of(tid)
        else:
            text = "".join(tok.decode_tokens([tid]))
        return {"token": text, "kind": kind}
    except Exception:  # noqa: BLE001
        return {"token": str(tid), "kind": "unknown"}


def _classify_failure(text: str, out: Mapping[str, Any], decisions: int) -> List[str]:
    reasons: List[str] = []
    if decisions == 0:
        reasons.append("no_decision_token")
    if not CODE_RE.search(text or ""):
        reasons.append("no_code_block")
    elif not (CODE_RE.search(text or "").group(1).strip()):
        reasons.append("empty_code")
    if not out.get("structure_ok"):
        reasons.append("structure_invalid")
    if out.get("truncated"):
        reasons.append("truncated")
    if not VCODE_RE.search(text or ""):
        reasons.append("no_validation_token")
    return reasons or ["ok"]


def run_probe_comparison(gen, tasks: Sequence[Mapping[str, Any]], *, n: int = PROBE_N,
                         max_new_tokens: int = 480) -> Dict[str, Any]:
    """受控对比：原始 prompt vs 显式要求先决策再代码 prompt（同一模型、同一 480 步贪心协议）。"""
    sel = list(tasks)[:n]
    variants = {"raw": lambda p: p, "explicit_decision_instruction": lambda p: p + EXPLICIT_INSTRUCTION}
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for variant, make_prompt in variants.items():
        for task in sel:
            prompt = make_prompt(str(task.get("prompt") or ""))
            out = gen.generate(prompt, max_new_tokens=max_new_tokens)
            text = str(out.get("text") or "")
            ids = [int(x) for x in (out.get("ids") or [])]
            decs = DECISION_TOKEN_RE.findall(text)
            first = _safe_first_token(gen, out)
            rows.append({
                "variant": variant,
                "id": task.get("id"),
                "prompt_chars": len(prompt),
                "total_tokens": len(ids),
                "decision_tokens": len(decs),
                "decision_token_list": [f"<D:{p}={o}>" for p, o in decs],
                "has_decision_token": bool(decs),
                "has_code_block": bool(CODE_RE.search(text)),
                "empty_code": not bool(CODE_RE.search(text) and CODE_RE.search(text).group(1).strip()),
                "has_validation_token": bool(VCODE_RE.search(text)),
                "structure_ok": bool(out.get("structure_ok")),
                "truncated": bool(out.get("truncated")),
                "first_generated_token": first.get("token"),
                "first_generated_kind": first.get("kind"),
                "failure_reasons": _classify_failure(text, out, len(decs)),
                "generated_text": text,
            })
    summary: Dict[str, Any] = {}
    for variant in variants:
        vr = [r for r in rows if r["variant"] == variant]
        total_tokens = sum(r["total_tokens"] for r in vr)
        dec_total = sum(r["decision_tokens"] for r in vr)
        tasks_with_dec = sum(1 for r in vr if r["has_decision_token"])
        first_counts: Dict[str, int] = {}
        for r in vr:
            key = f"{r['first_generated_kind']}:{r['first_generated_token']}"
            first_counts[key] = first_counts.get(key, 0) + 1
        failures: Dict[str, int] = {}
        for r in vr:
            for why in r["failure_reasons"]:
                failures[why] = failures.get(why, 0) + 1
        summary[variant] = {
            "n": len(vr),
            "total_tokens": total_tokens,
            "decision_token_count": dec_total,
            "tasks_with_decision_tokens": tasks_with_dec,
            "decision_token_hit_rate": (tasks_with_dec / len(vr)) if vr else None,
            "decision_density_pooled": (dec_total / total_tokens) if total_tokens else None,
            "first_generated_token_counts": first_counts,
            "failure_reason_counts": failures,
            "empty_code": sum(1 for r in vr if r["empty_code"]),
            "structure_ok": sum(1 for r in vr if r["structure_ok"]),
        }
    return {
        "status": "measured",
        "protocol": {"n": len(sel), "max_new_tokens": max_new_tokens, "decoding": "greedy",
                     "constrain_structure": True, "force_structure": True,
                     "max_blank_tokens": 2, "max_same_token_run": 0,
                     "explicit_instruction": EXPLICIT_INSTRUCTION},
        "summary": summary,
        "rows": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }


def render_markdown(doc: Mapping[str, Any]) -> str:
    sf = doc["static_findings"]
    lines = [
        "# 面板 1b 自由生成零决策审计（2027-01d / T-1882）",
        "",
        "## 结论",
        "",
        f"**主根因（静态可确认）**：{doc['conclusion']['primary_root_cause']}。",
        "",
        doc["conclusion"]["summary"],
        "",
        "**未声称**：" + "；".join(doc["conclusion"]["not_claimed"]) + "。",
        "",
        "## 静态审计证据",
        "",
        f"- panel1b 入口：`{sf['panel1b_entry']['generator']}`；prompt 构造：{sf['panel1b_entry']['prompt_construction']}；"
        f"解码：`{json.dumps(sf['panel1b_entry']['decoding'], ensure_ascii=False)}`。",
        f"- L1 题面：n={sf['l1_prompt_audit']['n_tasks']}，含决策指令/字面 `<D:` 的题数="
        f"{sf['l1_prompt_audit']['prompts_with_decision_instruction']}/"
        f"{sf['l1_prompt_audit']['prompts_with_literal_decision_token']}。",
        f"- `decisions_probe_balanced.jsonl`：n={sf['decisions_probe_audit']['n_rows']}，"
        f"带决策 token 的记录={sf['decisions_probe_audit']['rows_with_decision_tokens']}；{sf['decisions_probe_audit']['role']}。",
        f"- 训练模板：决策序列 `</TASK>\\n<D:...>`={sf['training_template_audit']['decision_sequence_uses_task_then_newline_then_decision']}；"
        f"配对序列 TASK→决策→CODE={sf['training_template_audit']['pair_sequence_uses_task_then_decisions_then_code']}；"
        f"smoke 带决策={sf['training_template_audit']['smoke_rows_with_decision_in_sequence']}/{sf['training_template_audit']['smoke_rows']}。",
        f"- 约束状态机：{sf['constrain_state_machine_audit']['whitelist_rule']}（after_task_allows_decisions_and_code="
        f"{sf['constrain_state_machine_audit']['after_task_allows_decisions_and_code']}，"
        f"max_blank_tokens={sf['constrain_state_machine_audit']['max_blank_tokens']}）。",
        "",
    ]
    bm = doc.get("baseline_existing_measurement")
    if bm:
        lines += [
            "## 已有公开基线（沿用报告数字，不当作本次新测）",
            "",
            f"- 来源：`{bm.get('source')}`（sha256 `{bm.get('source_sha256')}`）",
            f"- panel1b：n={bm.get('n')}，total_tokens={bm.get('total_tokens')}，"
            f"decision_token_count={bm.get('decision_token_count')}，"
            f"decision_density_pooled={bm.get('decision_density_pooled')}。",
            "",
        ]
    lines += [
        "## 根因分类",
        "",
        "| 分类 | 状态 | 证据 |",
        "| --- | --- | --- |",
    ]
    for c in doc["root_cause_categories"]:
        ev = str(c["evidence"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{c['category']}` | {c['status']} | {ev} |")
    lines += ["", "## 修复建议", ""]
    for f in doc["fix_recommendations"]:
        lines.append(f"- **{f['priority']}**：{f['action']}")
    lines += ["", "## C500 受控对比（原始 prompt vs 明确要求先决策再代码 prompt）", ""]
    m = doc.get("measurement")
    if not isinstance(m, Mapping) or m.get("status") != "measured":
        lines += [
            f"- 状态：**blocked / 未测量**（{doc.get('measurement_status') or 'not_run_static_only'}）。",
            "- 原因：本轮 C500 spec333 任务排队/尚未取得可用于 30 条探针对比的实机测量；不伪造数字，不切 V100/高价卡。",
            "- 复现命令（C500 spec333 容器内）：`python scripts/audit_panel1b.py --run-c500 --checkpoint /workspace/work/MIX2_best.pt "
            "--light-root /workspace/light_root --measurement-out /workspace/work/panel1b_measurement.json`。",
        ]
    else:
        lines += [
            f"- 状态：**measured**（n={m.get('protocol', {}).get('n')}，elapsed={m.get('elapsed_s')}s）。",
            f"- 协议：`{json.dumps(m.get('protocol', {}), ensure_ascii=False)}`",
            "",
            "| 变体 | n | 总 token | 决策 token 数 | 出现决策任务数 | 命中率 | 首 token 计数 | 失败原因 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
        for variant, s in (m.get("summary") or {}).items():
            lines.append(
                f"| `{variant}` | {s['n']} | {s['total_tokens']} | {s['decision_token_count']} | "
                f"{s['tasks_with_decision_tokens']} | {s['decision_token_hit_rate']} | "
                f"{json.dumps(s['first_generated_token_counts'], ensure_ascii=False)} | "
                f"{json.dumps(s['failure_reason_counts'], ensure_ascii=False)} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-1882 panel1b zero-decision audit")
    ap.add_argument("--out-json", default=str(REPO / "reports" / "panel1b_zero_decision_audit_2027-01d.json"))
    ap.add_argument("--out-md", default=str(REPO / "reports" / "panel1b_zero_decision_audit_2027-01d.md"))
    ap.add_argument("--measurement", default="", help="已有 C500 测量 JSON（--measurement-out 产物）")
    ap.add_argument("--measurement-out", default="", help="--run-c500 时写的 measurement JSON")
    ap.add_argument("--run-c500", action="store_true")
    ap.add_argument("--checkpoint", default=str(REPO / "MIX2_best.pt"))
    ap.add_argument("--light-root", default="")
    ap.add_argument("--probe-n", type=int, default=PROBE_N)
    ap.add_argument("--max-new-tokens", type=int, default=480)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)

    doc = static_audit()
    if args.run_c500:
        from lightprism.demo.infer_demo import load_demo_generator

        ckpt = Path(args.checkpoint)
        if not ckpt.is_file():
            raise SystemExit(f"checkpoint missing: {ckpt}")
        if sha256_file(ckpt) != EXPECTED_SLIM_SHA256:
            raise SystemExit("MIX2 slim sha256 mismatch; refuse to measure")
        tasks = _load_json(REPO / "data" / "eval" / "ladder" / "L1.json")
        gen = load_demo_generator(str(ckpt), max_new_tokens=args.max_new_tokens, device=args.device,
                                  constrain_structure=True, mask_empty_slots=True,
                                  force_structure=True, max_blank_tokens=2, max_same_token_run=0)
        m = run_probe_comparison(gen, tasks, n=args.probe_n, max_new_tokens=args.max_new_tokens)
        m["checkpoint"] = {"path": str(ckpt), "file_sha256": sha256_file(ckpt)}
        if args.measurement_out:
            Path(args.measurement_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.measurement_out).write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n",
                                                  encoding="utf-8")
        doc["measurement"] = m
        doc["measurement_status"] = "measured"
    elif args.measurement:
        mp = Path(args.measurement)
        m = json.loads(mp.read_text(encoding="utf-8"))
        doc["measurement"] = m
        doc["measurement_status"] = "measured"
        doc["measurement_source"] = {"path": str(mp), "sha256": sha256_file(mp)}
    if args.write:
        pj = Path(args.out_json)
        pm = Path(args.out_md)
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        pm.write_text(render_markdown(doc), encoding="utf-8")
    print(json.dumps({"out_json": args.out_json, "measurement_status": doc["measurement_status"]},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
