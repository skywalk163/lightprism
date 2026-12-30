# -*- coding: utf-8 -*-
"""T-0332 / T-0347：demo 3.4M checkpoint 训练管线。

## 这张卡解决什么

T-0330 产出 4096 实词表，T-0331 固定模型核（d=192 / L=6 / H=6），T-0333 产出
SFT 任务集。T-0332 把三者接成 50 步的最小闭环；T-0347 在它之上做三件事：

1. **统一数据目录** ``data/unified/``：词表、SFT、决策日志、对照语料、代码语料
   快照都放一处，训练与 ``train_openi.py`` 都从这里读。目录里有 ``manifest.json``
   记录计数、去重与 ``light ai check`` 通过率。
2. **合并真实对照语料与真标签**：``light/tools/ai_copilot/sft_dataset.jsonl``
   （Python↔光明平行对 / 光明工程体）每条都过一次 ``light ai check`` 取真值背书；
   决策 / 验证标签只用 ``data/runtime/decisions.jsonl``（T-0346）的真实运行日志。
3. **跑够步数**：lr schedule 按总步数重设（不再让 50 步余弦把大半训练压在低 lr），
   每步记 train loss，每 N 步记 val loss，并给出过拟合起始步。

## 数据口径（可复现，不编造）

* **代码语料**：``data/corpus`` 索引里 ``kept=true`` 的上游 ``.light`` 文件；优先读
  ``data/unified/corpus.jsonl`` 快照（跨机一致），没有快照再按 ``--light-root`` 读原文件。
* **SFT 任务集**：``json_tasks.jsonl`` + ``code_tasks.jsonl``，沿用
  ``<FORMAT>json|code</FORMAT> <TASK>…</TASK> <CODE>…</CODE> <V:PASS>`` 渲染。
* **翻译对照**：``<FORMAT>translate</FORMAT> <TASK>…</TASK> <CODE>Python</CODE>
  <CODE>光明</CODE> <V:PASS>``；工程体用 ``<FORMAT>light</FORMAT>``。
* **运行时决策**：``<FORMAT>runtime</FORMAT> <TASK>…</TASK>`` + 真实
  ``<D:…>`` 逐行 + ``<CODE>源码</CODE>`` + 真实 ``<V:…>``。

丢失权重（loss weight）：文本 token=1.0，结构 / 决策 / 验证 token 默认 **3.0**
（``--control-weight``）。SFT 与翻译样本按 ``--sft-repeat`` / ``--translate-repeat``
重复进流，真实决策序列按 ``--decision-repeat`` 重复，把控制 token 占比抬到 1% 量级。
报告里同时给 raw（去重后）与 weighted（进流后）两个口径。

## 用法

```
PYTHONPATH=src python -m lightprism.demo.train_demo --build-unified
PYTHONPATH=src python -m lightprism.demo.train_demo \
    --config configs/demo-3m.json --steps 3000 --smoke
```

## 诚实边界

* 决策 / 验证类别只保留日志里真出现过的组合，不硬凑 7 决策点 / 8 验证码。
* 小模型 / CPU 训练只承诺「决策 token 可学、翻译格式对齐」，不承诺端到端创作。
* ``--build-unified`` 调 ``light ai check`` 取真值；上游不在场时只跳过对照语料，
  绝不伪造通过记录。

## T-0576：数据形态红线

T-0573 的 36 条评测暴露出「无脑生成 ``<V:PASS>`` / 空代码 / 控制 token 挤占」，
数据侧四条红线由本模块在**构建期**拦住（不是训练后再看指标）：

1. **PASS 条件化**：``<V:…>`` 只由真实证据推导（``light ai check`` 结果、
   ``json.loads`` 实跑、运行时决策日志），渲染函数不再写死 ``<V:PASS>``；
   没证据的样本直接不产出，绝不「先给 PASS 再说」。
2. **去重复**：不再用 ``decision_repeat=30`` 抬占比，改按 token 预算配比，
   任意样本单 epoch 最多出现 :data:`MAX_SAMPLE_REPEAT`（2）次。
3. **控制 token 归位**：``<CODE>…</CODE>`` / ``<LIGHT>…`` 体内出现结构 / 决策 /
   验证 token 视为构建失败（:func:`control_tokens_in_code`）。
4. **错误样本与去污染**：错误样本必须带真实诊断码与原始报错文本；与 36 条旧
   评测集做 5-gram + 骨架重合检查，命中的剔除并列清单。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

#: 仓库根：src/lightprism/demo/train_demo.py → parents[3]
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
UNIFIED_DIR = DATA_DIR / "unified"
VOCAB_PATH = DATA_DIR / "vocab_4096.json"
CORPUS_INDEX = DATA_DIR / "corpus" / "index.jsonl"
CORPUS_DIR = DATA_DIR / "corpus"
SFT_JSON = DATA_DIR / "sft" / "json_tasks.jsonl"
SFT_CODE = DATA_DIR / "sft" / "code_tasks.jsonl"
SFT_ERR = DATA_DIR / "sft" / "err_tasks.jsonl"
DECISIONS_LOG = DATA_DIR / "runtime" / "decisions.jsonl"
DEFAULT_OUT = ROOT / "checkpoints" / "demo-3m"

#: 上游 light 仓默认位置。可用 --light-root / LIGHT_ROOT 覆盖。
DEFAULT_LIGHT_ROOT = Path(
    os.environ.get("LIGHT_ROOT")
    or str(ROOT.parent / "light")
)

#: 对照语料在 light 仓里的相对路径。
LIGHT_SFT_DATASET = Path("tools/ai_copilot/sft_dataset.jsonl")
LIGHT_CORPUS_HARNESS = Path("tools/ai_copilot/corpus_harness.jsonl")

#: 验证集占比（按文件切，不按 token 切）。
VAL_RATIO = 0.05
#: 切分种子固定：跨平台复现同一份 train/val。
SPLIT_SEED = 20261112

#: T-0575：掩码、分布式、续训的基础设施统一从 ``lightprism.train`` 引，
#: 两个训练入口同一套口径（不复制两份 all-reduce / checkpoint 代码）。
from lightprism.train import (  # noqa: E402  (放在常量之后，避免加载顺序问题)
    DEFAULT_STRUCTURE_WEIGHT,
    TOKEN_CODE,
    TOKEN_DECISION,
    TOKEN_PROMPT,
    TOKEN_STRUCTURE,
    TOKEN_TYPES,
    TOKEN_VALIDATION,
    DistInfo,
    all_reduce_mean,
    all_reduce_sum,
    barrier,
    cleanup_dist,
    dist_env,
    enable_activation_checkpointing,
    env_fingerprint,
    init_distributed,
    restore_rng_state,
    rng_state,
    save_checkpoint_atomic,
    token_type_id,
)
from lightprism.tokens import (  # noqa: E402  (T-0576：验证码映射与词表同一份真源)
    DIAGNOSTIC_TO_VALIDATION,
    VALIDATION_CODES,
    map_diagnostics,
)

#: 提示段的边界 token（词表里只有这两类结构 token，``<FORMAT>`` 不在词表内）。
PROMPT_OPEN = "<TASK>"
PROMPT_CLOSE = "</TASK>"

__all__ = [
    "DemoVocab",
    "load_demo_vocab",
    "read_corpus_files",
    "render_sft_samples",
    "render_translation_samples",
    "render_decision_samples",
    "render_unified_samples",
    "build_unified",
    "DemoTrainConfig",
    "DemoTrainer",
    "build_arg_parser",
    "main",
    # ---- T-0576 数据形态 ----
    "DataHygieneError",
    "PASS_MAX_RATIO",
    "FAIL_MIN_RATIO",
    "MAX_SAMPLE_REPEAT",
    "MIN_ERR_SAMPLES",
    "MAX_EVAL_OVERLAP",
    "TOKEN_BUDGET",
    "verdict_from_check",
    "verdict_from_diagnostics",
    "code_bodies",
    "control_tokens_in_code",
    "five_grams",
    "union_grams",
    "EvalOverlapIndex",
    "code_skeleton",
    "overlap_ratio",
    "plan_repeats",
    "audit_sequences",
    "audit_dataset",
]


# --------------------------------------------------------------------------
# 词表装配
# --------------------------------------------------------------------------
class DemoVocab:
    """词表 JSON → 贪心最长匹配分词器 + 控制 token 布局。

    与 :class:`lightprism.tokenizer.PrismTokenizer` 的布局口径一致：
    文本 token 在 ``[0, control_start)``，控制 token 在 ``[control_start, size)``。
    """

    def __init__(self, vocab_json: Dict[str, Any]) -> None:
        self.tokens: List[str] = list(vocab_json["tokens"])
        self.size: int = len(self.tokens)
        self.index: Dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        layout = dict(vocab_json["control_layout"])
        self.control_start: int = int(layout["start"])
        self.control_end: int = int(layout["end"])
        self.structure: Dict[str, int] = dict(layout["structure"])
        self.decisions: Dict[str, int] = dict(layout["decisions"])
        self.validations: Dict[str, int] = dict(layout["validations"])
        #: UNK / pad 槽位：控制区间之后、4096 词表预算之内。
        self.unk_id: int = self.control_end
        self.pad_id: int = self.control_end + 1
        self.max_token_id: int = self.pad_id
        #: 结构 / 决策 / 验证三类控制 token 的 id 集合（用于损失加权）。
        self.control_ids: frozenset[int] = frozenset(
            set(self.structure.values())
            | set(self.decisions.values())
            | set(self.validations.values())
        )
        # 多字 token 按长度降序，贪心匹配时先试长的。
        self._multi: List[Tuple[str, int]] = sorted(
            ((t, i) for t, i in self.index.items() if len(t) > 1),
            key=lambda kv: -len(kv[0]),
        )
        self._max_multi_len = max((len(t) for t, _ in self._multi), default=0)

    @property
    def vocab_size(self) -> int:
        """模型嵌入层尺寸：预留 UNK/pad 槽位后对齐到 4096。"""
        return max(self.max_token_id + 1, 4096)

    # ---- 编解码 ---------------------------------------------------------
    def encode(self, text: str) -> List[int]:
        """贪心最长匹配；未覆盖字符落到 :attr:`unk_id`。"""
        out: List[int] = []
        i, n = 0, len(text)
        while i < n:
            matched: Optional[str] = None
            upper = min(self._max_multi_len, n - i)
            for k in range(upper, 1, -1):
                piece = text[i:i + k]
                if piece in self.index:
                    matched = piece
                    break
            if matched is None:
                ch = text[i]
                if ch in self.index:
                    out.append(self.index[ch])
                else:
                    out.append(self.unk_id)
                i += 1
            else:
                out.append(self.index[matched])
                i += len(matched)
        return out

    def encode_with_offsets(self, text: str) -> Tuple[List[int], List[int]]:
        """同 :meth:`encode`，并给出每个 token 在 ``text`` 里的字符起始偏移。

        掩码要按**文本区间**判定（``<FORMAT>`` 行不在词表里，只能靠偏移定位）。
        偏移在编码时就记下来，避免二次搜索造成边界错位。
        """
        out: List[int] = []
        offs: List[int] = []
        i, n = 0, len(text)
        while i < n:
            matched: Optional[str] = None
            upper = min(self._max_multi_len, n - i)
            for k in range(upper, 1, -1):
                piece = text[i:i + k]
                if piece in self.index:
                    matched = piece
                    break
            if matched is None:
                ch = text[i]
                out.append(self.index.get(ch, self.unk_id))
                offs.append(i)
                i += 1
            else:
                out.append(self.index[matched])
                offs.append(i)
                i += len(matched)
        return out, offs

    def decode(self, ids: Sequence[int]) -> str:
        pieces: List[str] = []
        for i in ids:
            if i == self.unk_id or i == self.pad_id:
                continue
            if 0 <= i < self.size:
                pieces.append(self.tokens[i])
        return "".join(pieces)

    def kind_of(self, token_id: int) -> str:
        if token_id in self.structure.values():
            return "structure"
        if token_id in self.decisions.values():
            return "decision"
        if token_id in self.validations.values():
            return "validation"
        if self.control_start <= token_id < self.control_end:
            return "control"
        return "text"

    def save_layout(self) -> Dict[str, Any]:
        """checkpoint 里的分词器快照（含底座词表本体，恢复时可重建）。"""
        return {
            "total": self.vocab_size,
            "base_vocab_size": self.size,
            "base_vocab": list(self.tokens),
            "base_kind": "DemoVocab",
            "unk_id": self.unk_id,
            "pad_id": self.pad_id,
            "layout": {
                "start": self.control_start,
                "end": self.control_end,
                "structure": self.structure,
                "decisions": self.decisions,
                "validations": self.validations,
            },
        }


def load_demo_vocab(path: str | Path = VOCAB_PATH) -> DemoVocab:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"缺少词表产物: {p}")
    return DemoVocab(json.loads(p.read_text(encoding="utf-8")))


def resolve_vocab_path(data_dir: Optional[str | Path] = None) -> Path:
    """优先 ``data/unified/vocab_4096.json``，退回 ``data/vocab_4096.json``。"""
    if data_dir:
        cand = Path(data_dir) / "vocab_4096.json"
        if cand.is_file():
            return cand
    if (UNIFIED_DIR / "vocab_4096.json").is_file():
        return UNIFIED_DIR / "vocab_4096.json"
    return VOCAB_PATH


# --------------------------------------------------------------------------
# 语料读取
# --------------------------------------------------------------------------
def _read_text(path: Path) -> str:
    """UTF-8 容错读取 + 行尾归一化（与 vocab_build 同口径）。"""
    text = path.read_bytes().decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _light_roots(light_root: Optional[str | Path]) -> List[Path]:
    roots: List[Path] = []
    for cand in (
        Path(light_root) if light_root else None,
        DEFAULT_LIGHT_ROOT,
        ROOT.parent / "light",
        Path.home() / "dswork" / "light",
        Path("/home/skywalk/dswork/light"),
        Path("G:/dswork/duan-light-merge/light-merge"),
    ):
        if cand is not None and cand not in roots:
            roots.append(cand)
    return roots


def _resolve_light_root(light_root: Optional[str | Path] = None) -> Path:
    """在候选路径里挑第一个真的含 light 仓的目录。"""
    roots = _light_roots(light_root)
    for root in roots:
        if (root / LIGHT_SFT_DATASET).is_file() or (root / "cli" / "light.py").is_file():
            return root
    return roots[0]


def read_corpus_files(
    light_root: Path,
    corpus_dir: Path = CORPUS_DIR,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """按索引读回 kept 语料，返回 ``[(src_path, text), ...]`` 与跳过原因。

    优先从上游 light 仓按 ``src_path`` 读原始文件；上游不在场时退回
    ``corpus_dir`` 下的 ``flat/`` 与 ``.txt`` 副本。
    """
    if not CORPUS_INDEX.is_file():
        return [], []
    records = [json.loads(line) for line in CORPUS_INDEX.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [r for r in records if r.get("kept")]
    roots = _light_roots(light_root)

    def _open(rel: str) -> Optional[Path]:
        for root in roots:
            cand = root / rel
            if cand.is_file():
                return cand
        flat = corpus_dir / "flat" / rel
        if flat.is_file():
            return flat
        txt_rel = str(Path(rel).with_suffix(".txt"))
        local_txt = corpus_dir / txt_rel
        if local_txt.is_file():
            return local_txt
        return None

    out: List[Tuple[str, str]] = []
    skipped: List[str] = []
    for rec in kept:
        rel = str(rec["src_path"]).replace("\\", "/")
        cand = _open(rel)
        if cand is None:
            skipped.append(rel)
            continue
        out.append((rel, _read_text(cand)))
    return out, skipped


def load_corpus(
    data_dir: Optional[Path] = None,
    light_root: Optional[str | Path] = None,
) -> Tuple[List[Tuple[str, str]], List[str], str]:
    """读代码语料：优先 ``data/unified/corpus.jsonl`` 快照，否则按索引读原文件。

    返回 ``(rows, skipped, source)``，``source`` 标明实际口径。
    """
    snapshot = (Path(data_dir) / "corpus.jsonl") if data_dir else None
    if snapshot is not None and snapshot.is_file():
        rows: List[Tuple[str, str]] = []
        for line in snapshot.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append((str(rec["src_path"]), str(rec["text"])))
        return rows, [], "unified_snapshot"
    rows, skipped = read_corpus_files(_resolve_light_root(light_root))
    return rows, skipped, "light_root"


# --------------------------------------------------------------------------
# T-0576：数据形态红线（PASS 条件化 / 控制 token 归位 / 去重 / 去污染）
# --------------------------------------------------------------------------
class DataHygieneError(ValueError):
    """数据形态不达标：构建期直接失败，不产出「看起来绿」的数据。"""


#: PASS 占比上限（超过就说明判决被写死或负样本塌缩）。
PASS_MAX_RATIO = 0.70
#: FAIL 占比下限。
FAIL_MIN_RATIO = 0.30
#: 任一样本单 epoch 允许的最大出现次数（T-0576 卡面）。
MAX_SAMPLE_REPEAT = 2
#: 错误样本条数下限。
MIN_ERR_SAMPLES = 2000
#: 与旧评测集的 5-gram / 骨架重合率上限。
MAX_EVAL_OVERLAP = 0.05
#: 5-gram 命中判据：样本 5-gram 被评测集覆盖到这个比例即视为污染。
OVERLAP_SAMPLE_THRESHOLD = 0.50
#: 评测题原文短于这个长度就不参与污染判定（短题干 5-gram 太少，容易误命中）。
EVAL_MIN_PROMPT_CHARS = 30
#: 命中的绝对 gram 数下限：只有几个 gram 撞上不算抄题。
OVERLAP_MIN_HIT_GRAMS = 8
#: 单条样本里控制 token 字符占比上限（旧数据单条最高 50%）。
MAX_CONTROL_SHARE = 0.35
#: 采样控制占比红线的最短样本长度：短样本里 ``<TASK>``/``<CODE>`` 标签天然占大头，
#: 拿它判「控制 token 挤满序列」会把正常小样本也判成脏数据。
CONTROL_SHARE_MIN_CHARS = 400
#: 骨架比对的最小字符数：太短的骨架（`()`/`[]` 这类）会误判同构。
SKELETON_MIN_CHARS = 16

#: 各类样本的 token 预算份额（按 token 配比，不再靠重复样本抬占比）。
TOKEN_BUDGET: Dict[str, float] = {
    "corpus": 0.55,
    "err": 0.18,
    "pair": 0.13,
    "light_only": 0.07,
    "sft": 0.04,
    "decision": 0.03,
}

#: 结构 / 决策 / 验证 token 的文本形态（出现在代码体内即违规）。
CONTROL_TOKEN_RE = re.compile(
    r"</?(?:TASK|CODE|FORMAT|PY|LIGHT)>"
    r"|<D:[A-Z_]+=[A-Z0-9_]+>"
    r"|<V:[A-Z]+(?:=[A-Z_]+)?>"
)

#: 骨架归一化时保留的光明关键字（其余中文按标识符处理）。
SKELETON_KEYWORDS = frozenset(
    "设为若则否当遍断跃段返类承性构新己父约现引出自且或非真假空印写试捕掷匹例异等"
    "常护私公静是"
)
SKELETON_KEYWORDS_MULTI = (
    "打印", "返回", "导入", "段落", "接收", "属性", "构造", "新建", "如果", "否则",
    "循环", "遍历", "当", "于", "之", "且", "或", "非", "真", "假", "空",
)


def verdict_from_diagnostics(
    diagnostics: Optional[Sequence[Mapping[str, Any]]],
    ok: Optional[bool] = None,
) -> Optional[str]:
    """诊断列表 → 验证码。``ok`` 与诊断都没有时返回 ``None``（不猜 PASS）。"""
    diags = list(diagnostics or ())
    if ok is True and not any(str(d.get("severity", "")).lower() == "error" for d in diags):
        return "PASS"
    if diags:
        return map_diagnostics(diags).code
    if ok is False:
        return "ERR=CHECKER_FAIL"
    return None


def verdict_from_check(check: Optional[Mapping[str, Any]]) -> Optional[str]:
    """``light ai check --json`` 的结果 → 验证码。

    只认「真的跑过」的证据：``ok`` 必须存在；``ok=True`` 就是 PASS，
    ``ok=False`` 用第一条 error 诊断查 :data:`DIAGNOSTIC_TO_VALIDATION`。
    没有 ``ok`` 字段 → ``None``，调用方必须当成「无判决」处理，不得默认 PASS。
    """
    if not isinstance(check, Mapping) or "ok" not in check:
        return None
    return verdict_from_diagnostics(check.get("diagnostics"), bool(check.get("ok")))


def code_bodies(text: str) -> List[str]:
    """取出序列里所有代码体（``<CODE>…</CODE>`` / ``<PY>…`` / ``<LIGHT>…``）。

    只认显式闭合标签：代码体里混进来的 ``<V:…>`` 不再被当成"代码结束"，
    否则"控制 token 落进代码体"这种脏数据会被静默跳过、审计永远为 0。
    """
    bodies: List[str] = []
    cur: Optional[List[str]] = None
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped in ("<CODE>", "<PY>", "<LIGHT>"):
            if cur is not None:
                bodies.append("\n".join(cur))
            cur = []
            continue
        if cur is not None and stripped in ("</CODE>", "</PY>", "</LIGHT>"):
            bodies.append("\n".join(cur))
            cur = None
            continue
        if cur is not None:
            cur.append(line)
    if cur is not None:
        bodies.append("\n".join(cur))
    return bodies


def control_tokens_in_code(text: str) -> List[str]:
    """返回出现在代码体内部的**控制 token**（结构 / 决策 / 验证），正常应为空。"""
    hits: List[str] = []
    for body in code_bodies(text):
        hits.extend(CONTROL_TOKEN_RE.findall(body))
    return hits


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", "", text)


def five_grams(text: str, n: int = 5) -> set:
    """字符 n-gram 集合（去空白）；``text`` 太短时退化成自身。"""
    flat = _normalize_ws(text)
    if len(flat) < n:
        return {flat} if flat else set()
    return {flat[i:i + n] for i in range(len(flat) - n + 1)}


def union_grams(references: Iterable[str], n: int = 5) -> set:
    """把多条参照文本的 n-gram 并成一个集合（一次求交，避免 O(样本×参照)）。"""
    out: set = set()
    for ref in references:
        out |= five_grams(ref, n)
    return out


def overlap_ratio(sample: str, reference: Iterable[str] | set, n: int = 5) -> float:
    """样本的 n-gram 被参照集合覆盖的比例（0~1）。

    ``reference`` 可以是参照文本列表，也可以是已经并好的 gram 集合。
    """
    grams = five_grams(sample, n)
    if not grams:
        return 0.0
    if isinstance(reference, (set, frozenset)):
        ref_grams = reference
    else:
        ref_grams = union_grams(reference, n)
    if not ref_grams:
        return 0.0
    return len(grams & ref_grams) / len(grams)


class EvalOverlapIndex:
    """评测集 n-gram 倒排索引：一条样本对**单条**评测题的最高覆盖率。

    去污染要判的是「这条训练样本是不是把某道评测题抄进来了」，所以分母用
    **评测题的 gram 数**，而不是样本长度——样本再长也不该把覆盖率稀释掉。
    """

    def __init__(self, texts: Sequence[str], n: int = 5) -> None:
        self.n = n
        self.texts = [str(t or "") for t in texts]
        self.grams = [five_grams(t, n) if len(str(t or "")) >= EVAL_MIN_PROMPT_CHARS
                      else set() for t in self.texts]
        self._index: Dict[str, List[int]] = {}
        for i, grams in enumerate(self.grams):
            for gram in grams:
                self._index.setdefault(gram, []).append(i)

    def best(self, sample: str) -> Tuple[float, int]:
        """返回 ``(覆盖率, 命中评测题下标)``；没命中返回 ``(0.0, -1)``。"""
        grams = five_grams(sample, self.n)
        if not grams or not self.texts:
            return 0.0, -1
        counts: Dict[int, int] = {}
        for gram in grams:
            for idx in self._index.get(gram, ()):
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            return 0.0, -1
        idx, hit = max(counts.items(), key=lambda kv: kv[1])
        if hit < OVERLAP_MIN_HIT_GRAMS:
            return 0.0, -1
        denom = len(self.grams[idx]) or 1
        return hit / denom, idx


_STR_RE = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'')
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_LATIN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_COMMENT_RE = re.compile(r"#[^\n]*")


def code_skeleton(code: str) -> str:
    """代码骨架：字符串/数字/英文标识符/中文标识符全部归一，只留关键字与标点形状。

    仓库里没有光明 AST 解析器（``lightprism`` 只有词表级分词），所以这里的
    「骨架」是**关键字 + 标点 + 缩进**的归一化形状，用于近似判定
    「同一模板换参数」和「训练样本与评测题同构」，不宣称等价于 AST。
    """
    text = _COMMENT_RE.sub("", code)
    text = _STR_RE.sub("S", text)
    text = _NUM_RE.sub("N", text)
    text = _LATIN_RE.sub("I", text)

    def _cjk(match: "re.Match[str]") -> str:
        word = match.group(0)
        if word in SKELETON_KEYWORDS_MULTI or word in SKELETON_KEYWORDS:
            return word
        return "V" * len(word)

    text = _CJK_RE.sub(_cjk, text)
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def skeleton_comparable(skeleton: str) -> bool:
    """骨架是否长到足以做「同构」判定（短骨架会把不相干样本判成同构）。"""
    return len(skeleton.replace("\n", "").strip()) >= SKELETON_MIN_CHARS


def plan_repeats(kind_tokens: Mapping[str, int]) -> Dict[str, int]:
    """按 token 预算给每类样本定「单 epoch 重复次数」，上限 :data:`MAX_SAMPLE_REPEAT`。

    旧口径用 ``decision_repeat=30`` 把 241 条决策序列顶上去，等于用重复代替配比。
    这里改成：先算各类实际 token 份额，只有**份额不到目标一半**的类才允许 +1 次重复，
    且最多 2 次；仍不够就在报告里如实写「按预算放不下」，不靠继续重复凑。
    """
    total = sum(max(0, int(v)) for v in kind_tokens.values()) or 1
    plan: Dict[str, int] = {}
    for kind, tokens in kind_tokens.items():
        share = max(0, int(tokens)) / total
        target = TOKEN_BUDGET.get(kind, 0.0)
        if target <= 0 or share >= target * 0.5:
            plan[kind] = 1
        else:
            plan[kind] = min(MAX_SAMPLE_REPEAT, max(1, int(round(target / max(share, 1e-9)))))
    return plan


def audit_sequences(
    rows: Sequence[Mapping[str, Any]],
    eval_texts: Sequence[str] = (),
    overlap_threshold: float = OVERLAP_SAMPLE_THRESHOLD,
) -> Dict[str, Any]:
    """对已渲染的序列做形态审计（不落盘，纯计算，便于单测）。

    ``rows`` 每项至少含 ``text`` / ``kind`` / ``verdict``，可选 ``repeat`` /
    ``sample_id``。返回指标 + 命中清单 + ``problems``。
    """
    eval_index = EvalOverlapIndex(eval_texts) if eval_texts else None
    eval_skel = {code_skeleton(t) for t in eval_texts if len(str(t or "")) >= EVAL_MIN_PROMPT_CHARS}
    eval_skel = {s for s in eval_skel if skeleton_comparable(s)}
    max_control_share = 0.0
    max_control_share_all = 0.0
    control_chars_total = 0
    chars_total = 0
    heavy_control: List[Dict[str, Any]] = []
    total = len(rows)
    by_kind: Dict[str, Dict[str, int]] = {}
    verdicts: Dict[str, int] = {}
    control_hits: List[Dict[str, str]] = []
    dup_counter: Dict[str, int] = {}
    max_repeat = 0
    five_hits: List[Dict[str, Any]] = []
    skel_hits: List[Dict[str, Any]] = []
    tokens = 0

    for row in rows:
        text = str(row.get("text") or "")
        kind = str(row.get("kind") or "")
        verdict = str(row.get("verdict") or "")
        repeat = int(row.get("repeat") or 1)
        max_repeat = max(max_repeat, repeat)
        tokens += len(text) * repeat
        verdicts[verdict] = verdicts.get(verdict, 0) + 1
        bucket = by_kind.setdefault(kind, {"total": 0, "pass": 0, "fail": 0, "tokens": 0})
        bucket["total"] += 1
        bucket["tokens"] += len(text) * repeat
        if verdict == "PASS":
            bucket["pass"] += 1
        else:
            bucket["fail"] += 1
        bad = control_tokens_in_code(text)
        if bad:
            control_hits.append({"sample_id": str(row.get("sample_id") or ""),
                                 "tokens": ",".join(sorted(set(bad))[:5])})
        ctrl_chars = sum(len(m) for m in CONTROL_TOKEN_RE.findall(text))
        chars_total += len(text)
        control_chars_total += ctrl_chars
        share = ctrl_chars / max(1, len(text))
        max_control_share_all = max(max_control_share_all, share)
        if len(text) >= CONTROL_SHARE_MIN_CHARS:
            if share > max_control_share:
                max_control_share = share
            if share > MAX_CONTROL_SHARE:
                heavy_control.append({"sample_id": str(row.get("sample_id") or ""),
                                      "kind": kind, "share": round(share, 3)})
        key = hashlib.sha256(_normalize_ws(text).encode("utf-8")).hexdigest()
        dup_counter[key] = dup_counter.get(key, 0) + 1
        if eval_index is not None:
            ratio, item = eval_index.best(text)
            if ratio >= overlap_threshold:
                five_hits.append({"sample_id": str(row.get("sample_id") or ""),
                                  "kind": kind, "ratio": round(ratio, 3),
                                  "eval_item": item})
            else:
                bodies = code_bodies(text)
                skel = code_skeleton(bodies[0]) if bodies else ""
                if skel and skeleton_comparable(skel) and skel in eval_skel:
                    skel_hits.append({"sample_id": str(row.get("sample_id") or ""),
                                      "kind": kind, "ratio": 1.0})

    pass_n = verdicts.get("PASS", 0)
    fail_n = total - pass_n
    dup_groups = [v for v in dup_counter.values() if v > 1]
    max_text_dup = max(dup_counter.values()) if dup_counter else 0
    hit_ids = {h["sample_id"] for h in five_hits} | {h["sample_id"] for h in skel_hits}
    hit_ratio = (len(hit_ids) / total) if total else 0.0

    problems: List[str] = []
    if total == 0:
        problems.append("序列为空")
    if pass_n and total and pass_n == total:
        problems.append("PASS 占比 100%：判决被写死，构建失败")
    if total and pass_n / total > PASS_MAX_RATIO:
        problems.append(f"PASS 占比 {pass_n / total:.1%} > 上限 {PASS_MAX_RATIO:.0%}")
    if total and fail_n / total < FAIL_MIN_RATIO:
        problems.append(f"FAIL 占比 {fail_n / total:.1%} < 下限 {FAIL_MIN_RATIO:.0%}")
    if max_repeat > MAX_SAMPLE_REPEAT:
        problems.append(f"单样本最大重复 {max_repeat} > {MAX_SAMPLE_REPEAT}")
    if max_text_dup > MAX_SAMPLE_REPEAT:
        problems.append(f"同一序列文本最多出现 {max_text_dup} 次 > {MAX_SAMPLE_REPEAT}")
    if control_hits:
        problems.append(f"{len(control_hits)} 条序列的代码体内含控制 token")
    if max_control_share > MAX_CONTROL_SHARE:
        problems.append(
            f"长样本（≥{CONTROL_SHARE_MIN_CHARS} 字）单条控制 token 占比最高 "
            f"{max_control_share:.1%} > {MAX_CONTROL_SHARE:.0%}")
    if eval_index is not None and hit_ratio >= MAX_EVAL_OVERLAP:
        problems.append(f"与评测集重合率 {hit_ratio:.1%} ≥ {MAX_EVAL_OVERLAP:.0%}")

    return {
        "total": total,
        "pass": pass_n,
        "fail": fail_n,
        "pass_ratio": round(pass_n / total, 4) if total else 0.0,
        "fail_ratio": round(fail_n / total, 4) if total else 0.0,
        "tokens": tokens,
        "by_kind": by_kind,
        "verdicts": verdicts,
        "max_repeat": max_repeat,
        "max_text_dup": max_text_dup,
        "dup_groups": len(dup_groups),
        "control_in_code": len(control_hits),
        "control_examples": control_hits[:10],
        "max_control_share": round(max_control_share, 4),
        "max_control_share_all": round(max_control_share_all, 4),
        "control_density": round(control_chars_total / max(1, chars_total), 4),
        "heavy_control": heavy_control[:10],
        "overlap": {
            "eval_items": len(eval_texts),
            "five_gram_hits": len(five_hits),
            "skeleton_hits": len(skel_hits),
            "hit_ratio": round(hit_ratio, 4),
            "five_gram_examples": five_hits[:10],
            "skeleton_examples": skel_hits[:10],
        },
        "problems": problems,
    }


def audit_dataset(
    dataset_dir: str | Path,
    eval_path: str | Path | None = None,
    min_err_samples: int = MIN_ERR_SAMPLES,
) -> Dict[str, Any]:
    """读数据集目录（``sequences.jsonl`` + ``err_tasks.jsonl`` + manifest）做验收审计。"""
    root = Path(dataset_dir)
    seq_path = root / "sequences.jsonl"
    err_path = root / "err_tasks.jsonl"
    manifest_path = root / "manifest.json"
    problems: List[str] = []

    if not seq_path.is_file():
        return {"metrics": {}, "problems": [f"缺文件: {seq_path.name}"], "err": {}}
    if not err_path.is_file():
        problems.append(f"缺文件: {err_path.name}")
    if not manifest_path.is_file():
        problems.append(f"缺文件: {manifest_path.name}")

    rows = _read_jsonl_rows(seq_path)
    eval_texts: List[str] = []
    if eval_path:
        p = Path(eval_path)
        if p.is_file():
            doc = json.loads(p.read_text(encoding="utf-8"))
            for item in doc.get("prompts") or []:
                eval_texts.append(str(item.get("prompt") or ""))
                eval_texts.append(str(item.get("expect") or ""))
        else:
            problems.append(f"评测集不存在: {p}")

    metrics = audit_sequences(rows, eval_texts)
    problems.extend(metrics.pop("problems"))

    err_rows = _read_jsonl_rows(err_path) if err_path.is_file() else []
    invalid = []
    code_hist: Dict[str, int] = {}
    undecided = 0
    for row in err_rows:
        meta = row.get("meta") or {}
        code = str(meta.get("diagnostic_code") or "")
        message = str(meta.get("message") or "")
        steps = row.get("steps") or [{}]
        step = steps[0] if isinstance(steps, list) and steps else {}
        mapped = str(step.get("validation") or "")
        code_hist[code] = code_hist.get(code, 0) + 1
        if not code or not message:
            invalid.append({"diagnostic_code": code, "reason": "缺诊断码或原始报错"})
            continue
        if not str(meta.get("evidence") or "").strip():
            invalid.append({"diagnostic_code": code, "reason": "缺真跑证据字段"})
            continue
        expect = DIAGNOSTIC_TO_VALIDATION.get(code, "ERR=CHECKER_FAIL")
        if mapped != expect:
            undecided += 1
            invalid.append({"diagnostic_code": code,
                            "reason": f"验证码 {mapped} 与映射 {expect} 不一致"})

    err_metrics = {
        "err_samples": len(err_rows),
        "err_codes": dict(sorted(code_hist.items(), key=lambda kv: -kv[1])),
        "err_invalid": len(invalid),
        "err_invalid_examples": invalid[:10],
    }
    if len(err_rows) < min_err_samples:
        problems.append(f"错误样本 {len(err_rows)} < 下限 {min_err_samples}")
    if invalid:
        problems.append(f"{len(invalid)} 条错误样本缺真实诊断码/证据或映射不一致")

    manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            problems.append("manifest.json 不是合法 JSON")
        else:
            if int(manifest.get("max_sample_repeat") or 0) > MAX_SAMPLE_REPEAT:
                problems.append("manifest.max_sample_repeat 超过上限")
            if not manifest.get("build", {}).get("source"):
                problems.append("manifest 缺 build.source")

    return {"metrics": metrics, "err": err_metrics, "manifest": manifest,
            "problems": problems}


# --------------------------------------------------------------------------
# 序列渲染
# --------------------------------------------------------------------------
def _render_code_sequence(task: str, code: str, validation: str) -> str:
    """把一条 SFT 样本渲染成标准 ``<TASK>/<CODE>/<V:…>`` 序列文本。

    T-0576 起 ``validation`` **必填**：判决只能由调用方从真实证据算出来。
    """
    val = str(validation or "").strip()
    if not val:
        raise DataHygieneError("渲染序列必须显式给出真实判决（不允许默认 PASS）")
    return (
        f"<TASK>{task.strip()}</TASK>\n"
        f"<CODE>\n{code.strip()}\n</CODE>\n"
        f"<V:{val}>\n"
    )


def _apply_trailing_verdict(text: str, verdict: str) -> str:
    """把序列末尾那个 ``<V:…>`` 换成真实判决（sft_build 的渲染器写死 PASS）。"""
    val = str(verdict or "").strip()
    if not val:
        raise DataHygieneError("verdict 为空，拒绝渲染")
    idx = text.rstrip().rfind("<V:")
    if idx < 0:
        raise DataHygieneError(f"序列里没有验证 token，无法写入判决: {text[-40:]!r}")
    end = text.find(">", idx)
    return text[:idx] + f"<V:{val}>" + text[end + 1:]


def _sft_verdict(rec: Mapping[str, Any], fmt: str) -> Optional[str]:
    """SFT 样本的判决：显式 verdict → 真跑证据（light_check / json_check）→ json 实跑。

    拿不到真实证据时返回 ``None``（该样本不产出），绝不兜底成 PASS。
    """
    explicit = str(rec.get("verdict") or "").strip()
    if explicit:
        return explicit
    meta = rec.get("meta") or {}
    for key in ("light_ai_check", "json_check", "light_check"):
        verdict = verdict_from_check(meta.get(key))
        if verdict:
            return verdict
    steps = rec.get("steps") or []
    step = steps[0] if steps and isinstance(steps[0], Mapping) else {}
    if fmt == "json":
        # JSON 任务的答案是纯数据：构建期真跑一次 json.loads 就是「真实运行」。
        try:
            json.loads(str(step.get("code") or ""))
        except (json.JSONDecodeError, TypeError):
            return None
        return "PASS"
    # code 任务：``steps[0].validation`` 是旧构建里硬写的 "PASS"，不能当证据。
    # 没有 meta.light_ai_check 就只能判「无判决」，由调用方跳过。
    return None


def _sft_paths(data_dir: Optional[Path] = None) -> List[Tuple[Path, str]]:
    base = Path(data_dir) if data_dir and (Path(data_dir) / "json_tasks.jsonl").is_file() else DATA_DIR / "sft"
    return [(base / "json_tasks.jsonl", "json"), (base / "code_tasks.jsonl", "code")]


def render_sft_samples(data_dir: Optional[str | Path] = None) -> List[Tuple[str, str]]:
    """读 SFT 的两份 JSONL，返回 ``(category, sequence_text)`` 列表。

    T-0576：末尾 ``<V:…>`` 由 :func:`_sft_verdict` 从真实证据算出；无证据的样本
    直接跳过（并在构建报告里计数），不再硬写 ``<V:PASS>``。
    """
    from lightprism.data import Sample

    from .sft_build import render_training_sequence

    rows: List[Tuple[str, str]] = []
    for path, default_fmt in _sft_paths(Path(data_dir) if data_dir else None):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                sample = Sample.from_dict(rec)
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            meta = rec.get("meta") or {}
            fmt = str(meta.get("format") or default_fmt)
            verdict = _sft_verdict(rec, fmt)
            if verdict is None:
                continue
            seq = _apply_trailing_verdict(render_training_sequence(sample, fmt), verdict)
            rows.append((str(meta.get("category") or ""), seq))
    return rows


def render_translation_sequence(rec: Dict[str, Any], *, prompt_style: str = "format") -> str:
    """渲染一条对照语料：``translate``（Python→光明）或 ``light``（工程体）。

    T-0576：``<V:…>`` 只来自 ``rec["verdict"]`` 或 ``rec["light_check"]`` 的真实
    ``light ai check`` 结果；两者都没有 → :class:`DataHygieneError`。

    T-0612：``prompt_style="task"`` 时不写 ``<FORMAT>`` 行，训练序列从
    ``<TASK>`` 开始，与评测生成器的 prompt 同构（只作用于 ``light``）。
    """
    if prompt_style not in ("format", "task"):
        raise ValueError(f"未知 prompt_style：{prompt_style!r}")
    verdict = str(rec.get("verdict") or "").strip() or verdict_from_check(rec.get("light_check"))
    if verdict is None:
        raise DataHygieneError(
            f"翻译样本缺真实判决（kind={rec.get('kind')!r}, sha={str(rec.get('sha256'))[:12]}）")
    kind = str(rec.get("kind") or "pair")
    task = str(rec.get("instruction") or rec.get("note") or rec.get("category") or "").strip()
    if kind == "pair":
        py = str(rec.get("input") or "").strip()
        light = str(rec.get("output") or "").strip()
        return (
            "<FORMAT>translate</FORMAT>\n"
            f"<TASK>{task}</TASK>\n"
            f"<CODE>\n{py}\n</CODE>\n"
            f"<CODE>\n{light}\n</CODE>\n"
            f"<V:{verdict}>\n"
        )
    light = str(rec.get("light") or rec.get("input") or rec.get("output") or "").strip()
    prefix = "" if prompt_style == "task" else "<FORMAT>light</FORMAT>\n"
    return (
        f"{prefix}<TASK>{task}</TASK>\n"
        f"<CODE>\n{light}\n</CODE>\n"
        f"<V:{verdict}>\n"
    )


def render_translation_samples(data_dir: Optional[str | Path] = None, *,
                               prompt_style: str = "format") -> List[Tuple[str, str]]:
    """读 ``data/unified/translation_tasks.jsonl``，返回 ``(kind, sequence)``。"""
    path = Path(data_dir) / "translation_tasks.jsonl" if data_dir else UNIFIED_DIR / "translation_tasks.jsonl"
    if not path.is_file():
        return []
    rows: List[Tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows.append((str(rec.get("kind") or "pair"),
                     render_translation_sequence(rec, prompt_style=prompt_style)))
    return rows


def render_decision_sequence(rec: Dict[str, Any], *,
                             prompt_style: str = "format") -> str:
    """渲染一条真实运行时决策日志（<D:…> 只用日志里真出现的 token）。

    T-0576：``<V:…>`` 只认日志里的 ``validation_token_text`` / ``validation_code``
    或 checker 真实诊断；都没有 → 该样本不产出（不默认 PASS）。

    T-0612：``prompt_style="task"`` 时不写 ``<FORMAT>runtime</FORMAT>`` 行，
    序列从 ``<TASK>`` 开始，与 S1 的训练/评测 prompt 同构。
    """
    if prompt_style not in ("format", "task"):
        raise ValueError(f"未知 prompt_style：{prompt_style!r}")
    tokens = [str(t) for t in (rec.get("decision_tokens") or [])]
    task = str(rec.get("task_text") or rec.get("task_id") or "").strip()
    source = str(rec.get("source") or "").strip()
    val = str(rec.get("validation_token_text") or "").strip()
    if not val:
        code = str(rec.get("validation_code") or "").strip()
        if code:
            val = f"<V:{code}>"
        else:
            payload = rec.get("checker_payload") or {}
            verdict = verdict_from_diagnostics(
                payload.get("diagnostics") if isinstance(payload, Mapping) else None,
                rec.get("final_ok"))
            if verdict is None:
                raise DataHygieneError(
                    f"决策样本缺真实判决（task={task[:20]!r}）")
            val = f"<V:{verdict}>"
    body = "\n".join(tokens)
    prefix = "" if prompt_style == "task" else "<FORMAT>runtime</FORMAT>\n"
    return (
        f"{prefix}<TASK>{task}</TASK>\n"
        f"{body}\n"
        f"<CODE>\n{source}\n</CODE>\n"
        f"{val}\n"
    )


def render_decision_samples(data_dir: Optional[str | Path] = None, *,
                            prompt_style: str = "format") -> List[Tuple[str, str]]:
    """读 ``decisions.jsonl``（T-0346 真实日志），返回 ``(kind, sequence)``。"""
    path = Path(data_dir) / "decisions.jsonl" if data_dir else DECISIONS_LOG
    if not path.is_file():
        return []
    rows: List[Tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not rec.get("decision_tokens"):
            continue
        try:
            seq = render_decision_sequence(rec, prompt_style=prompt_style)
        except DataHygieneError:
            continue
        rows.append(("decision", seq))
    return rows


def render_err_sequences(data_dir: Optional[str | Path] = None) -> List[Tuple[str, str]]:
    """把 ``err_tasks.jsonl`` 渲染成「决策 → 代码 → 验证」序列（真值来自构造期日志）。

    T-0576：``validation`` 必填且必须与 ``meta.diagnostic_code`` 的映射一致，
    否则该样本不产出（防止手写 ``<V:ERR=…>`` 与真实诊断码对不上）。
    """
    path = Path(data_dir) / "err_tasks.jsonl" if data_dir else SFT_ERR
    if not path.is_file():
        return []
    rows: List[Tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            step = (rec.get("steps") or [])[0]
        except (json.JSONDecodeError, IndexError, TypeError):
            continue
        decisions = step.get("decisions") or {}
        tokens = [f"<D:{k}={v}>" for k, v in sorted(decisions.items())]
        val = str(step.get("validation") or "").strip()
        meta = rec.get("meta") or {}
        code = str(meta.get("diagnostic_code") or "").strip()
        if not val:
            continue
        if code:
            expect = DIAGNOSTIC_TO_VALIDATION.get(code, "ERR=CHECKER_FAIL")
            if val != expect:
                continue  # 手写验证码与真实诊断码对不上 → 不产出
        text = (
            "<FORMAT>err</FORMAT>\n"
            f"<TASK>{str(rec.get('task') or '').strip()}</TASK>\n"
            f"{chr(10).join(tokens)}\n"
            f"<CODE>\n{str(step.get('code') or '').strip()}\n</CODE>\n"
            f"<V:{val}>\n"
        )
        rows.append(("err", text))
    return rows


def render_unified_samples(data_dir: Optional[str | Path] = None, *,
                           prompt_style: str = "format") -> List[Tuple[str, str]]:
    """汇总所有序列来源，返回 ``(kind, sequence_text)``。"""
    rows: List[Tuple[str, str]] = []
    rows.extend((("sft", seq) for _, seq in render_sft_samples(data_dir)))
    rows.extend(render_translation_samples(data_dir, prompt_style=prompt_style))
    rows.extend(render_decision_samples(data_dir, prompt_style=prompt_style))
    rows.extend(render_err_sequences(data_dir))
    return rows


# --------------------------------------------------------------------------
# 统一数据目录构建
# --------------------------------------------------------------------------
def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _content_sha(payload: bytes) -> str:
    """内容 sha256：先 CRLF→LF 归一，跨平台检出算同一个值。

    只用于 manifest 的 ``sha256`` 字段；上游候选去重 / 缓存键仍用
    :func:`_sha256_bytes` 的原始字节，避免改缓存键导致全量重跑 light check。
    """
    return hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()


def _count_lines(path: Path) -> int:
    """非空行数；文件不存在返回 0。"""
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _read_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    """宽容读取 JSONL（坏行跳过），只用于 manifest 统计。"""
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def _write_jsonl_stable(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    """同 :func:`_write_jsonl`，但内容（CRLF 归一后）没变就不动文件。

    重建统一目录时 corpus / translation 的「内容」通常不变，直接重写只会产生
    几千行「全删全加」的行尾噪声 diff。内容不变即保留原文件字节。
    """
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.is_file():
        old = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if old == text.replace("\r\n", "\n"):
            return sum(1 for line in text.splitlines() if line.strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return sum(1 for line in text.splitlines() if line.strip())


def _light_ai_check(light_root: Path, code: str, timeout: int = 30) -> Dict[str, Any]:
    """跑一次 ``light ai check --json --no-corpus``（语法级），返回真值证据。

    只做语法检查（不 ``--run``）：1640 条样本若逐条运行，单机要数小时；
    语法检查 1–2 s/条，且 ``ok`` 语义与运行时 checker 前置一致。
    """
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".light", delete=False, encoding="utf-8") as fh:
            fh.write(code.rstrip("\n") + "\n")
            tmp = Path(fh.name)
        proc = subprocess.run(
            [sys.executable, "-m", "cli.light", "ai", "check", "--json",
             "--no-corpus", "--timeout", str(timeout), str(tmp)],
            cwd=str(light_root), capture_output=True, text=True, timeout=timeout + 30,
        )
        payload: Dict[str, Any] = {}
        for line in reversed((proc.stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    payload = {}
                break
        return {
            "ok": bool(payload.get("ok")),
            "mode": "syntax",
            "diagnostics": payload.get("diagnostics") or [],
            "duration_ms": payload.get("duration_ms"),
            "rc": proc.returncode,
        }
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - 环境缺 light
        return {"ok": False, "mode": "syntax", "error": repr(exc)}
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


def _collect_translation_rows(light_root: Path) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """读对照语料并去重（按光明代码 sha256），返回候选行与计数。"""
    stats = {"sft_rows": 0, "harness_rows": 0, "pairs": 0, "light_only": 0,
             "dup_dropped": 0, "missing": 0}
    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def _add(rec: Dict[str, Any], code: str, kind: str) -> None:
        digest = _sha256_bytes(code.encode("utf-8"))
        if digest in seen:
            stats["dup_dropped"] += 1
            return
        seen.add(digest)
        rec["kind"] = kind
        rec["sha256"] = digest
        rows.append(rec)
        stats["pairs" if kind == "pair" else "light_only"] += 1

    sft_path = light_root / LIGHT_SFT_DATASET
    if sft_path.is_file():
        for line in sft_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            stats["sft_rows"] += 1
            out = str(rec.get("output") or "").strip()
            if out:
                _add({"source": "sft_dataset", "instruction": rec.get("instruction"),
                      "input": rec.get("input"), "output": out,
                      "category": rec.get("category")}, out, "pair")
            elif str(rec.get("input") or rec.get("light") or "").strip():
                body = str(rec.get("input") or rec.get("light")).strip()
                _add({"source": "sft_dataset", "note": rec.get("instruction"),
                      "light": body, "category": rec.get("category")}, body, "light_only")
            else:
                stats["missing"] += 1
    else:
        stats["missing"] += 1

    harness_path = light_root / LIGHT_CORPUS_HARNESS
    if harness_path.is_file():
        for line in harness_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            stats["harness_rows"] += 1
            body = str(rec.get("light") or "").strip()
            if not body:
                stats["missing"] += 1
                continue
            _add({"source": "corpus_harness", "note": rec.get("note"),
                  "light": body, "category": rec.get("category"),
                  "upstream": rec.get("source")}, body, "light_only")
    return rows, stats


def build_unified(
    light_root: Optional[str | Path] = None,
    out_dir: Path = UNIFIED_DIR,
    jobs: int = 8,
    skip_check: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """生成 ``data/unified/``：词表 / SFT / 决策 / 对照语料 / 代码语料快照 + manifest。"""
    say = progress or (lambda msg: print(msg, flush=True))
    from .sft_build import apply_segment_markers, render_translation_record
    out_dir.mkdir(parents=True, exist_ok=True)
    root = _resolve_light_root(light_root)

    # 1) 词表与 SFT / 决策日志快照。
    #    ``keep`` 的两项（vocab / err_tasks）在 unified 侧被后续卡补强过
    #    （T-0371 加了 <PY>/<LIGHT>，T-0370 把 err 补到 25），而 data/ 下的
    #    源还是旧基线。直接覆盖等于把别人的成果回滚，因此**目标已存在就保留**，
    #    只有缺失时才从源重建（词表重建后再补段标记，幂等）。
    copies = [
        (VOCAB_PATH, out_dir / "vocab_4096.json", "keep"),
        (SFT_JSON, out_dir / "json_tasks.jsonl", "copy"),
        (SFT_CODE, out_dir / "code_tasks.jsonl", "copy"),
        (SFT_ERR, out_dir / "err_tasks.jsonl", "keep"),
        (DECISIONS_LOG, out_dir / "decisions.jsonl", "copy"),
    ]
    file_hashes: Dict[str, str] = {}
    for src, dst, mode in copies:
        if mode == "keep" and dst.is_file():
            file_hashes[dst.name] = _content_sha(dst.read_bytes())
            continue
        if not src.is_file():
            continue
        payload = src.read_bytes()
        dst.write_bytes(payload)
        if dst.name == "vocab_4096.json":
            apply_segment_markers(dst)  # 缺失时重建：补 T-0371 的段标记
            payload = dst.read_bytes()
        file_hashes[dst.name] = _content_sha(payload)
    say(f"[unified] 拷贝 {len(file_hashes)} 个既有产物 → {out_dir}")

    # 2) 代码语料快照（跨机一致；shot 内不带 checkpoint）。
    corpus_rows, skipped, corpus_source = load_corpus(None, root)
    if corpus_rows:
        corpus_records = [{"src_path": rel, "text": text} for rel, text in corpus_rows]
        n = _write_jsonl_stable(out_dir / "corpus.jsonl", corpus_records)
        say(f"[unified] 代码语料快照 {n} 文件（source={corpus_source}，跳过 {len(skipped)}）")

    # 3) 对照语料 + light ai check 真值背书（带缓存，可中断续跑）。
    candidates, cand_stats = _collect_translation_rows(root)
    cache_path = out_dir / ".light_check_cache.json"
    cache: Dict[str, Any] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache = {}
    checked = 0
    if candidates and not skip_check:
        todo = [rec for rec in candidates if rec["sha256"] not in cache]
        for rec in candidates:
            if rec["sha256"] in cache:
                rec["light_check"] = cache[rec["sha256"]]

        def _run(rec: Dict[str, Any]) -> Dict[str, Any]:
            code = rec.get("output") if rec.get("kind") == "pair" else rec.get("light")
            rec["light_check"] = _light_ai_check(root, str(code or ""))
            return rec

        if todo:
            say(f"[unified] light ai check {len(todo)} 条（{max(1, jobs)} 并发，语法级）…")
            t0 = time.time()
            done = 0
            with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
                for rec in pool.map(_run, todo):
                    cache[rec["sha256"]] = rec["light_check"]
                    done += 1
                    if done % 200 == 0:
                        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                        say(f"[unified] ai check {done}/{len(todo)}，已用 {time.time() - t0:.0f}s")
            checked = len(todo)
            say(f"[unified] ai check 完成，{checked} 条，用时 {time.time() - t0:.0f}s")
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        else:
            say(f"[unified] 复用 light ai check 缓存 {len(candidates)} 条")
    elif candidates:
        for rec in candidates:
            rec["light_check"] = {"ok": None, "mode": "skipped"}
    passed = candidates if skip_check else [
        r for r in candidates if (r.get("light_check") or {}).get("ok") is True]
    # 确定性顺序：重跑 `--build-unified` 必须字节稳定，否则同一份数据每次都
    # 产生 1394 行「全删全加」的噪声 diff（并发收集顺序不稳定导致）。
    passed = sorted(passed, key=lambda r: (
        str(r.get("kind") or ""), str(r.get("sha256") or ""),
        str(r.get("instruction") or "")))
    # 段标记序列（<PY> → <LIGHT>）是 T-0371 的训练格式，本文件是唯一事实源：
    # 每行必须自带 sequence_marked，否则下游与 test_sft_data 会判「缺段格式」。
    for rec in passed:
        rec["sequence_marked"] = render_translation_record(rec, mode="markers")
    n_trans = _write_jsonl_stable(out_dir / "translation_tasks.jsonl", passed)
    file_hashes["translation_tasks.jsonl"] = _content_sha(
        (out_dir / "translation_tasks.jsonl").read_bytes())

    by_kind: Dict[str, int] = {}
    by_category: Dict[str, int] = {}
    for rec in passed:
        by_kind[rec["kind"]] = by_kind.get(rec["kind"], 0) + 1
        cat = str(rec.get("category") or "")
        by_category[cat] = by_category.get(cat, 0) + 1

    # manifest 的计数与哈希一律从落盘文件复算。硬编码（旧版 errors=8、vocab=2900）
    # 会在上游补数后立刻说谎：T-0370 把 err 补到 25、T-0371 把词表补到 2902 之后，
    # 重跑一次就会把这两处「改回旧值」，并把 unified 里的新产物覆盖掉。
    # 保留上一版 manifest 里由其它卡补写的字段（T-0371 的 sequence_formats 等），
    # 本函数只覆盖自己掌握真值的段，避免一次「重建」把别人的注脚冲掉。
    manifest_path = out_dir / "manifest.json"
    prev_manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev_manifest = {}
    prev_trans_build = dict(prev_manifest.get("translation_build") or {})
    prev_trans_build.update(cand_stats)

    vocab_file = out_dir / "vocab_4096.json"
    vocab_doc = (json.loads(vocab_file.read_text(encoding="utf-8"))
                 if vocab_file.is_file() else {})
    layout = vocab_doc.get("control_layout") or {}
    err_rows = _read_jsonl_rows(out_dir / "err_tasks.jsonl")
    err_split = {"train": 0, "test": 0}
    for row in err_rows:
        key = str((row.get("meta") or {}).get("split") or "train")
        err_split[key] = err_split.get(key, 0) + 1

    runtime_dir = DATA_DIR / "runtime"
    runtime_decisions = runtime_dir / "decisions.jsonl"
    runtime_tasks = runtime_dir / "tasks.jsonl"
    unified_decisions = out_dir / "decisions.jsonl"
    dec_lines = _count_lines(unified_decisions)
    rt_lines = _count_lines(runtime_decisions)
    dec_sha = _content_sha(unified_decisions.read_bytes()) \
        if unified_decisions.is_file() else None
    rt_sha = _content_sha(runtime_decisions.read_bytes()) \
        if runtime_decisions.is_file() else None
    aligned = bool(dec_sha and rt_sha and dec_sha == rt_sha)

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "task": "T-0493",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "vocab": {
            "file": "vocab_4096.json",
            "size": vocab_doc.get("size"),
            "control_span": [layout.get("start"), layout.get("end")],
            "segment_markers": dict((vocab_doc.get("segment_markers") or {}).get("ids") or {}),
            "note": "demo/train_openi 共用本副本；train_openi 侧 2902 口径见其 manifest",
        },
        "counts": {
            "json_tasks": _count_lines(out_dir / "json_tasks.jsonl"),
            "code_tasks": _count_lines(out_dir / "code_tasks.jsonl"),
            "err_tasks": len(err_rows),
            "err_tasks_split": err_split,
            "decisions": len(render_decision_samples(out_dir)),
            "corpus_files": len(corpus_rows),
            "translation_rows": n_trans,
            "translation_by_kind": by_kind,
            "translation_candidates": len(candidates),
            "translation_dropped_by_check": len(candidates) - len(passed),
        },
        "translation_build": prev_trans_build,
        "light_ai_check": {
            "command": "python -m cli.light ai check --json --no-corpus --timeout 30 <file>",
            "mode": "syntax",
            "checked": checked,
            "passed": len(passed),
            "pass_rate": round(len(passed) / checked, 4) if checked else None,
        },
        "corpus_source": corpus_source,
        "corpus_skipped": len(skipped),
        "runtime": {
            "tasks": {
                "file": "data/runtime/tasks.jsonl",
                "lines": _count_lines(runtime_tasks),
                "sha256": _content_sha(runtime_tasks.read_bytes())
                if runtime_tasks.is_file() else None,
            },
            "decisions": {
                "file": "data/runtime/decisions.jsonl",
                "lines": rt_lines,
                "sha256": rt_sha,
            },
            "note": "runtime 决策日志是唯一事实源；unified 副本由本函数做字节级快照",
        },
        "decisions_snapshot": {
            "file": "data/unified/decisions.jsonl",
            "lines": dec_lines,
            "sha256": dec_sha,
            "note": "已与 runtime 对齐（T-0493 重建）" if aligned
                    else "未与 runtime 对齐：需重跑 --build-unified",
        },
        "sha256": file_hashes,
    }
    manifest = {**prev_manifest, **manifest}
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    say(f"[unified] 完成：translation {n_trans} 条，manifest 已写")
    return manifest


# --------------------------------------------------------------------------
# 切分与打包
# --------------------------------------------------------------------------
def split_corpus(
    files: Sequence[Tuple[str, str]], val_ratio: float, seed: int
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """按文件稳定切分：排序后用固定种子抽样验证集，保证可复现。"""
    ordered = sorted(files, key=lambda kv: kv[0])
    rng = random.Random(seed)
    idx = list(range(len(ordered)))
    rng.shuffle(idx)
    n_val = max(1, round(len(ordered) * val_ratio)) if ordered else 0
    val_idx = set(idx[:n_val])
    train = [ordered[i] for i in range(len(ordered)) if i not in val_idx]
    val = [ordered[i] for i in sorted(val_idx)]
    return train, val


def _literal_char_spans(text: str) -> List[Tuple[int, int]]:
    """T-1602：返回 ``<CODE>…</CODE>`` 内数字/引号字符串字面量字符区间。

    仅识别数字字面量 ``\\d+(?:\\.\\d+)?`` 与单/双引号字符串（支持反斜杠转义；
    未闭合引号到行尾或代码块末尾）。区间为 ``[start, end)`` 字符偏移，用于
    给对应文本 token 加 loss 权重，不改变 tokenizer 或序列内容。
    """
    spans: List[Tuple[int, int]] = []
    pos = 0
    while True:
        open_at = text.find("<CODE>", pos)
        if open_at < 0:
            break
        start = open_at + len("<CODE>")
        close_at = text.find("</CODE>", start)
        end = len(text) if close_at < 0 else close_at
        code = text[start:end]
        # 数字字面量（含小数）
        for m in re.finditer(r"\d+(?:\.\d+)?", code):
            spans.append((start + m.start(), start + m.end()))
        # 引号字符串字面量（单行；含转义与首尾引号）
        i = 0
        n = len(code)
        while i < n:
            ch = code[i]
            if ch in ("'", '"'):
                j = i + 1
                while j < n:
                    if code[j] == "\\":
                        j += 2
                        continue
                    if code[j] == ch or code[j] == "\n":
                        break
                    j += 1
                if j < n and code[j] == ch:
                    spans.append((start + i, start + j + 1))
                    i = j + 1
                    continue
                # 未闭合：到行尾/代码块末尾
                stop = min(j, n)
                if stop > i:
                    spans.append((start + i, start + stop))
                i = stop + 1
                continue
            i += 1
        if close_at < 0:
            break
        pos = close_at + len("</CODE>")
    # 合并/排序，去重便于重叠判定
    if not spans:
        return []
    spans.sort()
    merged: List[Tuple[int, int]] = []
    for a, b in spans:
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _literal_token_mask(
    vocab: DemoVocab, text: str
) -> Tuple[List[int], List[int], List[bool]]:
    """编码文本并标出与代码区数字/字符串字面量重叠的文本 token。"""
    ids, offsets = vocab.encode_with_offsets(text)
    spans = _literal_char_spans(text)
    mask: List[bool] = []
    for tid, off in zip(ids, offsets):
        if tid in vocab.control_ids:
            mask.append(False)
            continue
        piece = vocab.tokens[tid] if 0 <= tid < vocab.size else ""
        tlen = len(piece) if piece else 1
        mask.append(any(off < b and off + tlen > a for a, b in spans))
    return ids, offsets, mask


def _copy_literal_char_spans(text: str) -> List[Tuple[int, int]]:
    """T-1701：返回 ``<CODE>`` 内“完整字面量文本出现在 ``<TASK>`` 题面中”的字符区间。

    数字字面量取完整串（如 ``\\d+(?:\\.\\d+)?``），字符串字面量取引号内完整内容；
    只有完整字面量串作为子串出现在任一 ``<TASK>…</TASK>`` 文本中才标记对应代码区间。
    """
    prompts: List[str] = []
    pos = 0
    while True:
        a = text.find("<TASK>", pos)
        if a < 0:
            break
        start = a + len("<TASK>")
        close = text.find("</TASK>", start)
        if close < 0:
            prompts.append(text[start:])
            break
        prompts.append(text[start:close])
        pos = close + len("</TASK>")
    prompt_text = "\n".join(prompts)
    if not prompt_text:
        return []
    spans: List[Tuple[int, int]] = []
    pos = 0
    while True:
        open_at = text.find("<CODE>", pos)
        if open_at < 0:
            break
        start = open_at + len("<CODE>")
        close_at = text.find("</CODE>", start)
        end = len(text) if close_at < 0 else close_at
        code = text[start:end]
        # 数字字面量：完整数字串以独立数字边界出现在题面中才标记（避免 16 命中 6）
        for m in re.finditer(r"\d+(?:\.\d+)?", code):
            lit = m.group(0)
            if lit and re.search(r"(?<![0-9.])" + re.escape(lit) + r"(?![0-9.])", prompt_text):
                spans.append((start + m.start(), start + m.end()))
        # 引号字符串：引号内完整内容出现在题面中才标记
        i = 0
        n = len(code)
        while i < n:
            ch = code[i]
            if ch in ("'", '"'):
                j = i + 1
                while j < n:
                    if code[j] == "\\":
                        j += 2
                        continue
                    if code[j] == ch or code[j] == "\n":
                        break
                    j += 1
                closed = j < n and code[j] == ch
                stop = j + 1 if closed else min(j, n)
                content = code[i + 1:j]
                if content and content in prompt_text and stop > i:
                    spans.append((start + i, start + stop))
                i = stop if stop > i else i + 1
                continue
            i += 1
        if close_at < 0:
            break
        pos = close_at + len("</CODE>")
    if not spans:
        return []
    spans.sort()
    merged: List[Tuple[int, int]] = []
    for a, b in spans:
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _copy_token_mask(
    vocab: DemoVocab, text: str
) -> Tuple[List[int], List[int], List[bool]]:
    """编码文本并标出与题面内完整字面量重叠的文本 token。"""
    ids, offsets = vocab.encode_with_offsets(text)
    spans = _copy_literal_char_spans(text)
    mask: List[bool] = []
    for tid, off in zip(ids, offsets):
        if tid in vocab.control_ids:
            mask.append(False)
            continue
        piece = vocab.tokens[tid] if 0 <= tid < vocab.size else ""
        tlen = len(piece) if piece else 1
        mask.append(any(off < b and off + tlen > a for a, b in spans))
    return ids, offsets, mask


def encode_with_weights(
    vocab: DemoVocab, text: str, control_weight: float = 0.35,
    literal_loss_weight: float = 1.0,
    copy_loss_weight: float = 1.0,
) -> Tuple[List[int], List[float]]:
    """编码一条序列，控制 token（结构/决策/验证）按 ``control_weight`` 加权。

    T-0576：默认从 3.0 降到 0.35；结构 token 的常规权重见
    :func:`encode_with_mask`（默认 :data:`DEFAULT_STRUCTURE_WEIGHT`）。
    T-1602：``literal_loss_weight``（默认 1.0 不改变旧行为）>1 时，``<CODE>``
    内数字/引号字符串字面量对应的文本 token 再按该权重加权。
    T-1701：``copy_loss_weight``（默认 1.0）>1 时，仅对完整字面量文本确实出现在
    ``<TASK>`` 题面中的代码 token 加权；优先于 ``literal_loss_weight``。
    """
    lit_w = float(literal_loss_weight)
    copy_w = float(copy_loss_weight)
    if lit_w == 1.0 and copy_w == 1.0:
        ids = vocab.encode(text)
        weights = [control_weight if i in vocab.control_ids else 1.0 for i in ids]
        return ids, weights
    ids = vocab.encode_with_offsets(text)[0]
    lit_mask: Optional[List[bool]] = None
    copy_mask: Optional[List[bool]] = None
    if lit_w != 1.0:
        lit_mask = _literal_token_mask(vocab, text)[2]
    if copy_w != 1.0:
        copy_mask = _copy_token_mask(vocab, text)[2]
    weights: List[float] = []
    for idx, tid in enumerate(ids):
        if tid in vocab.control_ids:
            weights.append(control_weight)
        elif copy_mask is not None and copy_mask[idx]:
            weights.append(copy_w)
        elif lit_mask is not None and lit_mask[idx]:
            weights.append(lit_w)
        else:
            weights.append(1.0)
    return ids, weights


def pack_stream(
    sequences: Sequence[Any],
    seq_len: int,
    pad_id: int,
    control_ids: Optional[Iterable[int]] = None,
    control_weight: float = 1.0,
) -> Tuple[List[List[int]], List[List[int]], List[List[float]]]:
    """多条 id 序列首尾相接，切成定长块；返回 (input_ids, targets, weights)。

    ``sequences`` 的元素可以是 ``List[int]``，也可以是 ``(ids, weights)`` 元组
    （后者保留控制 token 权重）。``control_ids`` + ``control_weight`` 用于
    ``List[int]`` 形式的补加权（缺省不加权）。

    * 末块不足 ``seq_len`` 丢弃（残块偏向长样本结尾，见 ``data.py::pack_stream``）；
    * targets 相对 input 错位一位；pad 位权重 0，不进损失。
    """
    ctrl = set(control_ids or ())
    buf: List[int] = []
    wbuf: List[float] = []
    for seq in sequences:
        if isinstance(seq, tuple):
            ids, weights = seq
        else:
            ids = list(seq)
            weights = [control_weight if i in ctrl else 1.0 for i in ids]
        buf.extend(ids)
        wbuf.extend(weights)

    inp_rows: List[List[int]] = []
    tgt_rows: List[List[int]] = []
    w_rows: List[List[float]] = []
    for start in range(0, len(buf) - seq_len, seq_len):
        block = buf[start:start + seq_len + 1]
        if len(block) < seq_len + 1:
            break
        inp_rows.append(block[:-1])
        tgt_rows.append(block[1:])
        w_rows.append([1.0 if v == pad_id else w for v, w in zip(block[1:], wbuf[start + 1:start + seq_len + 1])])
    return inp_rows, tgt_rows, w_rows


# --------------------------------------------------------------------------
# T-0575：loss 掩码（任务/提示段不计 loss；控制 token 权重参数化）
# --------------------------------------------------------------------------
def prompt_spans(text: str, mask_format: bool = True) -> List[Tuple[int, int]]:
    """返回「不应计 loss」的提示段字符区间。

    * ``<FORMAT>…</FORMAT>`` 整行：它只是格式提示，且词表里没有对应控制 token；
    * ``<TASK>…</TASK>`` 整段（含两个结构 token）：任务描述属于输入，不是要学的内容。
    """
    spans: List[Tuple[int, int]] = []
    if mask_format and text.startswith("<FORMAT>"):
        end = text.find("\n")
        spans.append((0, len(text) if end < 0 else end + 1))
    pos = 0
    while True:
        start = text.find(PROMPT_OPEN, pos)
        if start < 0:
            break
        close = text.find(PROMPT_CLOSE, start)
        if close < 0:
            spans.append((start, len(text)))
            break
        spans.append((start, close + len(PROMPT_CLOSE)))
        pos = close + len(PROMPT_CLOSE)
    return spans


def encode_with_mask(
    vocab: DemoVocab,
    text: str,
    structure_weight: float = DEFAULT_STRUCTURE_WEIGHT,
    mask_prompt: bool = True,
    literal_loss_weight: float = 1.0,
    copy_loss_weight: float = 1.0,
) -> Tuple[List[int], List[float], List[int]]:
    """编码并给出 ``(ids, loss_weights, type_ids)``。

    权重口径（卡面 T-0575）：

    ==========  ==========================================
    token 类型  权重
    ==========  ==========================================
    prompt      0.0（任务/提示段，不计 loss）
    code        1.0
    decision    1.0（判决 token 计 loss）
    validation  1.0
    structure   ``structure_weight``（默认 0.3，只作用在结构位置）
    ==========  ==========================================
    """
    ids, offsets = vocab.encode_with_offsets(text)
    spans = prompt_spans(text) if mask_prompt else []
    lit_mask: Optional[List[bool]] = None
    copy_mask: Optional[List[bool]] = None
    if float(literal_loss_weight) != 1.0:
        lit_mask = _literal_token_mask(vocab, text)[2]
    if float(copy_loss_weight) != 1.0:
        copy_mask = _copy_token_mask(vocab, text)[2]
    weights: List[float] = []
    types: List[int] = []
    for idx, (tid, off) in enumerate(zip(ids, offsets)):
        if mask_prompt and any(a <= off < b for a, b in spans):
            weights.append(0.0)
            types.append(token_type_id(TOKEN_PROMPT))
            continue
        kind = vocab.kind_of(tid)
        if kind in (TOKEN_STRUCTURE, "control"):
            weights.append(float(structure_weight))
            types.append(token_type_id(TOKEN_STRUCTURE))
        elif kind == TOKEN_DECISION:
            weights.append(1.0)
            types.append(token_type_id(TOKEN_DECISION))
        elif kind == TOKEN_VALIDATION:
            weights.append(1.0)
            types.append(token_type_id(TOKEN_VALIDATION))
        elif copy_mask is not None and copy_mask[idx]:
            weights.append(float(copy_loss_weight))
            types.append(token_type_id(TOKEN_CODE))
        elif lit_mask is not None and lit_mask[idx]:
            weights.append(float(literal_loss_weight))
            types.append(token_type_id(TOKEN_CODE))
        else:
            weights.append(1.0)
            types.append(token_type_id(TOKEN_CODE))
    return ids, weights, types


def pack_stream_masked(
    sequences: Sequence[Tuple[List[int], List[float], List[int]]],
    seq_len: int,
    pad_id: int,
) -> Tuple[List[List[int]], List[List[int]], List[List[float]], List[List[int]]]:
    """同 :func:`pack_stream`，额外返回每 token 的类型 id（与 targets 对齐）。

    规则与旧口径一致：首尾相接切定长块、末块不足丢弃、targets 错位一位；
    ``targets`` 为 ``pad_id`` 的位置权重强为 0。
    """
    buf: List[int] = []
    wbuf: List[float] = []
    tbuf: List[int] = []
    for ids, weights, types in sequences:
        buf.extend(ids)
        wbuf.extend(weights)
        tbuf.extend(types)

    inp_rows: List[List[int]] = []
    tgt_rows: List[List[int]] = []
    w_rows: List[List[float]] = []
    t_rows: List[List[int]] = []
    for start in range(0, len(buf) - seq_len, seq_len):
        block = buf[start:start + seq_len + 1]
        if len(block) < seq_len + 1:
            break
        inp_rows.append(block[:-1])
        tgt_rows.append(block[1:])
        w_rows.append([0.0 if v == pad_id else w
                       for v, w in zip(block[1:], wbuf[start + 1:start + seq_len + 1])])
        t_rows.append(list(tbuf[start + 1:start + seq_len + 1]))
    return inp_rows, tgt_rows, w_rows, t_rows


# --------------------------------------------------------------------------
# 训练配置与训练器
# --------------------------------------------------------------------------
@dataclass
class DemoTrainConfig:
    """demo 训练超参。默认值对齐 ``configs/demo-3m.json``。"""

    config: str = ""
    steps: int = 50
    seq_len: int = 512
    batch_size: int = 8
    grad_accum: int = 1
    base_lr: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup: int = 0            # 0 = 按 steps 自动取 2%（最少 3 步）
    log_every: int = 50
    eval_every: int = 100
    seed: int = SPLIT_SEED
    light_root: str = os.environ.get("LIGHT_ROOT") or str(DEFAULT_LIGHT_ROOT)
    data_dir: str = ""
    out_dir: str = str(DEFAULT_OUT)
    #: T-0576：控制 token 权重默认 0.35（旧口径 3.0 会把结构 token 挤满序列）。
    #: 需要复现 300m_2000 基线时，A/B 脚本会用 ``--control-weight 3.0`` 显式覆盖。
    control_weight: float = 0.35
    #: T-0576：默认每类样本只进 1 次（卡面要求单 epoch 单样本 ≤2 次），
    #: 配比交给 token 预算，不再用 ``decision_repeat=30`` 抬占比。
    sft_repeat: int = 1
    translate_repeat: int = 1
    decision_repeat: int = 1
    err_repeat: int = 1
    corpus_limit: int = 0      # 0 = 全量；测试用
    device: str = "auto"       # auto / cpu / cuda / cuda:N / gpu / dcu
    amp: str = "auto"          # auto / bf16 / fp16 / off
    model: Dict[str, Any] = field(default_factory=dict)
    # ---- T-0575 规模化（新参数只走 CLI/env，不改 configs/*.json 既有默认值）----
    loss_mask: bool = True            # 任务/提示段不计 loss
    structure_weight: float = DEFAULT_STRUCTURE_WEIGHT
    #: T-1602：<CODE> 内数字/字符串字面量 token 的 loss 权重（默认 1.0=旧行为）
    literal_loss_weight: float = 1.0
    #: T-1701：仅题面内完整字面量（copy-aligned）token 的 loss 权重（默认 1.0=旧行为）
    copy_loss_weight: float = 1.0
    #: T-0612：``format`` 保留 ``<FORMAT>light</FORMAT>`` 前缀（旧口径）；
    #: ``task`` 从 ``<TASK>`` 开始，与评测 prompt 同构。
    prompt_style: str = "format"
    resume: str = ""                  # checkpoint 路径，或 auto（= out_dir/last.pt）
    activation_checkpointing: bool = False
    type_grad_norm_every: int = 0     # >0：每 N 步做一次按类型梯度范数探针
    dist_backend: str = "auto"        # auto / nccl / hccl / gloo
    keep_best: int = 1
    keep_last: int = 1
    #: 本次运行最多再跑几步（0 = 跑到 ``steps``）；用于分段跑 / 模拟作业被 kill。
    max_steps_this_run: int = 0


def _load_model_config(config_path: Path) -> Dict[str, Any]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    allowed = {"vocab_size", "dim", "n_layers", "n_heads", "ffn_mult",
               "max_seq", "dropout", "qk_norm", "tie_embedding", "rope_theta"}
    return {k: v for k, v in raw.items() if k in allowed}


class DemoTrainer:
    """在词表 + 模型核上跑最小闭环：数据 → 训练 → 验证 → 存 checkpoint。"""

    def __init__(self, cfg: DemoTrainConfig) -> None:
        import torch

        from lightprism.device import (
            make_grad_scaler, resolve_plan, summary_line,
        )
        from lightprism.model import LightPrismModel, PrismConfig

        self.torch = torch
        self.cfg = cfg
        torch.manual_seed(cfg.seed)

        # 设备与 AMP：SCNet 上 auto 会选到 NVIDIA GPU 或海光 DCU（HIP）
        self.plan = resolve_plan(cfg.device, cfg.amp, torch)
        # 数据并行：多卡才初始化；world_size>1 但初始化失败直接退出（不静默退回单卡）
        self.dist = init_distributed(torch, self.plan, cfg.dist_backend)
        device_str = self.plan.device
        if self.dist.enabled and self.plan.device_type == "cuda":
            # 一进程一卡：设备必须按 local_rank 绑定，否则全部进程挤 cuda:0
            device_str = f"cuda:{self.dist.local_rank}"
        self.device = torch.device(device_str)
        self.scaler = make_grad_scaler(torch, self.plan)
        if self.dist.is_main:
            print(f"[runtime] {summary_line(self.plan)}", flush=True)
            for note in self.plan.notes:
                print(f"[runtime] {note}", flush=True)
            for note in self.dist.notes:
                print(f"[runtime] {note}", flush=True)

        self.vocab = load_demo_vocab(resolve_vocab_path(cfg.data_dir or None))
        model_cfg = dict(cfg.model)
        model_cfg["vocab_size"] = self.vocab.vocab_size
        self.model_cfg = PrismConfig(**model_cfg)
        self.model = LightPrismModel(self.model_cfg).to(self.device)
        if cfg.activation_checkpointing:
            wrapped = enable_activation_checkpointing(self.model, torch)
            if self.dist.is_main:
                print(f"[runtime] 激活重算：已包裹 {wrapped} 层", flush=True)
        self.raw_model = self.model
        if self.dist.enabled:
            ddp_kwargs: Dict[str, Any] = {"find_unused_parameters": False}
            if self.plan.device_type == "cuda":
                ddp_kwargs["device_ids"] = [self.dist.local_rank]
                ddp_kwargs["output_device"] = self.dist.local_rank
            self.model = torch.nn.parallel.DistributedDataParallel(self.model, **ddp_kwargs)
            self.raw_model = self.model.module

        self.train_blocks: List[List[int]] = []
        self.train_weights: List[List[float]] = []
        self.train_types: List[List[int]] = []
        self.val_blocks: List[List[int]] = []
        self.train_meta: Dict[str, Any] = {}
        self.history: List[Dict[str, Any]] = []
        self.step_count = 0
        self.cursor: Dict[str, int] = {"epoch": 0, "pos": 0}
        self.best_val: Optional[float] = None
        self.best_step = 0
        self._micro = 0
        self._prepared = False

        # 优化器在 ``__init__`` 就建好：续训要恢复它的状态，而不是步数到一半才建
        groups = self.raw_model.param_groups(control_lr_mult=2.0)
        self.optim = torch.optim.AdamW(
            [{"params": [p for pg in groups for p in pg["params"]],
              "lr": cfg.base_lr, "weight_decay": cfg.weight_decay}],
            betas=(0.9, 0.95),
        )

    # ---- 数据装配 -------------------------------------------------------
    def _repeats(self, kind_tokens: Optional[Mapping[str, int]] = None) -> Dict[str, int]:
        """每类样本单 epoch 的重复次数。

        T-0576：**显式 ``--*-repeat`` 原样生效**（T-0559 B 组要复现 300m_2000 的
        ``decision_repeat=30``，不能把历史基线也改掉）；v2 数据的配比红线
        （单样本 ≤ :data:`MAX_SAMPLE_REPEAT`）由 ``scripts/build_unified.py`` 构建期
        落实、由 :func:`audit_sequences` 审计。
        """
        cfg = self.cfg
        return {
            "sft": int(cfg.sft_repeat),
            "pair": int(cfg.translate_repeat),
            "light_only": int(cfg.translate_repeat),
            "decision": int(cfg.decision_repeat),
            "err": int(cfg.err_repeat),
        }

    def prepare_data(self) -> Dict[str, Any]:
        """读统一目录 + 代码语料，分词、加权、切分、打包。返回数据集统计。"""
        cfg = self.cfg
        data_dir = Path(cfg.data_dir) if cfg.data_dir else None
        if data_dir is None and UNIFIED_DIR.is_dir():
            data_dir = UNIFIED_DIR
        files, skipped, corpus_source = load_corpus(data_dir, cfg.light_root)
        if cfg.corpus_limit:
            files = files[: cfg.corpus_limit]
        train_files, val_files = split_corpus(files, VAL_RATIO, cfg.seed)

        # 所有非语料序列：先编码（拿真实 token 数），再按 token 预算配比定重复。
        samples = render_unified_samples(data_dir, prompt_style=cfg.prompt_style)

        def _encode_files(rows: Sequence[Tuple[str, str]]) -> List[Tuple[List[int], List[float], List[int]]]:
            out: List[Tuple[List[int], List[float], List[int]]] = []
            for _, text in rows:
                ids = self.vocab.encode(text)
                if ids:
                    # 语料是纯代码/文本，没有提示段可掩，全部计 loss
                    out.append((ids, [1.0] * len(ids), [token_type_id(TOKEN_CODE)] * len(ids)))
            return out

        train_seqs = _encode_files(train_files)
        val_seqs = _encode_files(val_files)
        encoded: List[Tuple[str, List[int], List[float], List[int]]] = []
        kind_tokens: Dict[str, int] = {}
        raw_stats = {"tokens": 0, "control": 0, "decision": 0, "validation": 0}
        masked_prompt_tokens = 0
        for kind, text in samples:
            if cfg.loss_mask:
                ids, weights, types = encode_with_mask(
                    self.vocab, text, cfg.structure_weight, mask_prompt=True,
                    literal_loss_weight=cfg.literal_loss_weight,
                    copy_loss_weight=cfg.copy_loss_weight)
                masked_prompt_tokens += sum(1 for t in types if t == token_type_id(TOKEN_PROMPT))
            else:
                ids, weights = encode_with_weights(
                    self.vocab, text, cfg.control_weight,
                    literal_loss_weight=cfg.literal_loss_weight,
                    copy_loss_weight=cfg.copy_loss_weight)
                types = [token_type_id(TOKEN_CODE)] * len(ids)
            if not ids:
                continue
            encoded.append((kind, ids, weights, types))
            kind_tokens[kind] = kind_tokens.get(kind, 0) + len(ids)
            raw_stats["tokens"] += len(ids)
            for tid in ids:
                k = self.vocab.kind_of(tid)
                if k in ("structure", "validation", "decision"):
                    raw_stats["control"] += 1
                if k == "decision":
                    raw_stats["decision"] += 1
                if k == "validation":
                    raw_stats["validation"] += 1
        # token 预算里把语料也算上：语料份额大，非语料类才不会被重复抬到失真。
        budget_tokens = dict(kind_tokens)
        budget_tokens["corpus"] = sum(len(ids) for ids, _, _ in train_seqs)
        reps = self._repeats(budget_tokens)

        weighted: List[Tuple[List[int], List[float], List[int]]] = []
        kind_counts: Dict[str, int] = {}
        token_stats = {"tokens": 0, "control": 0, "decision": 0,
                       "validation": 0, "unk": 0, "literal_tokens": 0,
                       "copy_literal_tokens": 0, "repeats": {}}
        for kind, ids, weights, types in encoded:
            rep = reps.get(kind, 1)
            if rep <= 0:
                continue
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
            token_stats["repeats"][kind] = token_stats["repeats"].get(kind, 0) + rep
            token_stats["tokens"] += len(ids) * rep
            for tid, w in zip(ids, weights):
                k = self.vocab.kind_of(tid)
                if k in ("structure", "validation", "decision"):
                    token_stats["control"] += rep
                if k == "decision":
                    token_stats["decision"] += rep
                if k == "validation":
                    token_stats["validation"] += rep
                if tid == self.vocab.unk_id:
                    token_stats["unk"] += rep
                if (float(cfg.literal_loss_weight) != 1.0
                        and tid not in self.vocab.control_ids
                        and abs(float(w) - float(cfg.literal_loss_weight)) < 1e-9):
                    token_stats["literal_tokens"] += rep
                if (float(cfg.copy_loss_weight) != 1.0
                        and tid not in self.vocab.control_ids
                        and abs(float(w) - float(cfg.copy_loss_weight)) < 1e-9):
                    token_stats["copy_literal_tokens"] += rep
            weighted.extend([(ids, weights, types)] * rep)

        # 语料缺失时用非语料序列的尾部做验证，避免 val_blocks=0 导致 val loss 恒 0。
        if not val_seqs:
            val_seqs, weighted = weighted[-32:], weighted[:-32] or weighted[:1]

        train_in, train_tgt, train_w, train_t = pack_stream_masked(
            train_seqs + weighted, cfg.seq_len, self.vocab.pad_id)
        val_in, val_tgt, val_w, _val_t = pack_stream_masked(
            val_seqs, cfg.seq_len, self.vocab.pad_id)
        self.train_blocks = train_in
        self.train_weights = train_w
        self.train_types = train_t
        self.val_blocks = val_in

        corpus_tokens = sum(len(ids) for ids, _, _ in train_seqs)
        total_tokens = sum(len(ids) for ids, _, _ in train_seqs) + sum(len(ids) for ids, _, _ in weighted)
        total = max(total_tokens, 1)
        raw_total = max(corpus_tokens + raw_stats["tokens"], 1)
        self.train_meta = {
            "data_dir": str(data_dir) if data_dir else str(DATA_DIR / "sft"),
            "corpus_source": corpus_source,
            "corpus_files": len(files),
            "corpus_files_skipped": len(skipped),
            "skipped_paths": skipped[:10],
            "train_files": len(train_files),
            "val_files": len(val_files),
            "sample_counts": kind_counts,
            "sample_repeats": token_stats["repeats"],
            "corpus_tokens": corpus_tokens,
            "sample_tokens": total_tokens - corpus_tokens,
            "train_blocks": len(train_in),
            "val_blocks": len(val_in),
            "train_tokens": sum(len(b) for b in train_in),
            "val_tokens": sum(len(b) for b in val_in),
            "control_tokens": token_stats["control"],
            "decision_tokens": token_stats["decision"],
            "validation_tokens": token_stats["validation"],
            "unk_tokens": token_stats["unk"],
            "control_ratio": round(token_stats["control"] / total, 6),
            "decision_ratio": round(token_stats["decision"] / total, 6),
            "unk_ratio": round(token_stats["unk"] / total, 6),
            "control_weight": cfg.control_weight,
            "loss_mask": cfg.loss_mask,
            "structure_weight": cfg.structure_weight,
            "literal_loss_weight": cfg.literal_loss_weight,
            "literal_tokens": token_stats["literal_tokens"],
            "literal_token_ratio": round(token_stats["literal_tokens"] / total, 6),
            "copy_loss_weight": cfg.copy_loss_weight,
            "copy_literal_tokens": token_stats["copy_literal_tokens"],
            "copy_literal_token_ratio": round(token_stats["copy_literal_tokens"] / total, 6),
            "prompt_style": cfg.prompt_style,
            "masked_prompt_tokens": masked_prompt_tokens,
            "keep_last": max(0, cfg.keep_last),
            "keep_best": max(0, cfg.keep_best),
            "raw_sample_tokens": raw_stats["tokens"],
            "raw_total_tokens": raw_total,
            "raw_control_tokens": raw_stats["control"],
            "raw_decision_tokens": raw_stats["decision"],
            "raw_validation_tokens": raw_stats["validation"],
            "raw_control_ratio": round(raw_stats["control"] / raw_total, 6),
            "raw_decision_ratio": round(raw_stats["decision"] / raw_total, 6),
            "seq_len": cfg.seq_len,
            "val_ratio": VAL_RATIO,
            "split_seed": cfg.seed,
        }
        self._prepared = True
        return self.train_meta

    def _epoch_order(self, epoch: int) -> List[int]:
        """第 ``epoch`` 轮的分块顺序：固定种子洗牌 → 按 rank 切片。

        顺序只由 ``(seed, epoch)`` 决定，所以 kill 后重跑能重建出同一份顺序；
        多卡时每卡只拿自己那一片（``order[rank::world]``）。
        """
        rng = random.Random(self.cfg.seed + 1000003 * epoch)
        order = list(range(len(self.train_blocks)))
        rng.shuffle(order)
        if self.dist.enabled:
            order = order[self.dist.rank::self.dist.world_size]
        return order

    def _batches(self, start_epoch: int = 0, start_pos: int = 0,
                 ) -> Iterator[Dict[str, List[List[Any]]]]:
        """确定性 micro-batch 流；``(start_epoch, start_pos)`` 就是续训游标。"""
        step_blocks = max(1, self.cfg.batch_size) * max(1, self.cfg.grad_accum)
        epoch, pos = max(0, start_epoch), max(0, start_pos)
        order = self._epoch_order(epoch)
        while True:
            if pos + step_blocks > len(order):
                epoch += 1
                pos = 0
                order = self._epoch_order(epoch)
                continue
            idx = order[pos:pos + step_blocks]
            pos += step_blocks
            self.cursor = {"epoch": epoch, "pos": pos}
            for start in range(0, len(idx), max(1, self.cfg.batch_size)):
                part = idx[start:start + max(1, self.cfg.batch_size)]
                yield {
                    "input_ids": [self.train_blocks[i] for i in part],
                    "targets": [self._target(self.train_blocks[i]) for i in part],
                    "loss_weights": [self.train_weights[i] for i in part],
                    "type_ids": [self.train_types[i] for i in part],
                }

    @staticmethod
    def _target(block: List[int]) -> List[int]:
        return block[1:] + [0]

    # ---- 训练 -----------------------------------------------------------
    def train(self) -> Dict[str, Any]:
        torch = self.torch
        from lightprism.device import autocast_context

        if not self._prepared:
            self.prepare_data()

        cfg = self.cfg
        warmup = cfg.warmup if cfg.warmup > 0 else max(3, cfg.steps // 50)

        resume_path = self._resume_path()
        if resume_path is not None:
            if not resume_path.is_file():
                raise SystemExit(f"【中止】--resume 指定的 checkpoint 不存在：{resume_path}")
            self.load_checkpoint(resume_path)
            if self.dist.is_main:
                print(f"[resume] 从 {resume_path} 恢复：step={self.step_count} "
                      f"cursor={self.cursor} best_val={self.best_val}", flush=True)
        start = max(0, min(self.step_count, cfg.steps))
        self._write_env()

        self.model.train()
        t0 = time.time()
        batches = self._batches(self.cursor["epoch"], self.cursor["pos"])
        best_val: Optional[float] = self.best_val
        best_step = self.best_step
        val_at_best = best_val if best_val is not None else 0.0
        val_history: List[Dict[str, Any]] = []
        overfit_step: Optional[int] = None
        tokens_per_step = (cfg.batch_size * cfg.seq_len
                           * max(1, self.dist.world_size))
        stop = cfg.steps
        if cfg.max_steps_this_run and cfg.max_steps_this_run > 0:
            stop = min(cfg.steps, start + cfg.max_steps_this_run)

        try:
            for step in range(start, stop):
                lr = cosine_lr(step, cfg.steps, cfg.base_lr, warmup)
                for group in self.optim.param_groups:
                    group["lr"] = lr

                total_loss = 0.0
                last = None
                for _ in range(cfg.grad_accum):
                    batch = next(batches)
                    input_ids = torch.tensor(batch["input_ids"], dtype=torch.long,
                                             device=self.device)
                    targets = torch.tensor(batch["targets"], dtype=torch.long,
                                           device=self.device)
                    weights = torch.tensor(batch["loss_weights"], dtype=torch.float32,
                                           device=self.device)
                    types = torch.tensor(batch["type_ids"], dtype=torch.long,
                                         device=self.device)
                    with autocast_context(torch, self.plan):
                        logits, loss = self.model(input_ids, targets, loss_weights=weights)
                    # grad_accum 的内在缩放与 DDP 的 all-reduce 平均必须同向：
                    # 每个 micro-batch 除 accum，DDP 再对各卡取平均。
                    scaled = loss / cfg.grad_accum
                    if self.scaler is not None:
                        self.scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                    total_loss += float(loss.detach())
                    last = (input_ids, logits, targets, types)

                loss_t = torch.tensor(total_loss / cfg.grad_accum, dtype=torch.float64,
                                      device=self.device)
                all_reduce_mean(torch, loss_t, max(1, self.dist.world_size))

                if self.scaler is not None:
                    self.scaler.unscale_(self.optim)
                grad_norm = self._grad_norm()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                if self.scaler is not None:
                    self.scaler.step(self.optim)
                    self.scaler.update()
                else:
                    self.optim.step()
                self.optim.zero_grad(set_to_none=True)
                self.step_count += 1

                record: Dict[str, Any] = {
                    "step": step + 1,
                    "loss": round(float(loss_t), 5),
                    "lr": round(lr, 8),
                    "elapsed_s": round(time.time() - t0, 2),
                    "grad_norm": round(grad_norm, 4),
                    # 全局吞吐：world_size 已计入，单卡时就是本机吞吐
                    "tok_per_s": round(tokens_per_step * (step + 1 - start)
                                       / max(time.time() - t0, 1e-6), 1),
                }
                if last is not None:
                    record["token_loss"] = self._type_stats(last[1], last[2], last[3])
                if cfg.type_grad_norm_every and (step + 1) % cfg.type_grad_norm_every == 0 \
                        and last is not None:
                    record["grad_norm_by_type"] = self._type_grad_norm(
                        last[0], last[2], last[3])

                if cfg.eval_every and (step + 1) % cfg.eval_every == 0:
                    val = self.evaluate()
                    record["val_loss"] = val["loss"]
                    val_history.append({"step": step + 1, "val_loss": val["loss"]})
                    if best_val is None or val["loss"] < best_val:
                        best_val = val["loss"]
                        best_step = step + 1
                        val_at_best = val["loss"]
                        self.best_val, self.best_step = best_val, best_step
                    elif overfit_step is None and val["loss"] > val_at_best * 1.01:
                        # 相对历史最优回升 >1%：记为过拟合起点（只记第一次）。
                        overfit_step = step + 1

                # 先入 history 再存 checkpoint：否则 last.pt 里少当步记录，
                # 续训后的曲线会缺一格（T-0575 测试抛住过这个顺序问题）。
                self.history.append(record)
                if (cfg.keep_best and self.dist.is_main and self.best_val is not None
                        and record.get("val_loss") == self.best_val):
                    save_checkpoint_atomic(torch, Path(cfg.out_dir), "best",
                                           self._checkpoint_payload())
                # 只保留 best-1 + last-1：last 写在固定文件名上，不会累积
                if cfg.keep_last and self.dist.is_main:
                    save_checkpoint_atomic(torch, Path(cfg.out_dir), "last",
                                           self._checkpoint_payload())

                if cfg.log_every and (step + 1) % cfg.log_every == 0 and self.dist.is_main:
                    print(json.dumps(record, ensure_ascii=False), flush=True)
                barrier(torch)
        except KeyboardInterrupt:
            # 作业超墙钟 / 手动 Ctrl-C：先把可续训的 last.pt 落盘，再向上报
            if self.dist.is_main:
                save_checkpoint_atomic(torch, Path(cfg.out_dir), "last",
                                       self._checkpoint_payload())
                print(f"\n[interrupt] 已在 step={self.step_count} 写 last.pt；"
                      f"续跑：--resume auto --steps {cfg.steps}", flush=True)
            raise
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                self._report_oom(exc)
                raise SystemExit(2) from None
            raise

        summary = {
            "steps": cfg.steps,
            "step_count": self.step_count,
            "resumed_from": str(resume_path) if resume_path else "",
            "final_loss": self.history[-1]["loss"] if self.history else None,
            "first_loss": self.history[0]["loss"] if self.history else None,
            "best_val_loss": best_val,
            "best_val_step": best_step if best_val is not None else None,
            "overfit_step": overfit_step,
            "val_history": val_history,
            "tokens_seen": cfg.steps * cfg.batch_size * cfg.seq_len * max(1, self.dist.world_size),
            "params": self.raw_model.count_parameters(),
            "params_non_embedding": self.raw_model.count_parameters(non_embedding=True),
            "vocab_size": self.vocab.vocab_size,
            "device": self.plan.device,
            "amp": self.plan.amp,
            "world_size": self.dist.world_size,
            "dist_backend": self.dist.backend,
            "loss_mask": cfg.loss_mask,
            "structure_weight": cfg.structure_weight,
            "peak_mem_mb": self._peak_mem_mb(),
            "elapsed_s": round(time.time() - t0, 2),
            "dataset": self.train_meta,
        }
        return summary

    def _peak_mem_mb(self) -> Optional[float]:
        cuda = getattr(self.torch, "cuda", None)
        if cuda is None or not cuda.is_available():
            return None
        try:
            return round(cuda.max_memory_allocated() / (1024 ** 2), 1)
        except Exception:  # noqa: BLE001
            return None

    def evaluate(self) -> Dict[str, Any]:
        torch = self.torch
        self.model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for block in self.val_blocks:
                ids = torch.tensor([block], dtype=torch.long, device=self.device)
                tgt = torch.tensor([self._target(block)], dtype=torch.long,
                                   device=self.device)
                w = torch.tensor([[1.0] * len(block)], dtype=torch.float32,
                                 device=self.device)
                _, loss = self.model(ids, tgt, loss_weights=w)
                total += float(loss)
                n += 1
        self.model.train()
        return {"loss": round(total / max(n, 1), 5), "blocks": n}

    def _grad_norm(self) -> float:
        """全局梯度 L2 范数；DDP 下 all-reduce 后各卡看到同一个值。"""
        torch = self.torch
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        for p in self.raw_model.parameters():
            if p.grad is not None:
                total += p.grad.detach().double().pow(2).sum()
        all_reduce_sum(torch, total)
        return float(total.sqrt())

    def _type_stats(self, logits: Any, targets: Any, types: Any) -> Dict[str, Any]:
        """用最后一个 micro-batch 的 logits 算按 token 类型的 loss 与 token 数。"""
        torch = self.torch
        per = torch.nn.functional.cross_entropy(
            logits.detach().reshape(-1, logits.size(-1)).float(),
            targets.reshape(-1), reduction="none").view(targets.shape)
        stats: Dict[str, Any] = {}
        for name in TOKEN_TYPES:
            mask = types == token_type_id(name)
            n = int(mask.sum())
            if n:
                stats[name] = {"n": n, "loss": round(float(per[mask].mean()), 5)}
        return stats

    def _type_grad_norm(self, input_ids: Any, targets: Any, types: Any) -> Dict[str, float]:
        """按 token 类型分别求梯度范数（每类一次前向+反向；默认 0 = 不开）。"""
        torch = self.torch
        from lightprism.device import autocast_context

        params = [p for p in self.raw_model.parameters() if p.requires_grad]
        out: Dict[str, float] = {}
        try:
            for name in TOKEN_TYPES:
                mask = types == token_type_id(name)
                if not bool(mask.any()):
                    continue
                self.raw_model.zero_grad(set_to_none=True)
                with autocast_context(torch, self.plan):
                    logits, _ = self.raw_model(input_ids)
                per = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    targets.reshape(-1), reduction="none").view(targets.shape)
                loss = per[mask].mean()
                grads = torch.autograd.grad(loss, params, allow_unused=True)
                total = 0.0
                for grad in grads:
                    if grad is not None:
                        total += float(grad.detach().pow(2).sum())
                out[name] = round(math.sqrt(total), 4)
        finally:
            self.raw_model.zero_grad(set_to_none=True)
        return out

    def _write_env(self) -> None:
        if not self.dist.is_main:
            return
        out = Path(self.cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "env.json").write_text(
            json.dumps(env_fingerprint(self.torch, self.plan, self.dist),
                       ensure_ascii=False, indent=2), encoding="utf-8")

    def _checkpoint_payload(self) -> Dict[str, Any]:
        return {
            "model": self.raw_model.state_dict(),
            "optim": self.optim.state_dict(),
            "step": self.step_count,
            "best_val": self.best_val,
            "best_step": self.best_step,
            "history": self.history,
            "rng": rng_state(self.torch),
            "data_cursor": dict(self.cursor),
            "model_config": asdict(self.model_cfg),
            "train_config": asdict(self.cfg),
            "tokenizer_layout": self.vocab.save_layout(),
            "dataset": self.train_meta,
            "runtime": self.plan.to_dict(),
            "dist": self.dist.to_dict(),
        }

    def _resume_path(self) -> Optional[Path]:
        raw = (self.cfg.resume or "").strip()
        if not raw:
            return None
        return Path(raw if raw != "auto" else Path(self.cfg.out_dir) / "last.pt")

    def load_checkpoint(self, path: Path) -> Dict[str, Any]:
        """恢复 model / optimizer / 步数 / 数据游标 / RNG。"""
        torch = self.torch
        payload = torch.load(path, map_location=self.device, weights_only=False)
        state = payload.get("model") or payload.get("state_dict") or {}
        missing, unexpected = self.raw_model.load_state_dict(state, strict=False)
        if self.dist.is_main and (missing or unexpected):
            print(f"[resume] 权重键差异 missing={len(missing)} unexpected={len(unexpected)}",
                  flush=True)
        if payload.get("optim"):
            try:
                self.optim.load_state_dict(payload["optim"])
            except (ValueError, KeyError) as exc:
                raise SystemExit(f"【中止】optimizer 状态恢复失败：{exc}") from None
        self.step_count = int(payload.get("step") or 0)
        self.history = list(payload.get("history") or [])
        self.best_val = payload.get("best_val")
        self.best_step = int(payload.get("best_step") or 0)
        cursor = payload.get("data_cursor") or {}
        self.cursor = {"epoch": int(cursor.get("epoch") or 0),
                       "pos": int(cursor.get("pos") or 0)}
        restore_rng_state(torch, payload.get("rng") or {})
        return payload

    def _report_oom(self, exc: BaseException) -> None:
        cfg = self.cfg
        print(
            "\n【显存不足】训练中止：%s\n"
            "建议按顺序调：① --seq-len 减半（当前 %d）；② --batch-size 减半（当前 %d）；"
            "③ 加 --activation-checkpointing；④ 用 --grad-accum 补回等效 batch。\n"
            "命令例：--seq-len %d --batch-size %d --grad-accum %d --activation-checkpointing"
            % (exc, cfg.seq_len, cfg.batch_size, max(64, cfg.seq_len // 2),
               max(1, cfg.batch_size // 2), cfg.grad_accum * 2),
            flush=True)

    # ---- 持久化 ---------------------------------------------------------
    def save(self, path: Optional[str] = None) -> Path:
        torch = self.torch
        out = Path(path or self.cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if not self.dist.is_main:
            barrier(torch)
            return out / "model.pt"
        # model.pt 是「可直接拿去评测」的成品；last/best.pt 是续训用
        save_checkpoint_atomic(torch, out, "model", self._checkpoint_payload())
        (out / "train_log.json").write_text(
            json.dumps({"config": asdict(self.cfg), "history": self.history,
                        "dataset": self.train_meta,
                        "env": env_fingerprint(torch, self.plan, self.dist)},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        barrier(torch)
        return out / "model.pt"


def cosine_lr(step: int, total: int, base_lr: float, warmup: int,
              min_ratio: float = 0.1) -> float:
    """线性 warmup + 余弦衰减（与 ``train.py`` 同口径）。"""
    if total <= 0:
        raise ValueError("total 必须为正")
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    if step >= total:
        return base_lr * min_ratio
    progress = (step - warmup) / max(total - warmup, 1)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LightPrism demo checkpoint 训练（T-0332 / T-0347）")
    p.add_argument("--config", default="configs/demo-3m.json", help="模型配置 JSON")
    p.add_argument("--data", help="预留：自定义训练 JSONL（默认走统一目录）")
    p.add_argument("--data-dir", default="", help="统一数据目录（默认 data/unified）")
    p.add_argument("--build-unified", action="store_true", help="重建 data/unified 后再训练")
    p.add_argument("--build-only", action="store_true", help="只重建 data/unified，不训练")
    p.add_argument("--check-jobs", type=int, default=8, help="light ai check 并发数")
    p.add_argument("--skip-light-check", action="store_true", help="跳过 light ai check（不推荐）")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=0, help="0 = 自动 2%%（最少 3 步）")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--control-weight", type=float, default=0.35,
                   help="T-0576：默认 0.35（旧口径 3.0 会把结构 token 挤满序列）")
    p.add_argument("--sft-repeat", type=int, default=1)
    p.add_argument("--translate-repeat", type=int, default=1)
    p.add_argument("--decision-repeat", type=int, default=1,
                   help="T-0576：默认 1，单 epoch 同一决策样本不重复抬占比")
    p.add_argument("--err-repeat", type=int, default=1)
    p.add_argument("--corpus-limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=SPLIT_SEED)
    p.add_argument("--light-root", default=str(DEFAULT_LIGHT_ROOT))
    p.add_argument("--device", default="auto",
                   help="auto（默认）/ cpu / cuda / cuda:N / gpu / dcu")
    p.add_argument("--amp", default="auto",
                   help="auto（默认）/ bf16 / fp16 / off")
    p.add_argument("--smoke", action="store_true", help="训练后跑 32 token 冒烟生成")
    # ---- T-0575 规模化（新参数只走 CLI/env，不动 configs/*.json）----
    p.add_argument("--no-loss-mask", action="store_true",
                   help="关闭任务/提示段掩码，回到旧口径（文本 1.0 / 控制 token --control-weight）")
    p.add_argument("--structure-weight", type=float, default=DEFAULT_STRUCTURE_WEIGHT,
                   help="结构 token 的 loss 权重（只作用于结构位置，默认 0.3）")
    p.add_argument("--literal-loss-weight", type=float, default=1.0,
                   help="T-1602：<CODE> 内数字/引号字符串字面量 token 的 loss 权重（默认 1.0=旧行为）")
    p.add_argument("--copy-loss-weight", type=float, default=1.0,
                   help="T-1701：仅题面内完整字面量（copy-aligned）代码 token 的 loss 权重（默认 1.0=旧行为）")
    p.add_argument("--prompt-style", choices=("format", "task"), default="format",
                   help="T-0612：format（默认，带 <FORMAT> 前缀）/ task（从 <TASK> 开始，与评测同构）")
    p.add_argument("--resume", default="",
                   help="断点续训：checkpoint 路径，或 auto（= out_dir/last.pt）")
    p.add_argument("--activation-checkpointing", action="store_true",
                   help="激活重算：省显存，多一次前向")
    p.add_argument("--type-grad-norm-every", type=int, default=0,
                   help=">0 时每 N 步做一次按 token 类型的梯度范数探针")
    p.add_argument("--dist-backend", default=os.environ.get("LP_DIST_BACKEND", "auto"),
                   help="分布式后端：auto / nccl / hccl / gloo")
    p.add_argument("--keep-best", type=int, default=1, help="保留几个 best checkpoint（默认 1）")
    p.add_argument("--keep-last", type=int, default=1, help="保留几个 last checkpoint（默认 1）")
    p.add_argument("--max-steps", type=int, default=0,
                   help="本次运行最多再跑几步（0 = 跑到 --steps）；用于分段跑 / 模拟被 kill")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config_path = ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)

    if args.build_unified:
        build_unified(light_root=args.light_root, jobs=args.check_jobs,
                      skip_check=args.skip_light_check)
        if args.build_only:
            return 0

    model_cfg = _load_model_config(config_path) if config_path.is_file() else {}

    cfg = DemoTrainConfig(
        config=str(config_path),
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        base_lr=args.lr,
        warmup=args.warmup,
        log_every=args.log_every,
        eval_every=args.eval_every,
        seed=args.seed,
        light_root=args.light_root,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        control_weight=args.control_weight,
        sft_repeat=args.sft_repeat,
        translate_repeat=args.translate_repeat,
        decision_repeat=args.decision_repeat,
        err_repeat=args.err_repeat,
        corpus_limit=args.corpus_limit,
        device=args.device,
        amp=args.amp,
        model=model_cfg,
        loss_mask=not args.no_loss_mask,
        structure_weight=args.structure_weight,
        literal_loss_weight=args.literal_loss_weight,
        copy_loss_weight=args.copy_loss_weight,
        prompt_style=args.prompt_style,
        resume=args.resume,
        activation_checkpointing=args.activation_checkpointing,
        type_grad_norm_every=args.type_grad_norm_every,
        dist_backend=args.dist_backend,
        keep_best=args.keep_best,
        keep_last=args.keep_last,
        max_steps_this_run=args.max_steps,
    )
    trainer = DemoTrainer(cfg)
    summary = trainer.train()
    ckpt = trainer.save()
    result: Dict[str, Any] = {"summary": summary, "checkpoint": str(ckpt)}
    if args.smoke:
        from .smoke import run_smoke

        result["smoke"] = run_smoke(ckpt, max_new_tokens=32).as_dict()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
