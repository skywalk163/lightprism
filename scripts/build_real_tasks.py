# -*- coding: utf-8 -*-
"""T-0560 真实任务-代码对构建器：从 light 仓里**真跑通过**的程序里取 task→code 对。

## 为什么要这个脚本

现有 SFT 是模板堆出来的（``json_tasks`` 300 条同一套 ``file_list``/``diagnostic`` 模板，
``code_tasks`` 63 条），300m_2000 的自由生成因此出现模板拼接（
``打印(替换字符串(文, " ", ""))`` 拼进偶数判断）、重复退化
（``打印(f" + 转字符串(f" + …``）和「错误代码配 PASS」。继续放大决策样本只会放大这些。

本脚本换一头取数据：**真实程序 → 反推任务 → 现跑 check 拿 PASS 证据**。三条纪律：

1. **PASS 只能来自现跑**。每个候选都过 ``light ai check --json --no-corpus --run``，
   只收 ``ok=true``；跑不起来（仓缺失/超时/子进程崩）与「真跑出错误」分开记账，
   绝不把前者包装成通过。
2. **描述只从代码里有的东西反推**：文件头注释、段落名、导出符号、字面量、真实调用。
   代码里没有的能力不写进描述；描述两两不同（撞了就用来源文件区分）。
3. **不许拿模板凑数**。某类真实代码不够就少收，并在报告里写清「候选多少、跑挂多少、
   为什么不够」，而不是复制粘贴凑到 20 条。

## 用法

```
# 构建（默认读 LIGHT_ROOT / 同级 ../light / 常见检出路径）
PYTHONPATH=src python scripts/build_real_tasks.py

# 只校验已有产物（不跑 light、不联网，验收用）
PYTHONPATH=src python scripts/build_real_tasks.py --validate data/sft/real_tasks.jsonl
```

``--jobs`` 控制并发（默认 4：light check 每次 ~10s，6 核机器上 4 路最稳）。
检查结果按「文件内容 sha256」缓存到系统临时目录，重跑只补没查过的文件。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
SFT_DIR = ROOT / "data" / "sft"
REAL_TASKS_PATH = SFT_DIR / "real_tasks.jsonl"
MANIFEST_PATH = SFT_DIR / "manifest.json"
REPORT_PATH = ROOT / "reports" / "真实任务数据报告.md"

#: 既有 363 条 SFT 的三个文件。sha256 只校验、不改写。
SFT_FILES: Tuple[str, ...] = ("json_tasks.jsonl", "code_tasks.jsonl", "train_sequences.jsonl")

#: 六类真实任务（id, 中文名）。顺序即「同等证据下」的归类优先级。
CATEGORIES: Tuple[Tuple[str, str], ...] = (
    ("file_sort", "文件排序"),
    ("json_field", "读 JSON 字段"),
    ("text_count_replace", "文本计数/替换"),
    ("list_stats", "列表统计"),
    ("arithmetic_function", "简单算术函数"),
    ("threshold_diagnostic", "阈值诊断"),
)
CATEGORY_IDS: Tuple[str, ...] = tuple(cid for cid, _ in CATEGORIES)
CATEGORY_LABELS: Dict[str, str] = dict(CATEGORIES)

#: 第七桶：能跑通、但行为不落在上面六类的真实程序（语言特性示范、类/异常/模块练习等）。
#: **它不参与六类的「每类 ≥20」配额**，只为把总条数做到 120 时用真实程序补齐，
#: 绝不用它替代六类里的缺口 —— 缺口在报告里单独说明。
GENERAL_CATEGORY = "general_real_task"
CATEGORY_LABELS[GENERAL_CATEGORY] = "通用真实程序"
# 归类所需的最小证据分：1 分的弱命中（例如仅出现一次「包含」）不足以贴类别标签。
MIN_SIGNAL_SCORE = 2
ALL_CATEGORY_IDS: Tuple[str, ...] = CATEGORY_IDS + (GENERAL_CATEGORY,)
SOFT_CAP_GENERAL = 60

MIN_TOTAL = 120
MIN_PER_CATEGORY = 20
#: 每类软上限：先留余量，最后再按配额回填稀缺类别。
SOFT_CAP_PER_CATEGORY = 26
MAX_DUP_RATIO = 0.10

SOURCE = "human_edit"
SOURCE_KIND = "real_task"

#: 单个候选文件大小上限：太小是空壳，太大跑一次要几分钟且多半需要外部依赖。
MIN_BYTES = 60
MAX_BYTES = 20000
#: 体检阈值：去掉注释/文档串后至少要这么多条语句，否则是空壳或纯声明模块。
MIN_BODY_LINES = 5

#: 不进候选的目录：编译器自身、测试夹具与历史归档。
#: 注意：``stdlib/`` 与 ``antlrparser/`` **保留**——它们是光明仓里真实可运行的模块
#: （文件匹配、JSONL、CSV 读写等），只是其中的 Python 体靠体检挡掉，而不是靠目录名一刀切。
EXCLUDED_DIRS: Tuple[str, ...] = (
    "vscode-extension/", "lsp/", "docs/", "docs-site/", "registry/", "playground/",
    "skills/", "第三轮留档/", "第四轮留档/", ".claude/", "light_agent/", "_scratch",
)
#: 这些目录优先探（写完的真程序多）；排序只影响配额回填顺序，不影响收录判定。
PREFERRED_PREFIXES: Tuple[str, ...] = (
    "examples/", "benchmarks/programs/", "edu/", "contrib/", "tools/",
    "src/templates/", "demo/", "demos/", "lighttests/", "tests/",
)

CHECK_TIMEOUT_S = 180          # 整次 check 的墙钟上限
RUN_TIMEOUT_S = 30             # 传给 light 的 --run 超时（Windows 冷启动就要 10s+）
CHECK_CACHE_NAME = "lightprism_real_tasks_check.jsonl"

# ---- 源码信号 -------------------------------------------------------------
# 这些正则只在「判断这段代码实际在干什么」时用，命中项原样写进样本 meta 供人工复核。
SIGNAL_PATTERNS: Dict[str, str] = {
    "file_ops": r"列表文件|匹配文件|文件名|扩展名|读取文件|写入文件|文件存在|创建目录|遍历目录|删除文件",
    "sort": r"排序|排好|按.{0,6}排",
    "json": r"JSON|json\.|解析JSON|读JSONL|JSONL",
    "field": r"字段|字典获取|\w+\[\"",
    # 去掉「包含」：普通注释里到处都有，单靠它命中会把无关程序错贴成文本类。
    "text_ops": r"替换|计数|出现次数|分割字符串|切分|子串|字符串长度|截取",
    "list_stats": r"求和|总和|平均值|均值|最大值|最小值|列表长度|统计|累计",
    "arith_func": r"阶乘|素数|斐波那契|公约数|平方|取模|余数",
    "arith_word": r"加|减|乘|除以|除|求余|算术|运算",
    "threshold": r"阈值|等级|评级|告警|判定|诊断|超过|不低于|高于|低于|合格|优秀|不及格",
    "compare": r"如果|若|当",
    "dict_field": r"字典|\[\s*\"[^\"]+\"\s*\]",
}
_SIGNAL_RE: Dict[str, re.Pattern[str]] = {k: re.compile(v) for k, v in SIGNAL_PATTERNS.items()}

#: 光明关键字：用来把「光明程序」和「`.light` 后缀里的 Python 代码」区分开。
LIGHT_KEYWORDS: Tuple[str, ...] = (
    "设为", "段落", "打印", "印(", "印 ", "如果", "遍历", "当 ", "返回", "导出",
    "尝试", "捕获", "否则", "之长度", "列表长度", "字典获取", "字典设置", "列表追加",
)
PY_LINE_RE = re.compile(r"^\s*(?:def|class|import|from)\s+\w", re.M)
SECTION_RE = re.compile(r"^\s*段落\s+([^\s(（:：]+)", re.M)
EXPORT_RE = re.compile(r"^\s*导出\s+([^。\n]+)", re.M)
PRINT_LITERAL_RE = re.compile(r"(?:打印|印)\(\s*[\"'「“]([^\"'」”]{2,24})[\"'」”]")

#: 每类的「能力短语」——只在证据命中该类别时才允许写进描述。
CATEGORY_CAPABILITY: Dict[str, str] = {
    "file_sort": "拿到文件清单并排序",
    "json_field": "解析 JSON 文本、按字段取值",
    "text_count_replace": "对文本做计数、替换、切分",
    "list_stats": "对列表求和、求均值与极值",
    "arithmetic_function": "用段落封装算术计算",
    "threshold_diagnostic": "按阈值判断并给出结论",
    GENERAL_CATEGORY: "独立跑通一段完整的光明程序",
}


# ---- 基础工具 -------------------------------------------------------------
def sha256_text(text: str) -> str:
    """与既有 SFT 产物同口径：CRLF 归一后再算 sha256。"""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """文件内容 sha256，先把 CRLF 归一成 LF 再算。

    与 ``lightprism.runtime.err_samples._sha256`` 同口径：manifest 里既有三个文件的
    sha 就是这么算的，直接 hash ``read_bytes()`` 会在 Windows 检出（CRLF）上对不上。
    """
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def strip_comments_and_docstrings(text: str) -> List[str]:
    """去掉注释行与 ``\"\"\"`` 文档串，返回剩下的语句行（去首尾空白）。"""
    out: List[str] = []
    in_doc = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith('"""') or line.startswith("'''"):
            in_doc = not in_doc
            continue
        if in_doc or not line or line.startswith("#"):
            continue
        out.append(line)
    return out


def file_matches_sha(path: str | Path, expect: str) -> bool:
    """既有 SFT 三个文件的 sha 口径不统一（``json_tasks``/``code_tasks`` 记的是原始字节，
    ``train_sequences`` 走的是 :func:`err_samples._sha256` 的 CRLF→LF 归一）。
    校验「没被改动」两种算法都要认，否则会在 Windows 检出上假红。"""
    raw = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return expect in (raw, sha256_file(path))


def light_roots_from_cli(values: Sequence[str]) -> List[Path]:
    """解析 light 仓根目录：显式参数 > ``LIGHT_ROOT`` > 常见检出位置。"""
    roots: List[Path] = []
    for raw in values:
        if raw:
            roots.append(Path(raw).expanduser())
    env = os.environ.get("LIGHT_ROOT", "").strip()
    if env and not env.startswith("/path/to"):
        roots.append(Path(env).expanduser())
    for cand in (ROOT.parent / "light", Path("G:/github/light"), Path("C:/dswork/light")):
        roots.append(cand)
    good: List[Path] = []
    for path in roots:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if (resolved / "cli" / "light.py").is_file() and resolved not in good:
            good.append(resolved)
    return good


# ---- 候选发现与体检 -------------------------------------------------------
@dataclass
class Candidate:
    root: Path
    rel: str
    size: int
    text: str

    @property
    def origin(self) -> str:
        return f"light/{self.rel}"

    @property
    def dedup_key(self) -> str:
        return sha256_text(self.text)


@dataclass
class Reject:
    origin: str
    reason: str
    detail: str = ""

    def as_dict(self) -> Dict[str, str]:
        return {"origin": self.origin, "reason": self.reason, "detail": self.detail}


def discover_candidates(roots: Sequence[Path], max_bytes: int = MAX_BYTES) -> List[Candidate]:
    """遍历 light 仓找可当候选的 ``.light`` 文件（去重按内容 sha）。"""
    seen: set[str] = set()
    found: List[Candidate] = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in (".git", "node_modules", "__pycache__", "venv", ".pytest_cache")
            )
            for name in sorted(filenames):
                if not name.endswith(".light"):
                    continue
                path = Path(dirpath) / name
                rel = path.relative_to(root).as_posix()
                if any(rel.startswith(d) or f"/{d}" in rel for d in EXCLUDED_DIRS):
                    continue
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                if size < MIN_BYTES or size > max_bytes:
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                key = sha256_text(text)
                if key in seen:
                    continue
                seen.add(key)
                found.append(Candidate(root=root, rel=rel, size=size, text=text))
    found.sort(key=_candidate_priority)
    return found


def _candidate_priority(cand: Candidate) -> Tuple[int, int, str]:
    """真程序多的目录先试；同目录内小文件先试（跑得快、依赖少）。"""
    rank = len(PREFERRED_PREFIXES)
    for i, prefix in enumerate(PREFERRED_PREFIXES):
        if cand.rel.startswith(prefix):
            rank = i
            break
    return (rank, cand.size, cand.rel)


def quality_gate(cand: Candidate) -> Optional[Reject]:
    """体检：不是「能跑的真光明程序」就退回去，并给出可复核的理由。"""
    body = strip_comments_and_docstrings(cand.text)
    if len(body) < MIN_BODY_LINES:
        return Reject(cand.origin, "too_short", f"有效语句 {len(body)} 行 < {MIN_BODY_LINES}")
    if all(line.startswith("导出") for line in body):
        return Reject(cand.origin, "export_only", "正文只有导出声明，没有可执行实现")
    py_lines = len(PY_LINE_RE.findall(cand.text))
    light_hits = sum(cand.text.count(kw) for kw in LIGHT_KEYWORDS)
    if py_lines >= 2 and py_lines * 3 >= max(light_hits, 1):
        return Reject(cand.origin, "python_code", f"def/class/import 行 {py_lines} 条、光明关键字 {light_hits} 处")
    if not any(kw in cand.text for kw in ("段落", "设为", "打印", "印(", "印 ", "遍历", "如果", "当 ")):
        return Reject(cand.origin, "no_light_statement", "找不到光明语法主干（段落/设为/打印/遍历/如果）")
    return None


# ---- 行为归类 -------------------------------------------------------------
@dataclass
class Classification:
    scores: Dict[str, int] = field(default_factory=dict)
    evidence: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def ranked(self) -> List[Tuple[str, int]]:
        """按分数降序、同分按 :data:`CATEGORY_IDS` 顺序返回。"""
        order = {cid: i for i, cid in enumerate(CATEGORY_IDS)}
        items = [(cid, s) for cid, s in self.scores.items() if s > 0]
        return sorted(items, key=lambda kv: (-kv[1], order[kv[0]]))

    @property
    def best(self) -> Optional[str]:
        ranked = self.ranked
        return ranked[0][0] if ranked else None


def classify_source(text: str) -> Classification:
    """按源码里**真实出现**的调用/关键字打分归类；没命中就不归类（宁缺毋滥）。

    打分不是"猜意图"，是"数证据"：
    - 文件类：要有文件 API（``列表文件``/``读取文件``/``扩展名``…）**且**有排序动作；
    - JSON 类：要有 ``JSON``/``json.`` **且**有字段取值（``字段``/``字典获取``/``x["k"]``）；
    - 文本类：替换/计数/切分这类字符串动作 ≥2 个算强，1 个算弱；
    - 列表统计：求和、均值、极值、统计口径关键词 ≥2 个；
    - 算术函数：有 ``段落``（带返回）+ 算术/数论关键词；
    - 阈值诊断：有阈值/等级/判定类关键词 **且** 有条件比较。
    """
    hits = {name: sorted(set(rx.findall(text))) for name, rx in _SIGNAL_RE.items()}
    scores: Dict[str, int] = {}
    evidence: Dict[str, List[str]] = {}

    if hits["file_ops"] and hits["sort"]:
        scores["file_sort"] = 4
        evidence["file_sort"] = hits["file_ops"][:4] + hits["sort"][:2]
    if hits["json"]:
        strong = bool(hits["field"])
        scores["json_field"] = 4 if strong else 2
        evidence["json_field"] = hits["json"][:3] + (hits["field"][:3] if strong else [])
    elif len(hits["dict_field"]) >= 2:
        # 字典取字段＝「读 JSON 字段」在光明里的同一机制（``x["键"]``），证据是可数的键访问
        scores["json_field"] = 2
        evidence["json_field"] = hits["dict_field"][:4]

    text_n = len(hits["text_ops"])
    if text_n:
        scores["text_count_replace"] = 3 if text_n >= 2 else 1
        evidence["text_count_replace"] = hits["text_ops"][:5]

    stats_n = len(hits["list_stats"])
    if stats_n:
        scores["list_stats"] = 3 if stats_n >= 2 else 1
        evidence["list_stats"] = hits["list_stats"][:5]

    arith_words = len(hits.get("arith_word", []))
    if "段落" in text and (hits["arith_func"] or
                           (arith_words >= 2 and re.search(r"返回", text))):
        scores["arithmetic_function"] = 2 + (1 if hits["arith_func"] else 0)
        evidence["arithmetic_function"] = hits["arith_func"][:4] or ["段落", "返回", "算术运算"]

    threshold_hit = bool(hits["threshold"])
    compare_hit = bool(hits["compare"])
    if threshold_hit and compare_hit:
        scores["threshold_diagnostic"] = 3
        evidence["threshold_diagnostic"] = hits["threshold"][:4] + hits["compare"][:1]
    elif threshold_hit and re.search(r"(大于|小于|等于|不低于|超过)", text):
        scores["threshold_diagnostic"] = 2
        evidence["threshold_diagnostic"] = hits["threshold"][:3] + ["比较"]

    return Classification(scores=scores, evidence=evidence)


# ---- 任务描述（从代码实际形状反推） ---------------------------------------
def header_topic(text: str) -> str:
    """取文件头注释当主题；跳过用法/导入行与「示例项目」这类空标题。"""
    generic = ("示例项目", "示例代码", "示例", "演示", "测试文件", "临时文件")
    for raw in text.splitlines()[:12]:
        line = raw.strip()
        if not line:
            continue
        if not line.startswith("#"):
            break
        body = line.lstrip("#").strip().strip("：:")
        if not body or len(body) < 2:
            continue
        if body.startswith(("用法", "示例", "文体", "--", "=====", "从 ", "导入")):
            continue
        if "导入" in body or "用法：" in body:
            continue
        for prefix in ("光明 - ", "光明-", "光明标准库 - ", "光明标准库-", "光明：", "光明 "):
            if body.startswith(prefix):
                body = body[len(prefix):].strip()
                break
        body = re.sub(r"^第\s*\d+\s*课[：:]\s*", "", body)
        body = re.sub(r"^课程\s*\d+[：:]\s*", "", body)
        body = body.strip("。 ")
        if not body or len(body) < 3 or body in generic:
            continue
        if body.endswith(generic):
            continue
        return body
    return ""


def section_names(text: str, limit: int = 3) -> List[str]:
    names: List[str] = []
    for name in SECTION_RE.findall(text):
        name = name.strip("：:")
        if name and name not in names and not name.startswith("_"):
            names.append(name)
    return names[:limit]


def export_names(text: str, limit: int = 3) -> List[str]:
    names: List[str] = []
    for chunk in EXPORT_RE.findall(text):
        for part in re.split(r"[,，、\s]+", chunk):
            part = part.strip("。 ")
            if part and part not in names:
                names.append(part)
    return names[:limit]


def derive_task(text: str, category: str, origin: str,
                evidence: Optional[Sequence[str]] = None) -> str:
    """拼一句**只讲代码里看得见的事实**的任务描述。

    组成：文件头主题（有就用，否则用首段落/类别）+ 证据命中项 + 段落/导出名 + 首个打印字面量。
    不写「要能……」「请实现……」这类能力断言 —— 代码里没有的能力不能出现在描述里。
    """
    label = CATEGORY_LABELS[category]
    topic = header_topic(text)
    secs = section_names(text)
    exports = export_names(text)
    literal = PRINT_LITERAL_RE.search(text)
    literal_text = literal.group(1).strip() if literal else ""
    ev = [e for e in (evidence or []) if e]

    if topic:
        head = f"写一个光明程序：{topic}"
    elif secs:
        head = f"写一个光明程序：包含{secs[0]}等{len(secs)}个段落的程序"
    elif literal_text:
        head = f"写一个光明程序：输出「{literal_text}」这样的小程序"
    else:
        head = f"写一个光明程序：一段完整的{label}示例"

    facts: List[str] = []
    if ev:
        facts.append("涉及 " + "、".join(ev[:4]))
    if category != GENERAL_CATEGORY:
        facts.append(f"归为「{label}」")
    if secs:
        facts.append("段落 " + "、".join(secs))
    if exports and exports != secs:
        facts.append("导出 " + "、".join(exports))
    if literal_text:
        facts.append(f"输出含「{literal_text}」")
    if not facts:
        facts.append("可独立运行")
    return head + "；" + "；".join(facts) + "。"


# ---- 现跑 light ai check --------------------------------------------------
DEFAULT_CHECK_CMD = (
    "python -X utf8 -m cli.light ai check --json --no-corpus --run --timeout "
    f"{RUN_TIMEOUT_S} <file>"
)


@dataclass
class CheckOutcome:
    ok: bool
    rc: Optional[int]
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    error: str = ""
    duration_ms: Optional[int] = None
    elapsed_s: float = 0.0
    from_cache: bool = False

    @property
    def code(self) -> str:
        if self.error:
            return "CHECK_FAIL"
        for diag in self.diagnostics:
            if diag.get("severity") == "error" and diag.get("code"):
                return str(diag["code"])
        return "L0000" if not self.ok else ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "rc": self.rc,
            "diagnostics": self.diagnostics[:3],
            "error": self.error,
            "duration_ms": self.duration_ms,
            "elapsed_s": self.elapsed_s,
        }


class CheckCache:
    """按源码 sha256 缓存 ``light ai check`` 结果，重跑只补没查过的。"""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else Path(tempfile.gettempdir()) / CHECK_CACHE_NAME
        self.entries: Dict[str, CheckOutcome] = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = str(raw.get("sha") or "")
                if not key:
                    continue
                self.entries[key] = CheckOutcome(
                    ok=bool(raw.get("ok")), rc=raw.get("rc"),
                    diagnostics=list(raw.get("diagnostics") or []),
                    error=str(raw.get("error") or ""),
                    duration_ms=raw.get("duration_ms"),
                    from_cache=True,
                )

    def get(self, sha: str) -> Optional[CheckOutcome]:
        return self.entries.get(sha)

    def put(self, sha: str, outcome: CheckOutcome) -> None:
        self.entries[sha] = outcome
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "sha": sha, "ok": outcome.ok, "rc": outcome.rc,
                "diagnostics": outcome.diagnostics[:3], "error": outcome.error,
                "duration_ms": outcome.duration_ms,
            }, ensure_ascii=False) + "\n")


class LightChecker:
    """在 light 仓里对一段源码现跑 ``light ai check``。

    两个实现要点（踩过的坑）：

    * **stdin 必须给 DEVNULL**：被测程序若读 stdin，父进程不关管道就会永久卡住；
    * **输出写文件而不是 PIPE**：``light check`` 会拉起编译器子进程，子进程继承 PIPE 后
      即使父进程被 kill，``communicate()`` 仍可能读不到 EOF —— 写文件 + 超时杀进程树最稳。
    """

    def __init__(self, light_root: Path, timeout: float = CHECK_TIMEOUT_S,
                 run_timeout: int = RUN_TIMEOUT_S) -> None:
        self.light_root = Path(light_root)
        self.timeout = timeout
        self.run_timeout = int(run_timeout)

    def available(self) -> bool:
        return (self.light_root / "cli" / "light.py").is_file()

    def check(self, text: str) -> CheckOutcome:
        if not self.available():
            return CheckOutcome(ok=False, rc=None, error=f"light 仓不可用: {self.light_root}")
        tmp_dir = Path(tempfile.mkdtemp(prefix="real_task_check_"))
        src = tmp_dir / "候选.light"
        out = tmp_dir / "check.out"
        src.write_text(text, encoding="utf-8")
        cmd = [
            sys.executable, "-X", "utf8", "-m", "cli.light", "ai", "check",
            "--json", "--no-corpus", "--run", "--timeout", str(self.run_timeout),
            str(src),
        ]
        started = time.time()
        try:
            with out.open("w", encoding="utf-8", errors="replace") as fh:
                flags = 0
                if os.name == "nt":
                    flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.Popen(
                    cmd, cwd=str(self.light_root), stdout=fh, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, creationflags=flags,
                )
                try:
                    rc = proc.wait(timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    _kill_tree(proc)
                    return CheckOutcome(ok=False, rc=None, error=f"check 超时（{self.timeout}s）",
                                        elapsed_s=round(time.time() - started, 1))
            stdout = out.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return CheckOutcome(ok=False, rc=None, error=f"无法启动 check: {exc}")
        finally:
            for path in (src, out):
                try:
                    path.unlink()
                except OSError:
                    pass
            try:
                tmp_dir.rmdir()
            except OSError:
                pass

        payload = _extract_json(stdout)
        elapsed = round(time.time() - started, 1)
        if payload is None:
            return CheckOutcome(ok=False, rc=rc, error=f"stdout 不是合法 JSON（rc={rc}）: {stdout[:160]!r}",
                                elapsed_s=elapsed)
        return CheckOutcome(
            ok=bool(payload.get("ok")), rc=rc,
            diagnostics=list(payload.get("diagnostics") or []),
            duration_ms=payload.get("duration_ms"), elapsed_s=elapsed,
        )


def _kill_tree(proc: "subprocess.Popen[str]") -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.kill()
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001 - 清理失败不该影响统计
        pass


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """``light check`` 的 stdout 只保证"有一个 JSON 对象"，前后可能混进提示。"""
    text = (text or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


# ---- 构建 ----------------------------------------------------------------
@dataclass
class BuiltSample:
    task: str
    code: str
    category: str
    origin: str
    evidence: List[str]
    check: CheckOutcome
    sha: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "source": SOURCE,
            "steps": [{
                "decisions": {},
                "code": self.code,
                "validation": "PASS",
                "validation_detail": "light ai check --run: ok=true",
            }],
            "meta": {
                "source_kind": SOURCE_KIND,
                "category": self.category,
                "category_label": CATEGORY_LABELS[self.category],
                "category_evidence": self.evidence,
                "origin": self.origin,
                "format": "code",
                "code_sha256": self.sha,
                "light_ai_check": {
                    "command": DEFAULT_CHECK_CMD,
                    "mode": "syntax+run",
                    "ok": self.check.ok,
                    "rc": self.check.rc,
                    "duration_ms": self.check.duration_ms,
                    "diagnostics": self.check.diagnostics[:3],
                    "source_sha256": self.sha,
                },
            },
        }


@dataclass
class BuildStats:
    roots: List[str] = field(default_factory=list)
    candidates: int = 0
    quality_rejected: int = 0
    checked: int = 0
    check_passed: int = 0
    check_failed: int = 0
    check_error: int = 0
    unclassified: int = 0
    library_modules: int = 0
    duplicate_in_new: int = 0
    duplicate_in_sft: int = 0
    accepted: int = 0
    task_collisions: int = 0
    by_category: Dict[str, int] = field(default_factory=dict)
    #: 体检通过、行为证据落在该类别的候选数（含后来跑挂/重复的）
    category_candidates: Dict[str, int] = field(default_factory=dict)
    #: 上述候选里现跑没通过 / 与既有 SFT 撞 sha 的数量，用于缺口原因
    category_check_failed: Dict[str, int] = field(default_factory=dict)
    category_sft_dup: Dict[str, int] = field(default_factory=dict)
    by_origin_dir: Dict[str, int] = field(default_factory=dict)
    rejects: List[Reject] = field(default_factory=list)
    shortfalls: Dict[str, Dict[str, str]] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        return round(self.check_passed / self.checked, 4) if self.checked else 0.0


def existing_sft_codes() -> set[str]:
    """既有 363 条 SFT 的 code sha256 集合（按 CRLF 归一算，与产物口径一致）。"""
    shas: set[str] = set()
    for name in ("json_tasks.jsonl", "code_tasks.jsonl"):
        path = SFT_DIR / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for step in row.get("steps") or []:
                code = str(step.get("code") or "")
                if code.strip():
                    shas.add(sha256_text(code))
    return shas


def plan_categories(built: List[BuiltSample], classifications: Dict[str, Classification]) -> List[BuiltSample]:
    """按证据给样本分配类别：先各归其最强证据，再给稀缺类别回填。

    回填**只在样本本身也支持该类别时**发生（``classifications`` 里的证据），
    不是把无关样本硬塞进某类凑数。
    """
    by_origin = {b.origin: b for b in built}
    assigned: Dict[str, List[BuiltSample]] = defaultdict(list)
    pending: List[BuiltSample] = []

    for sample in built:
        # 阈值 2：单个「包含」这类弱命中不足以给样本贴类别标签，宁可进通用桶。
        ranked = [cid for cid, score in classifications[sample.origin].ranked if score >= MIN_SIGNAL_SCORE]
        placed = False
        for cid in ranked:
            if len(assigned[cid]) < SOFT_CAP_PER_CATEGORY:
                sample.category = cid
                sample.evidence = classifications[sample.origin].evidence.get(cid, [])
                assigned[cid].append(sample)
                placed = True
                break
        if not placed:
            pending.append(sample)

    # 稀缺类别回填：按缺口从大到小，从 pending 里挑「也支持该类」的
    for cid in sorted(CATEGORY_IDS, key=lambda c: len(assigned[c]), reverse=False):
        need = MIN_PER_CATEGORY - len(assigned[cid])
        if need <= 0:
            continue
        for sample in list(pending):
            if need <= 0:
                break
            ranked = [c for c, score in classifications[sample.origin].ranked if score >= MIN_SIGNAL_SCORE]
            if cid in ranked:
                sample.category = cid
                sample.evidence = classifications[sample.origin].evidence.get(cid, [])
                assigned[cid].append(sample)
                pending.remove(sample)
                need -= 1

    # 六类都放不下的真实程序进「通用」桶（只补总量，不冒充六类）
    for sample in pending[:SOFT_CAP_GENERAL]:
        sample.category = GENERAL_CATEGORY
        sample.evidence = sample.evidence or ["源码结构：段落/遍历/条件分支"]
        assigned[GENERAL_CATEGORY].append(sample)

    out: List[BuiltSample] = []
    for cid in ALL_CATEGORY_IDS:
        out.extend(assigned[cid])
    return out


def build(roots: Sequence[Path], jobs: int = 4, limit: int = 0, cache: Optional[CheckCache] = None) -> Tuple[List[BuiltSample], BuildStats]:
    """主流程：发现 → 体检 → 现跑 check → 去重 → 归类 → 配额。"""
    from concurrent.futures import ThreadPoolExecutor

    stats = BuildStats(roots=[str(r) for r in roots])
    cache = cache or CheckCache()
    candidates = discover_candidates(roots)
    if limit:
        candidates = candidates[:limit]
    stats.candidates = len(candidates)

    # 体检先做掉，能省的 check 一次都不跑；顺便记下每条的「行为证据落点」
    targets: List[Candidate] = []
    cls_map: Dict[str, Classification] = {}
    for cand in candidates:
        rej = quality_gate(cand)
        if rej:
            stats.quality_rejected += 1
            stats.rejects.append(rej)
            continue
        targets.append(cand)
        cls_map[cand.origin] = classify_source(cand.text)
        best = cls_map[cand.origin].best
        if best:
            stats.category_candidates[best] = stats.category_candidates.get(best, 0) + 1

    sft_shas = existing_sft_codes()

    def run_one(cand: Candidate) -> Tuple[Candidate, CheckOutcome]:
        cached = cache.get(cand.dedup_key)
        if cached is not None:
            return cand, cached
        checker = LightChecker(cand.root)
        outcome = checker.check(cand.text)
        cache.put(cand.dedup_key, outcome)
        return cand, outcome

    results: List[Tuple[Candidate, CheckOutcome]] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for cand, outcome in pool.map(run_one, targets):
            results.append((cand, outcome))
    stats.checked = len(results)

    built: List[BuiltSample] = []
    classifications: Dict[str, Classification] = {}
    seen_sha: Dict[str, str] = {}
    seen_task: Dict[str, str] = {}

    for cand, outcome in results:
        if outcome.error:
            stats.check_error += 1
            stats.rejects.append(Reject(cand.origin, "check_error", outcome.error[:160]))
            continue
        if not outcome.ok:
            stats.check_failed += 1
            best = cls_map.get(cand.origin).best if cls_map.get(cand.origin) else None
            if best:
                stats.category_check_failed[best] = stats.category_check_failed.get(best, 0) + 1
            label = f"check_failed:{outcome.code}"
            detail = ""
            for diag in outcome.diagnostics:
                if diag.get("message"):
                    detail = str(diag["message"])[:160]
                    break
            stats.rejects.append(Reject(cand.origin, label, detail))
            continue

        stats.check_passed += 1
        sha = cand.dedup_key
        if sha in seen_sha:
            stats.duplicate_in_new += 1
            stats.rejects.append(Reject(cand.origin, "duplicate_code", f"与 {seen_sha[sha]} 内容相同"))
            continue
        if sha in sft_shas:
            stats.duplicate_in_sft += 1
            best = cls_map.get(cand.origin).best if cls_map.get(cand.origin) else None
            if best:
                stats.category_sft_dup[best] = stats.category_sft_dup.get(best, 0) + 1
            stats.rejects.append(Reject(cand.origin, "duplicate_existing_sft", "code sha256 已在既有 363 条 SFT 中"))
            continue

        cls = classify_source(cand.text)
        exports = export_names(cand.text, limit=4)
        is_library = bool(exports) and not re.search(r"打印|印\(", cand.text)
        strong = bool(cls.ranked) and cls.ranked[0][1] >= 2
        if is_library and not strong:
            # 只导出、没输出、证据又弱的库模块：行为跨多个领域，硬塞进某一类就是编造
            stats.library_modules += 1
            category = GENERAL_CATEGORY
            evidence = ["导出 " + "、".join(exports)]
        elif not cls.ranked or cls.ranked[0][1] < 1:
            # 没有行为证据：照样是真实程序，进「通用」桶，但**不冒充六类**
            stats.unclassified += 1
            category = GENERAL_CATEGORY
            evidence = ["源码结构：段落/遍历/条件分支"]
        else:
            category = cls.ranked[0][0]
            evidence = cls.evidence.get(category, [])
        task = derive_task(cand.text, category, cand.origin, evidence)
        if task in seen_task:
            stats.task_collisions += 1
            task = task.rstrip("。") + f"（来源：{cand.rel}）。"
        seen_sha[sha] = cand.origin
        seen_task[task] = cand.origin
        classifications[cand.origin] = cls
        built.append(BuiltSample(
            task=task, code=cand.text, category=category, origin=cand.origin,
            evidence=evidence, check=outcome, sha=sha,
        ))

    built = plan_categories(built, classifications)
    stats.accepted = len(built)
    stats.by_category = dict(Counter(b.category for b in built))
    stats.by_origin_dir = dict(Counter(b.origin.split("/")[1] for b in built))
    return built, stats


def compute_shortfalls(stats: BuildStats) -> Dict[str, Dict[str, str]]:
    """某类真实代码不够时，把「候选多少 / 跑挂多少 / 重复剔除多少」写清楚，不拿模板补。"""
    shortfalls: Dict[str, Dict[str, str]] = {}
    for cid in CATEGORY_IDS:
        count = stats.by_category.get(cid, 0)
        if count >= MIN_PER_CATEGORY:
            continue
        total_ev = stats.category_candidates.get(cid, 0)
        failed = stats.category_check_failed.get(cid, 0)
        sft_dup = stats.category_sft_dup.get(cid, 0)
        shortfalls[cid] = {
            "count": str(count),
            "required": str(MIN_PER_CATEGORY),
            "evidence_candidates": str(total_ev),
            "check_failed": str(failed),
            "duplicate_existing_sft": str(sft_dup),
            "reason": (
                f"全仓 {stats.candidates} 个候选里，体检通过且行为证据落在"
                f"「{CATEGORY_LABELS[cid]}」的只有 {total_ev} 个；"
                f"其中现跑 `light ai check --run` 跑挂 {failed} 个、"
                f"与既有 363 条 SFT 撞 sha 被剔除 {sft_dup} 个，最终收录 {count} 条。"
                f"真实代码不足，未用模板或生成代码补足。"
            ),
        }
    return shortfalls


# ---- 落盘 ----------------------------------------------------------------
def write_real_tasks(samples: Sequence[BuiltSample], path: Path = REAL_TASKS_PATH) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
    tmp.replace(path)
    return sha256_file(path)


def update_manifest(samples: Sequence[BuiltSample], stats: BuildStats, real_sha: str,
                    dup_info: Dict[str, Any], path: Path = MANIFEST_PATH) -> Dict[str, Any]:
    """把 real_tasks 的条数/sha/证据写进 manifest。

    **不动** ``counts.total`` / ``counts.sequences``（它们是「原 363 条」的口径，
    ``tests/test_sft_data.py`` 按这个口径断言）；新增 ``counts.real_tasks`` 与
    ``real_tasks`` 块，另给 ``counts.all_total`` 表示合计量。
    """
    manifest = json.loads(path.read_text(encoding="utf-8"))
    counts = manifest.setdefault("counts", {})
    base_total = int(counts.get("total", 0))
    counts["real_tasks"] = len(samples)
    counts["all_total"] = base_total + len(samples)

    manifest["real_tasks"] = {
        "path": "data/sft/real_tasks.jsonl",
        "count": len(samples),
        "by_category": {cid: stats.by_category.get(cid, 0) for cid in ALL_CATEGORY_IDS},
        "sha256": real_sha,
        "source": SOURCE,
        "source_kind": SOURCE_KIND,
        "source_roots": stats.roots,
        "check": {
            "command": DEFAULT_CHECK_CMD,
            "mode": "syntax+run",
            "candidates": stats.candidates,
            "quality_rejected": stats.quality_rejected,
            "checked": stats.checked,
            "passed": stats.check_passed,
            "failed": stats.check_failed,
            "checker_error": stats.check_error,
            "pass_rate": stats.pass_rate,
        },
        "dedup": dup_info,
        "shortfalls": stats.shortfalls,
        "rejects_summary": _reject_summary(stats),
        "generated_at": time.strftime("%Y-%m-%d"),
        "note": "本文件是 T-0560 新增的真实任务数据，不替代原 363 条 SFT。",
    }
    files = manifest.setdefault("files", {})
    files["real_tasks.jsonl"] = real_sha
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _reject_summary(stats: BuildStats) -> Dict[str, Any]:
    buckets: Dict[str, List[str]] = defaultdict(list)
    for rej in stats.rejects:
        buckets[rej.reason].append(rej.origin)
    out: Dict[str, Any] = {}
    for reason, origins in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        out[reason] = {"count": len(origins), "examples": origins[:5]}
    return out


def render_report(samples: Sequence[BuiltSample], stats: BuildStats, dup_info: Dict[str, Any],
                  real_sha: str, path: Path = REPORT_PATH) -> None:
    """给 reviewer 看的报告：每类多少条、来源、通过率、重复率、剔除了什么。"""
    total = len(samples)
    lines: List[str] = []
    add = lines.append
    add("# 真实任务数据报告（T-0560）")
    add("")
    add("> **这些是新增数据，不替代原 363 条 SFT。** 原 `json_tasks.jsonl`(300) / "
        "`code_tasks.jsonl`(63) / `train_sequences.jsonl`(363) 一行未改，只新增 "
        "`data/sft/real_tasks.jsonl`。")
    add("")
    add("## 一句话结论")
    add("")
    add(f"从 light 仓 {stats.candidates} 个候选 `.light` 程序里，体检剔除 "
        f"{stats.quality_rejected} 个、现跑 `light ai check --run` 通过 "
        f"{stats.check_passed} 个（通过率 {stats.pass_rate:.1%}），最终收录 **{total}** 条 "
        f"真实 task→code 对，全部带 `ok=true` 的现跑证据；与既有 363 条 SFT 的 code sha256 "
        f"重复率 **{dup_info['ratio']:.2%}**（门禁 ≤10%）。")
    add("")
    add("## 各类条数与来源")
    add("")
    add("| 类别 | 条数 | 主要来源目录 | 说明 |")
    add("|---|---|---|---|")
    for cid in CATEGORY_IDS:
        rows = [s for s in samples if s.category == cid]
        dirs = Counter(s.origin.split("/")[1] for s in rows)
        src = "、".join(f"{d}({n})" for d, n in dirs.most_common(3)) or "—"
        note = "达标" if len(rows) >= MIN_PER_CATEGORY else f"**不足 {MIN_PER_CATEGORY}**（见下）"
        add(f"| {CATEGORY_LABELS[cid]} | {len(rows)} | {src} | {note} |")
    general = [s for s in samples if s.category == GENERAL_CATEGORY]
    if general:
        dirs = Counter(s.origin.split("/")[1] for s in general)
        src = "、".join(f"{d}({n})" for d, n in dirs.most_common(3))
        add(f"| {CATEGORY_LABELS[GENERAL_CATEGORY]} | {len(general)} | {src} | 不参与六类配额，只补总量 |")
    add(f"| **合计** | **{total}** | — | — |")
    add("")
    if stats.shortfalls:
        add("### 类别不足的真实原因")
        add("")
        for cid, info in stats.shortfalls.items():
            add(f"- **{CATEGORY_LABELS[cid]}**：{info['reason']}")
        add("")
        add("这些缺口**没有**用模板、复制粘贴或生成代码补齐 —— 补了就是把 T-0560 想压掉的"
            "模板重复又请回来。")
        add("")
    add("## 真跑与去重口径")
    add("")
    add(f"- 检查命令：`{DEFAULT_CHECK_CMD}`（临时文件，不在 light 仓留痕）")
    add(f"- 候选 {stats.candidates} 个 → 体检剔除 {stats.quality_rejected} 个 → 实跑 {stats.checked} 个")
    add(f"- 通过 {stats.check_passed} 个；跑出错误 {stats.check_failed} 个；"
        f"检查器自身未跑成 {stats.check_error} 个（**不计入通过**）")
    general_n = sum(1 for s in samples if s.category == GENERAL_CATEGORY)
    add(f"- 通过但六类证据不足、进「通用真实程序」桶 {general_n} 个"
        f"（其中完全无行为证据 {stats.unclassified} 个，只有 1 分弱命中 {general_n - stats.unclassified} 个）；"
        f"新样本内部重复 {stats.duplicate_in_new} 个；"
        f"与既有 SFT 撞 sha {stats.duplicate_in_sft} 个（已剔除）")
    add(f"- 与既有 363 条 SFT 的 code sha256 重复率：**{dup_info['ratio']:.2%}**"
        f"（{dup_info['collisions']}/{dup_info['compared']}，门禁 ≤{MAX_DUP_RATIO:.0%}）")
    add(f"- 产物 sha256：`{real_sha}`")
    add("")
    add("## 被剔除的样本及原因")
    add("")
    summary = _reject_summary(stats)
    if not summary:
        add("无。")
    else:
        add("| 原因 | 条数 | 示例（最多 5 个） |")
        add("|---|---|---|")
        for reason, info in summary.items():
            add(f"| `{reason}` | {info['count']} | {'、'.join(info['examples'])} |")
    add("")
    add("## 与既有模板数据的区别")
    add("")
    add("- 既有 `json_tasks`：同一批模板换文件列表/字节数（`filter_ext_py`、`sort_by_size` 等），"
        "任务句式与答案结构高度同构。")
    add("- 本批：每条来自一个**独立真实程序**，描述由该程序的头注释/段落名/导出名/首个打印字面量反推，"
        "没有跨样本共用的句式骨架；代码是该程序原文，未做任何改写。")
    add("- 每条样本的 `meta.light_ai_check` 记录命令、`ok`、`rc`、耗时与诊断，可逐条复跑对账。")
    add("")
    add("## 复现")
    add("")
    add("```")
    add("# 构建（会现跑 light ai check，结果按内容 sha 缓存）")
    add("LIGHT_ROOT=/path/to/light PYTHONPATH=src python scripts/build_real_tasks.py")
    add("# 只校验产物")
    add("PYTHONPATH=src python scripts/build_real_tasks.py --validate data/sft/real_tasks.jsonl")
    add("```")
    add("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---- 校验（验收命令） -----------------------------------------------------
def validate_file(path: Path = REAL_TASKS_PATH) -> Tuple[bool, List[str], Dict[str, Any]]:
    """验收：条数、schema、去重、类别覆盖、check 证据、与既有 SFT 重复率。

    返回 ``(是否全绿, 输出行, 统计)``。**不联网、不跑 light**，纯读文件。
    """
    out: List[str] = []
    problems: List[str] = []
    info: Dict[str, Any] = {}

    def check(label: str, ok: bool, detail: str = "") -> None:
        mark = "PASS" if ok else "FAIL"
        out.append(f"[{mark}] {label}" + (f"：{detail}" if detail else ""))
        if not ok:
            problems.append(f"{label}：{detail}")

    if not path.is_file():
        check("产物存在", False, f"找不到 {path}")
        return False, out, info

    try:
        from lightprism.data import load_jsonl  # 复用既有 schema 校验
    except Exception as exc:  # noqa: BLE001
        check("导入 lightprism.data", False, repr(exc))
        return False, out, info
    samples, load_problems = load_jsonl(path)
    raw_lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    check("schema 可加载", not load_problems and len(samples) == len(raw_lines),
          f"{len(samples)}/{len(raw_lines)} 行；问题 {load_problems[:2]}")
    info["count"] = len(samples)

    check("条数 ≥ 120", len(samples) >= MIN_TOTAL, f"实际 {len(samples)}")

    bad_source = [s.task[:20] for s in samples
                  if s.source != SOURCE or s.meta.get("source_kind") != SOURCE_KIND]
    check("source/source_kind 口径", not bad_source,
          f"不符 {len(bad_source)} 条，如 {bad_source[:2]}")

    empty_code = [i for i, s in enumerate(samples) if not s.steps or not s.steps[0].code.strip()]
    check("每步都有代码", not empty_code, f"空代码 {len(empty_code)} 条")

    shas = [sha256_text(s.steps[0].code) for s in samples if s.steps]
    dupes = [sha for sha, n in Counter(shas).items() if n > 1]
    check("代码两两不同（sha256）", not dupes, f"重复 {len(dupes)} 组")

    tasks = [s.task for s in samples]
    task_dupes = [t for t, n in Counter(tasks).items() if n > 1]
    check("任务描述两两不同", not task_dupes, f"重复 {len(task_dupes)} 条，如 {task_dupes[:2]}")

    by_cat = Counter(str(s.meta.get("category") or "") for s in samples)
    info["by_category"] = dict(by_cat)
    unknown = [c for c in by_cat if c not in ALL_CATEGORY_IDS]
    check("类别都在登记表里", not unknown, f"未登记 {unknown}")
    manifest = {}
    if MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    declared_shortfalls = set((manifest.get("real_tasks") or {}).get("shortfalls") or {})

    missing = [cid for cid in CATEGORY_IDS if by_cat.get(cid, 0) == 0]
    undeclared_missing = [cid for cid in missing if cid not in declared_shortfalls]
    check("六类覆盖（缺口须在 manifest 声明）", not undeclared_missing,
          f"未声明缺失 {undeclared_missing}" if undeclared_missing else
          (f"声明缺口：{missing}" if missing else "六类都有样本"))
    for cid in missing:
        if cid in declared_shortfalls:
            out.append(f"[WARN] {CATEGORY_LABELS[cid]} 无样本：manifest 已声明原因 —— "
                       f"{declared_shortfalls[cid].get('reason', '')[:80]}")
    thin = []
    for cid in CATEGORY_IDS:
        n = by_cat.get(cid, 0)
        if n < MIN_PER_CATEGORY and cid not in declared_shortfalls:
            thin.append(f"{cid}={n}")
    check(f"每类 ≥ {MIN_PER_CATEGORY}（或 manifest 声明缺口）", not thin,
          f"未达标且未声明：{thin}" if thin else "全部达标或已声明")

    bad_evidence = []
    for s in samples:
        chk = (s.meta or {}).get("light_ai_check") or {}
        sha = sha256_text(s.steps[0].code) if s.steps else ""
        ok = (chk.get("ok") is True and "ai check" in str(chk.get("command", ""))
              and chk.get("mode") == "syntax+run" and chk.get("rc") == 0
              and chk.get("source_sha256") == sha)
        if not ok:
            bad_evidence.append(s.task[:20])
    check("每条带 light ai check 现跑证据", not bad_evidence,
          f"缺证据 {len(bad_evidence)} 条，如 {bad_evidence[:2]}")

    sft = existing_sft_codes()
    collisions = sum(1 for sha in shas if sha in sft)
    ratio = round(collisions / len(shas), 4) if shas else 0.0
    info["dup_ratio"] = ratio
    check(f"与既有 363 条 SFT 重复率 ≤ {MAX_DUP_RATIO:.0%}", ratio <= MAX_DUP_RATIO,
          f"{collisions}/{len(shas)} = {ratio:.2%}")

    untouched = []
    for name in SFT_FILES:
        fpath = SFT_DIR / name
        expect = ((manifest.get("files") or {}).get(name))
        if fpath.is_file() and expect and not file_matches_sha(fpath, expect):
            untouched.append(name)
    check("原 363 条 SFT 文件未被改动", not untouched, f"sha 变化：{untouched}" if untouched else "sha 与 manifest 一致")

    out.append("")
    out.append(f"合计 {len(samples)} 条：" + "、".join(
        f"{CATEGORY_LABELS[c]} {by_cat.get(c, 0)}" for c in ALL_CATEGORY_IDS))
    return not problems, out, info


# ---- CLI ----------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-0560 真实任务-代码对构建器")
    parser.add_argument("--light-root", action="append", default=[],
                        help="light 仓根目录，可多次给；默认读 LIGHT_ROOT 或常见检出路径")
    parser.add_argument("--out", default=str(REAL_TASKS_PATH), help="产物路径")
    parser.add_argument("--manifest", default=str(MANIFEST_PATH), help="manifest 路径")
    parser.add_argument("--report", default=str(REPORT_PATH), help="报告路径")
    parser.add_argument("--jobs", type=int, default=4, help="并发 check 数（默认 4）")
    parser.add_argument("--limit", type=int, default=0, help="只试前 N 个候选（调试用）")
    parser.add_argument("--cache", default="", help="check 结果缓存文件（默认系统临时目录）")
    parser.add_argument("--validate", default="", help="只校验指定 jsonl，不构建")
    args = parser.parse_args(argv)

    if args.validate:
        ok, lines, _info = validate_file(Path(args.validate))
        print("\n".join(lines))
        return 0 if ok else 1

    roots = light_roots_from_cli(args.light_root)
    if not roots:
        print("找不到 light 仓（需要含 cli/light.py 的目录）。用 --light-root 指定。", file=sys.stderr)
        return 2
    print(f"light 仓：{', '.join(str(r) for r in roots)}")
    cache = CheckCache(Path(args.cache) if args.cache else None)
    built, stats = build(roots, jobs=args.jobs, limit=args.limit, cache=cache)
    stats.shortfalls = compute_shortfalls(stats)

    if len(built) < MIN_TOTAL:
        print(f"只收到 {len(built)} 条，不足 {MIN_TOTAL}；不落盘（不许凑数）。", file=sys.stderr)
        for cid in CATEGORY_IDS:
            print(f"  {CATEGORY_LABELS[cid]}: {stats.by_category.get(cid, 0)}", file=sys.stderr)
        return 3

    real_sha = write_real_tasks(built, Path(args.out))
    sft = existing_sft_codes()
    collisions = sum(1 for b in built if b.sha in sft)
    dup_info = {
        "compared": len(built),
        "collisions": collisions,
        "ratio": round(collisions / len(built), 4),
        "limit": MAX_DUP_RATIO,
        "method": "code 文本 CRLF 归一后的 sha256，比既有 json_tasks+code_tasks 的 363 条",
    }
    update_manifest(built, stats, real_sha, dup_info, Path(args.manifest))
    render_report(built, stats, dup_info, real_sha, Path(args.report))

    print(f"落盘 {len(built)} 条 → {args.out}（sha256 {real_sha[:16]}…）")
    for cid in CATEGORY_IDS:
        print(f"  {CATEGORY_LABELS[cid]}: {stats.by_category.get(cid, 0)}")
    print(f"check 通过率 {stats.pass_rate:.1%}（{stats.check_passed}/{stats.checked}），"
          f"与既有 SFT 重复率 {dup_info['ratio']:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
