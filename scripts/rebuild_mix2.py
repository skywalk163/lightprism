#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1818: 找回/重放 MIX2 79,311 行冻结训练数据并校验 sha256（零训练，纯标准库）。

MIX2 由 ``scripts/build_mix2.py`` 从四个冻结组件确定性拼装（seed 20261233）：
ALIGN100 -> C -> C3 -> copy_curriculum / repair_copy / repair_copy2 -> MIX2。

本脚本提供两种模式：
  --replay          从仓库内冻结 summary/builders 全量重放（需要 light 编译器根目录；
                    耗时长，数据写 --work-dir，不入 git）
  --audit-existing  对已重放好的组件与最终文件做严格 sha256/行数校验并写审计 JSON

不修改任何冻结 builder、种子、数据配方、G2/TokenSpace；任一 sha 不匹配立即失败。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

EXPECTED: Dict[str, Dict[str, Any]] = {
    "align100": {
        "rows": 35325,
        "sha256": "cbfb853acd9c44e36112c77f0ec8f043c4cd893fef0e921b461477daab3d1620",
        "builder": "scripts/build_aligned_only_stageb.py",
    },
    "cdata": {
        "rows": 35325,
        "sha256": "b33d779ec88fc7a3d83d50f292bb5d6d0ea2139ec1a6018b6f42bcf3cc45f9ef",
        "builder": "scripts/build_c_family_repair.py",
    },
    "c3data": {
        "rows": 35325,
        "sha256": "eb4fcf4bc82d19d6c0ec3a774b70989cc4a79533ce99c22706b53fde68de94d4",
        "builder": "scripts/build_c3_low_entropy.py",
    },
    "copy_curriculum": {
        "rows": 39000,
        "sha256": "4c4e096710eaaa7c953fbafcfb1028a633ef9f382668a94877e3e219a5784f8e",
        "builder": "scripts/build_copy_curriculum.py",
    },
    "repair_copy": {
        "rows": 20000,
        "sha256": "9de2cd15041e30c60cd7452b82b97db1ae5c642ef09085ec8b10423d98e8fd31",
        "builder": "scripts/build_repair_copy.py",
    },
    "repair_copy2": {
        "rows": 12000,
        "sha256": "2f09629a0abaaa06e75b5be4554d096f1504ee761536b2ca0aee47a161b9b942",
        "builder": "scripts/build_repair_copy2.py",
    },
    "mix2": {
        "rows": 79311,
        "train_rows": 79279,
        "val_rows": 32,
        "sha256": "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259",
        "builder": "scripts/build_mix2.py",
    },
    "decisions": {
        "rows": 241,
        "sha256": "c0ef890d62857a9204abd507e3cdadef8d4118d8cc8eac54839f73e015de5668",
    },
}
TARGET_MIX2_SHA = EXPECTED["mix2"]["sha256"]
TARGET_MIX2_ROWS = EXPECTED["mix2"]["rows"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(path: Path) -> int:
    with open(path, "r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _component_paths(work_dir: Path) -> Dict[str, Path]:
    return {
        "align100": work_dir / "align100" / "translation_tasks.jsonl",
        "cdata": work_dir / "cdata" / "translation_tasks.jsonl",
        "c3data": work_dir / "c3data" / "translation_tasks.jsonl",
        "copy_curriculum": work_dir / "repo" / "exp_data" / "copy_curriculum" / "translation_tasks.jsonl",
        "repair_copy": work_dir / "repo" / "exp_data" / "repair_copy" / "translation_tasks.jsonl",
        "repair_copy2": work_dir / "repo" / "exp_data" / "repair_copy2" / "translation_tasks.jsonl",
        "mix2": work_dir / "repo" / "exp_data" / "mix2" / "translation_tasks.jsonl",
        "decisions": work_dir / "decisions.jsonl",
    }


def collect_components(work_dir: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for name, path in _component_paths(work_dir).items():
        exp = EXPECTED[name]
        item: Dict[str, Any] = {
            "name": name,
            "path": str(path),
            "exists": path.is_file(),
            "expected_rows": exp["rows"],
            "expected_sha256": exp["sha256"],
        }
        if path.is_file():
            item["rows"] = count_rows(path)
            item["bytes"] = path.stat().st_size
            item["sha256"] = sha256_file(path)
            item["rows_ok"] = item["rows"] == exp["rows"]
            item["sha_ok"] = item["sha256"] == exp["sha256"]
        else:
            item["rows"] = None
            item["bytes"] = None
            item["sha256"] = None
            item["rows_ok"] = False
            item["sha_ok"] = False
        out[name] = item
    return out


def build_audit(work_dir: Path, *, repo: Path, light_root: Path, elapsed_s: float | None = None,
                commands: List[str] | None = None) -> Dict[str, Any]:
    comps = collect_components(work_dir)
    checks = {k: bool(v["exists"] and v["rows_ok"] and v["sha_ok"]) for k, v in comps.items()}
    ok = all(checks.values())
    mix = comps["mix2"]
    if not mix["exists"]:
        status = "blocked"
    elif not ok:
        status = "mismatch"
    else:
        status = "reproduced"
    return {
        "schema_version": 1,
        "task": "T-1818",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": status,
        "verdict": "reproduced" if ok else ("blocked" if not mix["exists"] else "mismatch"),
        "target": {
            "rows": TARGET_MIX2_ROWS,
            "train_rows": EXPECTED["mix2"]["train_rows"],
            "val_rows": EXPECTED["mix2"]["val_rows"],
            "sha256": TARGET_MIX2_SHA,
        },
        "result": {
            "path": mix["path"],
            "exists": mix["exists"],
            "rows": mix["rows"],
            "bytes": mix["bytes"],
            "sha256": mix["sha256"],
            "rows_ok": mix["rows_ok"],
            "sha_ok": mix["sha_ok"],
            "train_rows_expected": EXPECTED["mix2"]["train_rows"],
            "val_rows_expected": EXPECTED["mix2"]["val_rows"],
        },
        "components": comps,
        "checks": checks,
        "all_components_ok": ok,
        "sources": {
            "simple_summary": "reports/short_solutions_summary_2026-12.json",
            "simple_summary_sha256": "84dc6ac06ad2c0cfc83cbc2146392261bbd78205d548973369fe40a388023c9e",
            "multi_summary": "reports/compositional_short_solutions_summary_2026-12.json",
            "multi_summary_sha256": "a2617a4b6558a6f55bf32d1a6d62f9aa205c69480933404015cb157d4509da43",
            "decisions_sha256": EXPECTED["decisions"]["sha256"],
            "seeds": {
                "c3": 20261112, "copy_curriculum": 20261231,
                "repair_copy": 20261232, "mix2": 20261233, "repair_copy2": 20261234,
            },
            "note": "冻结 summary 内含 7,920 唯一短解样本；ALIGN100/C/C3 重放后得到精确 sha；未替换数据配方",
        },
        "environment": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "repo": str(repo),
            "light_root": str(light_root),
            "work_dir": str(work_dir),
        },
        "elapsed_s": round(float(elapsed_s), 2) if elapsed_s is not None else None,
        "commands": commands or [],
        "honesty_notes": [
            "数据文件未入 git，仅在 work_dir；报告记录路径与 sha256。",
            "MIX2 仅当 79,311 行且 sha256 严格等于 b73d6167… 才算 reproduced；否则 blocked/mismatch。",
            "零训练；未改冻结 builder/种子/G2/TokenSpec/题面/checker。",
        ],
    }


def validate_audit(doc: Dict[str, Any]) -> Dict[str, Any]:
    """校验 audit JSON 结构与结论一致性；不一致即抛 AssertionError。"""
    assert isinstance(doc, dict), "audit 不是 dict"
    assert doc.get("task") == "T-1818"
    assert doc.get("status") in ("reproduced", "blocked", "mismatch")
    assert doc.get("verdict") in ("reproduced", "blocked", "mismatch")
    comps = doc.get("components") or {}
    assert set(comps) == set(EXPECTED)
    result = doc.get("result") or {}
    if doc["status"] == "reproduced":
        assert result.get("rows") == TARGET_MIX2_ROWS
        assert result.get("sha256") == TARGET_MIX2_SHA
        assert result.get("rows_ok") is True and result.get("sha_ok") is True
        assert doc.get("all_components_ok") is True
        assert all(bool(x.get("sha_ok")) for x in comps.values())
        for name, exp in EXPECTED.items():
            c = comps[name]
            assert c.get("rows") == exp["rows"], name
            assert c.get("sha256") == exp["sha256"], name
    else:
        # blocked/mismatch 绝不能写成 reproduced/pass
        assert doc["verdict"] != "reproduced"
        assert result.get("sha_ok") is not True or result.get("rows_ok") is not True
    assert "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259" in json.dumps(doc)
    return doc


def _patch_component_source(src: str, repo: Path, light_root: Path, fake_repo: Path) -> str:
    src = src.replace('REPO = Path("/home/lightprism")', f"REPO = Path(r'{fake_repo}')")
    src = src.replace('sys.path.insert(0, str(REPO / "src"))', f"sys.path.insert(0, r'{repo / 'src'}')")
    src = src.replace('InProcChecker(Path("/tmp/code/_light_root"))', f"InProcChecker(Path(r'{light_root}'))")
    return src


def run_replay(repo: Path, light_root: Path, work_dir: Path) -> Dict[str, Any]:
    """全量重放；返回 audit dict。耗时较长（若干分钟）。"""
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    fake_repo = work_dir / "repo"
    (fake_repo / "exp_data").mkdir(parents=True, exist_ok=True)
    (fake_repo / "c3data_work" / "data" / "c3data").mkdir(parents=True, exist_ok=True)
    py = sys.executable
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"

    def run(cmd: List[str]) -> None:
        print("[rebuild_mix2]", " ".join(cmd), flush=True)
        p = subprocess.run(cmd, env=env, text=True, capture_output=True)
        if p.stdout:
            print(p.stdout[-1500:], flush=True)
        if p.returncode != 0:
            raise RuntimeError(f"命令失败 rc={p.returncode}: {cmd}\n{p.stderr[-2000:]}")

    # decisions（CRLF->LF 归一化，期望 sha 与冻结一致）
    dec_raw = (repo / "data" / "runtime" / "decisions.jsonl").read_bytes().replace(b"\r\n", b"\n")
    dec_path = work_dir / "decisions.jsonl"
    dec_path.write_bytes(dec_raw)
    assert sha256_file(dec_path) == EXPECTED["decisions"]["sha256"], "decisions sha mismatch"

    # ALIGN100
    align_out = work_dir / "align100"
    run([
        py, str(repo / "scripts" / "build_aligned_only_stageb.py"), "--build",
        "--repo", str(repo), "--decisions", str(dec_path),
        "--out", str(align_out), "--audit-out", str(work_dir / "align100_audit.json"),
    ])
    assert sha256_file(align_out / "translation_tasks.jsonl") == EXPECTED["align100"]["sha256"]

    # C
    c_out = work_dir / "cdata"
    run([
        py, str(repo / "scripts" / "build_c_family_repair.py"), "--build",
        "--repo", str(repo), "--baseline", str(align_out / "translation_tasks.jsonl"),
        "--decisions", str(align_out / "decisions.jsonl"), "--out", str(c_out),
        "--audit-out", str(work_dir / "cdata_audit.json"), "--light-root", str(light_root),
    ])
    assert sha256_file(c_out / "translation_tasks.jsonl") == EXPECTED["cdata"]["sha256"]

    # C3
    c3_out = work_dir / "c3data"
    run([
        py, str(repo / "scripts" / "build_c3_low_entropy.py"), "--build",
        "--repo", str(repo), "--baseline", str(c_out / "translation_tasks.jsonl"),
        "--decisions", str(c_out / "decisions.jsonl"), "--out", str(c3_out),
        "--audit-out", str(work_dir / "c3_audit.json"), "--light-root", str(light_root),
    ])
    assert sha256_file(c3_out / "translation_tasks.jsonl") == EXPECTED["c3data"]["sha256"]

    # 复制课程/修复复制（冻结 builder 改写 scratch 路径，不改原脚本）
    shutil.copy2(c3_out / "decisions.jsonl", fake_repo / "c3data_work" / "data" / "c3data" / "decisions.jsonl")
    shutil.copy2(c3_out / "translation_tasks.jsonl", fake_repo / "c3data_work" / "data" / "c3data" / "translation_tasks.jsonl")
    patched_dir = work_dir / "patched"
    patched_dir.mkdir(exist_ok=True)
    for name, expected_name in (
        ("build_copy_curriculum.py", "copy_curriculum"),
        ("build_repair_copy.py", "repair_copy"),
        ("build_repair_copy2.py", "repair_copy2"),
    ):
        src = (repo / "scripts" / name).read_text(encoding="utf-8")
        patched = patched_dir / name
        patched.write_text(_patch_component_source(src, repo, light_root, fake_repo), encoding="utf-8")
        run([py, str(patched)])
        out_file = _component_paths(work_dir)[expected_name]
        assert sha256_file(out_file) == EXPECTED[expected_name]["sha256"], f"{expected_name} sha mismatch"

    # MIX2
    mix2_src = (repo / "scripts" / "build_mix2.py").read_text(encoding="utf-8")
    mix2_patched = patched_dir / "build_mix2.py"
    mix2_patched.write_text(
        mix2_src.replace('REPO = Path("/home/lightprism")', f"REPO = Path(r'{fake_repo}')"),
        encoding="utf-8",
    )
    run([py, str(mix2_patched)])
    elapsed = time.time() - t0
    commands = [
        "build_aligned_only_stageb.py --build (seed 20261112)",
        "build_c_family_repair.py --build (seed 20261112)",
        "build_c3_low_entropy.py --build (seed 20261112)",
        "build_copy_curriculum.py (seed 20261231), build_repair_copy.py (seed 20261232), build_repair_copy2.py (seed 20261234)",
        "build_mix2.py (seed 20261233)",
    ]
    return build_audit(work_dir, repo=repo, light_root=light_root, elapsed_s=elapsed, commands=commands)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T-1818 MIX2 冻结数据重放/审计")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--light-root", default="")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--audit-out", default="")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--audit-existing", action="store_true")
    args = ap.parse_args(argv)
    repo = Path(args.repo).resolve()
    work_dir = Path(args.work_dir).resolve()
    light_root = Path(args.light_root) if args.light_root else repo.parent / "light-merge"
    audit_out = Path(args.audit_out) if args.audit_out else repo / "reports" / "mix2_replay_audit_2027-01.json"
    if args.replay:
        doc = run_replay(repo, light_root, work_dir)
    elif args.audit_existing:
        doc = build_audit(
            work_dir, repo=repo, light_root=light_root,
            elapsed_s=None,
            commands=[
                "python scripts/build_aligned_only_stageb.py --build (seed 20261112)",
                "python scripts/build_c_family_repair.py --build (seed 20261112)",
                "python scripts/build_c3_low_entropy.py --build (seed 20261112)",
                "python scripts/build_copy_curriculum.py (seed 20261231), build_repair_copy.py (seed 20261232), build_repair_copy2.py (seed 20261234)",
                "python scripts/build_mix2.py (seed 20261233)",
            ],
        )
    else:
        ap.error("需要 --replay 或 --audit-existing")
    validate_audit(doc)
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": doc["status"], "verdict": doc["verdict"],
        "rows": doc["result"]["rows"], "sha256": doc["result"]["sha256"],
        "all_components_ok": doc["all_components_ok"], "audit_out": str(audit_out),
    }, ensure_ascii=False))
    return 0 if doc["status"] == "reproduced" else 1


if __name__ == "__main__":
    raise SystemExit(main())
