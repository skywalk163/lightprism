#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-1802 判据：C500 接入 / 数据与权重准备 / 环境自检产物（静态 + 纯函数，无 torch）。"""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
JSON_PATH = REPO / "reports" / "c500_bootstrap_2027-01.json"
MD_PATH = REPO / "reports" / "C500环境与数据准备_2027-01.md"
MANUAL = REPO / "docs" / "OpenI_C500运行手册_2027-01.md"
SCRIPT = REPO / "scripts" / "check_c500_env.py"

FULL_SHA = "f0acb5202e20c84e989eda7813e1031a6695e32faf8cfe9002264d836d554fb7"
SLIM_SHA = "fcacc0cbe346e3e3a6d0c8752a5fe281a3ce1bad84f659b405132afd54302860"


def _load():
    spec = importlib.util.spec_from_file_location("check_c500_env", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


envmod = _load()


def _j():
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


def test_artifacts_exist_and_nonempty():
    for p in (JSON_PATH, MD_PATH, MANUAL, SCRIPT):
        assert p.is_file() and p.stat().st_size > 1500, p


def test_openi_spec_price_vram_and_tasks():
    d = _j()
    o = d["openi"]
    assert o["spec_id"] == 333
    assert o["acc_card_type"] == "C500"
    assert o["accelerator_memory_gib"] == 64
    assert float(o["unit_price_points_per_hour"]) == 2.0
    assert o["compute_source"] == "METAX-GPGPU"
    tasks = {t["id"]: t for t in o["tasks"]}
    assert 986357 in tasks and 986306 in tasks and 986332 in tasks
    assert tasks[986306]["wait_s"] == 11 and tasks[986306]["phase_at_check"] == "RUNNING"
    assert tasks[986357]["wait_s"] == 374 and tasks[986357]["phase_at_check"] == "RUNNING"
    # 带挂载任务未启动：如实记录 blocked/未启动，不写成 pass
    assert tasks[986332]["phase_at_check"] == "CENTER_PENDING"
    assert tasks[986332]["start_unix"] is None
    assert "not started != pass" in tasks[986332]["evidence"]
    assert tasks[986259]["phase_at_check"] == "CENTER_PENDING"
    assert "resource fit failed" in tasks[986259]["evidence"]


def test_env_check_real_values_not_faked():
    d = _j()
    env = d["env_check"]
    torch = env["torch"]
    assert torch["torch_imported"] is True
    assert torch["torch_version"].startswith("2.8.0")
    assert torch["cuda_available"] is True
    assert torch["device_name"] == "MetaX C500"
    assert torch["total_memory_gib"] >= 60
    assert env["summary"] == {"all_expected_files_ok": True, "checkpoint_provenance_ok": True,
                              "torch_cuda_available": True, "forward_smoke_ran": True}
    for rel, f in env["files"].items():
        assert f["exists"] is True and f["ok"] is True, rel
    smoke = env["forward_smoke"]
    assert smoke["ran"] is True and smoke["device"] == "cuda"
    assert smoke["forward_s"] > 0 and smoke["logits_shape"][-1] == 4096
    assert smoke["peak_memory_mb"] > 0


def test_checkpoint_slim_provenance_and_no_fake_full_sha():
    d = _j()
    ck = d["checkpoint"]
    assert ck["file_sha256"] == SLIM_SHA
    assert ck["source_sha256"] == FULL_SHA
    assert ck["step"] == 4900 and ck["slim"] is True
    assert ck["mode"] == "slim" and ck["provenance_ok"] is True
    assert ck["file_sha256"] != ck["source_sha256"]  # 不伪造 full sha
    assert "299" not in str(ck["file_sha256"])
    env_ck = d["env_check"]["checkpoint"]
    assert env_ck["provenance_ok"] is True


def test_data_preparation_honest_blocked_and_pairs_reproduced():
    d = _j()
    dp = d["data_preparation"]
    assert dp["status"] == "blocked_missing_sources"
    assert dp["expected"]["mix2_translation_tasks"]["rows"] == 79311
    assert dp["expected"]["mix2_translation_tasks"]["sha256"].startswith("b73d6167")
    assert dp["expected"]["pair_train"]["rows"] == 4500
    assert dp["expected"]["merged_translation_tasks"]["rows"] == 83811
    assert dp["mix2_data"]["available"] is False
    assert dp["merged_83811"]["status"] == "not_created"
    assert dp["merged_83811"]["rows"] is None and dp["merged_83811"]["sha256"] is None
    assert dp["merged_83811"]["status"] != "pass"
    pt = dp["pair_train_rebuilt"]
    assert pt["rebuilt"] is True and pt["sha_match"] is True and pt["rows"] == 4500
    assert pt["sha256"] == "ea8cef1ad1975a0c21bd5de38b04eaf6dfcc61e306da9cddc40c80eafb1497a2"
    ev = dp["eval_holdout_rebuilt"]
    assert ev["rebuilt"] is True and ev["sha_match"] is True and ev["rows"] == 500
    assert ev["sha256"] == "15f8f877c90d56ceef6ca05bd87c03173990655f684ff9f8f6bb20bb8649866b"


def test_no_eval_or_threshold_or_large_file_changes():
    d = _j()
    t = d["tests_untouched"]
    assert t["g2_thresholds_changed"] is False
    assert t["token_space_changed"] is False
    assert t["eval_ladder_changed"] is False
    assert t["training_code_changed"] is False
    assert d["no_large_files_in_git"] is True
    # 大文件不入库：报告 JSON 不内嵌 checkpoint/大日志
    assert JSON_PATH.stat().st_size < 200_000


def test_check_c500_env_does_not_fake_cuda_without_torch():
    # 传入没有 cuda 的伪 torch 模块：必须如实 false，不伪造设备
    class _FakeTorch:
        __version__ = "0.0.fake"
    info = envmod.probe_torch(_FakeTorch())
    assert info["torch_imported"] is True
    assert info["cuda_available"] is False
    assert info["device_name"] is None
    # 无 torch 环境（本测试通常无 torch）：probe_torch 不得返回 cuda_available=True
    real = envmod.probe_torch()
    if not real["torch_imported"]:
        assert real["cuda_available"] is False
        assert real["torch_import_error"]
        assert real["device_name"] is None
    # forward_smoke 在请求 cuda 但没有 torch/cuda 时必须拒绝运行，不得写 ran=True
    smoke = envmod.forward_smoke("nonexistent.pt", device="cuda")
    assert smoke["ran"] is False and smoke.get("error")


def test_check_c500_env_file_checks_and_checkpoint_mismatch():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.jsonl"
        p.write_bytes(b'{"a":1}\r\n')
        import hashlib
        expect = hashlib.sha256(b'{"a":1}\n').hexdigest()
        r = envmod.check_file(p, expect, crlf_normalize=True)
        assert r["exists"] is True and r["ok"] is True
        r2 = envmod.check_file(p, "0" * 64, crlf_normalize=True)
        assert r2["ok"] is False
        r3 = envmod.check_file(Path(td) / "missing.jsonl", expect)
        assert r3["exists"] is False and r3["ok"] is False
    assert envmod.SLIM_SOURCE_SHA256 == FULL_SHA
    assert envmod.SLIM_EXPECTED_FILE_SHA256 == SLIM_SHA
    # 拿一个普通文件冒充 checkpoint：不得判 provenance_ok
    fake = envmod.check_checkpoint_meta(REPO / "README.md")
    assert fake["provenance_ok"] is False


def test_reports_md_and_manual_content():
    md = MD_PATH.read_text(encoding="utf-8")
    manual = MANUAL.read_text(encoding="utf-8")
    for kw in ("T-1802", "986357", "spec 333", "2 积分", "64GB", FULL_SHA, SLIM_SHA,
               "79,311", "83,811", "blocked", "ea8cef1a", "15f8f877", "forward smoke"):
        assert kw in md, kw
    for kw in ("spec 333", "2 积分", "64GB", "swr.cn-south-1", "remote shell", "remote files",
               "ErrImagePull", "CENTER_PENDING", "stop", "delete", "不做定时巡检" if "不做定时巡检" in manual else "不创建定时巡检"):
        assert kw in manual, kw
