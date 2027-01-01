# -*- coding: utf-8 -*-
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))
import rebuild_mix2 as rm  # noqa: E402

AUDIT = REPO / "reports" / "mix2_replay_audit_2027-01.json"
REPORT = REPO / "reports" / "MIX2数据重放_2027-01.md"
TARGET_SHA = "b73d616758e832fd36cc36666c7c4628ecda6418dd2403f9baa89b65a153e259"


def test_audit_reproduced_and_exact_sha():
    doc = json.loads(AUDIT.read_text(encoding="utf-8"))
    assert doc["task"] == "T-1818"
    assert doc["status"] == "reproduced" and doc["verdict"] == "reproduced"
    assert doc["result"]["rows"] == 79311
    assert doc["result"]["sha256"] == TARGET_SHA
    assert doc["result"]["rows_ok"] is True and doc["result"]["sha_ok"] is True
    assert doc["all_components_ok"] is True
    assert doc["components"]["mix2"]["bytes"] == 83042528
    assert doc["components"]["decisions"]["sha256"] == rm.EXPECTED["decisions"]["sha256"]
    for name, exp in rm.EXPECTED.items():
        assert doc["components"][name]["rows"] == exp["rows"]
        assert doc["components"][name]["sha256"] == exp["sha256"]
    rm.validate_audit(doc)


def test_tampered_sha_or_verdict_rejected():
    doc = json.loads(AUDIT.read_text(encoding="utf-8"))
    bad = copy.deepcopy(doc)
    bad["result"]["sha256"] = "0" * 64
    try:
        rm.validate_audit(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("错误 sha 未被拒绝")

    bad2 = copy.deepcopy(doc)
    bad2["verdict"] = "pass"
    try:
        rm.validate_audit(bad2)
    except AssertionError:
        pass
    else:
        raise AssertionError("非法 verdict 未被拒绝")

    blocked = copy.deepcopy(doc)
    blocked["status"] = "blocked"
    blocked["verdict"] = "blocked"
    blocked["result"]["sha_ok"] = False
    blocked["result"]["rows_ok"] = False
    rm.validate_audit(blocked)  # blocked 允许，但不能写 reproduced


def test_blocked_cannot_be_marked_reproduced():
    doc = json.loads(AUDIT.read_text(encoding="utf-8"))
    bad = copy.deepcopy(doc)
    bad["result"]["sha_ok"] = False
    try:
        rm.validate_audit(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("sha_ok=False 时不得 reproduced")


def test_report_contains_provenance_and_boundaries():
    text = REPORT.read_text(encoding="utf-8")
    for kw in ("reproduced", "79,311", TARGET_SHA, "35,325",
               "eb4fcf4bc82d19d6c0ec3a774b70989cc4a79533ce99c22706b53fde68de94d4",
               "4c4e096710eaaa7c953fbafcfb1028a633ef9f382668a94877e3e219a5784f8e",
               "9de2cd15041e30c60cd7452b82b97db1ae5c642ef09085ec8b10423d98e8fd31",
               "2f09629a0abaaa06e75b5be4554d096f1504ee761536b2ca0aee47a161b9b942",
               "零训练", "不入 git", "T-1819"):
        assert kw in text, kw
    assert "已训练" not in text and "95M 已解锁" not in text


def test_expected_constants_locked():
    assert rm.TARGET_MIX2_SHA == TARGET_SHA
    assert rm.EXPECTED["mix2"]["rows"] == 79311
    assert rm.EXPECTED["mix2"]["train_rows"] == 79279
    assert rm.EXPECTED["mix2"]["val_rows"] == 32
    assert rm.EXPECTED["c3data"]["rows"] == 35325
    assert rm.EXPECTED["copy_curriculum"]["rows"] == 39000
    assert rm.EXPECTED["repair_copy"]["rows"] == 20000
    assert rm.EXPECTED["repair_copy2"]["rows"] == 12000
    assert rm.EXPECTED["decisions"]["rows"] == 241
