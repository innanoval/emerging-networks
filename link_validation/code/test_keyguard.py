"""Offline tests of the study spending guard (no network, no cost). Run: python test_keyguard.py"""
import json
import tempfile
from pathlib import Path

import config as C
import decisions_client as dc
import keyguard as kg

calls = []
kg._original_run_phase = lambda *a, **k: calls.append(dict(kg._SIG.bind(*a, **k).arguments)) or {"ok": True}


def status(usage, limit=50, remaining=50, reset="daily"):
    return {"usage": usage, "limit": limit, "limit_remaining": remaining, "limit_reset": reset}


def fresh_baseline():
    kg.BASELINE = Path(tempfile.mkdtemp()) / "key_baseline.json"


def run(phase_cap, dry_run, usage=1.07, remaining=50.0):
    dc.key_status = lambda key: status(usage, remaining=remaining)
    kg.load_key = lambda: "test-key"
    return dc.run_phase("p", ["m"], [], None, "link", C.LABELS, 1, "out", {}, 35.0, phase_cap, dry_run=dry_run)


def test_dry_run_needs_no_key():
    fresh_baseline()
    dc.key_status = lambda key: (_ for _ in ()).throw(AssertionError("dry run must not call the API"))
    calls.clear()
    dc.run_phase("p", ["m"], [], None, "link", C.LABELS, 1, "out", {}, 35.0, 1.0, dry_run=True)
    assert calls and not kg.BASELINE.exists()


def test_baseline_and_kwargs():
    fresh_baseline()
    calls.clear()
    run(1.0, dry_run=False, usage=1.07)
    b = json.loads(kg.BASELINE.read_text())
    assert abs(b["usage_at_start"] - 1.07) < 1e-9
    k = calls[-1]
    assert k["max_key_limit"] == C.KEY_LIMIT_MAX and k["allow_limit_reset"] is True
    assert k["global_cap"] == C.GLOBAL_CAP == 10.0, "journal cap must be lowered to the study cap"
    run(1.0, dry_run=False, usage=5.0)          # baseline is not overwritten
    assert abs(json.loads(kg.BASELINE.read_text())["usage_at_start"] - 1.07) < 1e-9


def test_refuses_over_study_cap():
    fresh_baseline()
    run(0.5, dry_run=False, usage=1.07)          # baseline 1.07
    calls.clear()
    try:
        run(6.0, dry_run=False, usage=1.07 + 4.5)   # spent 4.5 + phase cap 6 = 10.5 > 10
        raise AssertionError("over-cap phase was allowed")
    except dc.StopRun as e:
        assert "study cap" in str(e)
    assert not calls, "refused phase must not start"
    run(5.5, dry_run=False, usage=1.07 + 4.5)   # 4.5 + 5.5 = 10.0 is allowed


def test_refuses_when_key_nearly_exhausted_today():
    fresh_baseline()
    try:
        run(1.0, dry_run=False, usage=1.07, remaining=0.5)
        raise AssertionError("phase allowed with too little key credit left")
    except dc.StopRun as e:
        assert "left today" in str(e)


def test_missing_usage_refused():
    fresh_baseline()
    dc.key_status = lambda key: {"usage": None, "limit": 50, "limit_remaining": 50, "limit_reset": "daily"}
    kg.load_key = lambda: "test-key"
    try:
        dc.run_phase("p", ["m"], [], None, "link", C.LABELS, 1, "out", {}, 35.0, 1.0, dry_run=False)
        raise AssertionError("ran without server usage")
    except dc.StopRun:
        pass


if __name__ == "__main__":
    for t in [test_dry_run_needs_no_key, test_baseline_and_kwargs, test_refuses_over_study_cap,
              test_refuses_when_key_nearly_exhausted_today, test_missing_usage_refused]:
        t()
        print("PASS", t.__name__)
    print("all keyguard tests passed")
