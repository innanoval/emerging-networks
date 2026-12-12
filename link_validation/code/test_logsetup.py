"""Offline tests of the run logs. Run: python test_logsetup.py"""
import tempfile
from pathlib import Path

import decisions_client as dc
import logsetup as L

FAKE = "sk-or-v1-" + "a1b2c3d4" * 8


def test_log_written_key_redacted_failure_explained():
    L.LOG_DIR = Path(tempfile.mkdtemp())

    def boom():
        print("using key", FAKE)
        raise dc.BudgetExceeded("cap reached: phase $1.00/1.0")
    code = L.run_logged("selection", ["selection", "--go"], boom)
    assert code == 1
    log = next(L.LOG_DIR.glob("*_selection.log")).read_text(encoding="utf8")
    assert FAKE not in log and "[REDACTED-KEY]" in log, "key must be redacted"
    assert "What happened" in log and "How to fix" in log and "spending cap was reached" in log
    assert "Traceback" in log and "run finished: FAILED: BudgetExceeded" in log
    idx = (L.LOG_DIR / "runs_index.csv").read_text(encoding="utf8")
    assert "FAILED: BudgetExceeded" in idx and FAKE not in idx


def test_success_and_exit_code():
    L.LOG_DIR = Path(tempfile.mkdtemp())
    assert L.run_logged("status", ["status", "x"], lambda: 0) == 0
    assert L.run_logged("select", ["select"], lambda: 2) == 2
    idx = (L.LOG_DIR / "runs_index.csv").read_text(encoding="utf8")
    assert ",ok," in idx and "STOPPED: S0 too small" in idx


def test_explanations_cover_known_errors():
    cases = [(dc.StopRun("HTTP 402: no credit"), "no credit"), (dc.StopRun("OPENROUTER_API_KEY is not set"), "not found"),
             (dc.StopRun("[keyguard] phase 'main' refused: ... > study cap $10.00"), "study spending guard"),
             (ValueError("S0_A.xlsx: 3 rows without an answer"), "annotation sheet"),
             (FileNotFoundError("runs/selection.results.csv"), "earlier step"),
             (dc.PriceError("price unknown"), "price"), (RuntimeError("weird"), "unexpected")]
    for exc, needle in cases:
        what, fix = L.explain(exc)
        assert needle.lower() in (what + fix).lower(), (exc, what)


if __name__ == "__main__":
    for t in [test_log_written_key_redacted_failure_explained, test_success_and_exit_code,
              test_explanations_cover_known_errors]:
        t()
        print("PASS", t.__name__)
    print("all logsetup tests passed")
