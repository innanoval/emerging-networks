"""Run logs: every command writes a timestamped log file with its context, everything it printed, and, if it
fails, the full traceback plus a plain-language explanation of what went wrong and how to fix it.

    logs/<YYYYmmdd-HHMMSS>_<command>.log      one file per run
    logs/runs_index.csv                       one line per run: time, command, outcome, duration, log file

Anything that looks like an OpenRouter key (sk-or-...) is replaced by [REDACTED-KEY] before it reaches the
screen or a file.
"""
import csv
import hashlib
import io
import platform
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import config as C

LOG_DIR = C.ROOT / "logs"
_KEY_RE = re.compile(r"sk-or-[A-Za-z0-9_\-]{8,}")


def redact(text):
    return _KEY_RE.sub("[REDACTED-KEY]", text)


class _Tee(io.TextIOBase):
    """Write to the console and to the log file, with timestamps at line starts in the file, keys redacted."""

    def __init__(self, console, fh):
        self.console, self.fh, self._bol = console, fh, True

    def write(self, s):
        s = redact(s)
        try:
            self.console.write(s)
        except UnicodeEncodeError:
            self.console.write(s.encode("ascii", "replace").decode("ascii"))
        for part in s.splitlines(keepends=True):
            if self._bol:
                self.fh.write(datetime.now().strftime("%H:%M:%S "))
            self.fh.write(part)
            self._bol = part.endswith("\n")
        self.fh.flush()
        return len(s)

    def flush(self):
        self.console.flush()
        self.fh.flush()


# --------------------------------------------------------------------------- failure explanations

def explain(exc):
    """(what happened, how to fix) for the errors this pipeline raises. Ordered from specific to general."""
    name, msg = type(exc).__name__, str(exc)
    m = msg.lower()
    rules = [
        ("OPENROUTER_API_KEY is not set" in msg,
         "The API key was not found in the environment or in the Windows user settings.",
         "Copy the key to the clipboard and ask Claude to save it again, or set the user variable "
         "OPENROUTER_API_KEY in Windows (Win+R -> rundll32 sysdm.cpl,EditEnvironmentVariables)."),
        ("study cap" in m,
         "The study spending guard refused to start this step: money already spent (by OpenRouter's counter) plus "
         "this step's maximum would exceed the $10 study cap.",
         "Check runs/key_baseline.json and the *.summary.json files to see what was spent. Raise config.STUDY_CAP "
         "only if the group agrees to spend more; otherwise reduce the step (fewer models or links)."),
        ("left today" in m,
         "The key's daily limit does not have enough credit left for this step.",
         "Wait until the daily limit resets (OpenRouter resets it once a day) and run the same command again; "
         "finished requests are not paid again."),
        ("http 401" in m or "http 403" in m,
         "OpenRouter rejected the key (invalid, revoked, or not allowed to use this API).",
         "Ask the administrator whether the key is still active; save a new key if it was replaced."),
        ("http 402" in m,
         "OpenRouter reports no credit left on the account or key.",
         "Ask the administrator to add credit. Then rerun the same command: it resumes where it stopped."),
        (name == "BudgetExceeded",
         "A spending cap was reached during the step (phase cap or the $10 study cap). The program stopped on "
         "purpose; everything finished so far is saved in the journal.",
         "Run `python run.py status <phase>` to see what is complete. If the cap was too low for a legitimate "
         "reason, raise the phase cap in config.PHASE_CAPS and rerun; finished requests are not paid again."),
        ("cost above reservation" in m or "underestimate" in m,
         "A response cost more than the amount reserved for it, so the program stopped to stay safe "
         "(the token estimate or a web-search charge was too low).",
         "Rerun the preflight analysis to recalibrate characters per token, or set web_searches=1 for that "
         "model in runs/preflight_findings.json, then rerun."),
        (name == "PriceError",
         "A model's price is missing, zero or unreadable in OpenRouter's model list (the model may have been "
         "removed or renamed).",
         "Check the model on openrouter.ai/models; remove it from config.CANDIDATES or update its id, then rerun."),
        (name == "IntegrityError" and "manifest" in m,
         "The planned requests differ from the plan saved before (the samples, wording or models changed after "
         "the step was started).",
         "Do not edit the manifest. If the change was intended, start the step under a new phase name; "
         "otherwise restore the original inputs (see the hashes in the manifest)."),
        (name == "IntegrityError",
         "A record-keeping check failed (duplicate or corrupt journal record). The program stopped so that no "
         "result is silently wrong.",
         "Do not edit journal files by hand. Send this log file to Claude for diagnosis."),
        (name == "PipelineError" and "not found" in m,
         "A file this step needs does not exist yet: an earlier step has not been run (the message names it).",
         "Run the step named in the message first (see the run order in link_validation/README.md), then this one."),
        (name == "PipelineError" and ("stale" in m or "changed" in m),
         "An input changed after a later step used it (e.g. a sheet exported from an older sample).",
         "Re-export the sheets or rerun the earlier step; the message names the file."),
        (name == "PipelineError",
         "A hand-off between steps does not reconcile (items missing, duplicated or unexpected). The program "
         "stopped instead of continuing with incomplete data.",
         "Read the message: it names the step and the items. Usually an earlier step was not finished or a file "
         "was edited by hand."),
        (name == "ValueError" and ("rows deleted" in m or "without an answer" in m or "invalid answers" in m
                                   or "header changed" in m or "duplicate row" in m),
         "A returned annotation sheet does not match what was sent out (deleted, duplicated, unanswered or "
         "invalid rows, or a changed header).",
         "Open the named sheet, fix the listed rows (do not delete or reorder rows; use the drop-down answers), "
         "save, and run the command again."),
        (name == "FileNotFoundError",
         "A file that this step needs does not exist yet; usually an earlier step has not been run.",
         "Check the run order in link_validation/README.md and run the missing step first."),
        (name in ("URLError", "TimeoutError", "ConnectionError", "RemoteDisconnected") or "timed out" in m,
         "A network problem (OpenRouter, Wikidata or the internet connection).",
         "Check the connection and run the same command again; finished work is not repeated or paid again."),
        (name == "StopRun",
         "The paid step was stopped by a safety check.",
         "The message above says which check. Rerunning the same command resumes where it stopped."),
        (name == "MemoryError",
         "The computer ran out of memory.",
         "Close other programs, or run with fewer parallel workers."),
    ]
    for cond, what, fix in rules:
        if cond:
            return what, fix
    return ("An unexpected error, not one of the known failure types.",
            "Send this log file to Claude; the traceback below shows exactly where it happened.")


# --------------------------------------------------------------------------- run wrapper

def _sha(path, n=12):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]
    except OSError:
        return "missing"


def run_logged(command, argv, fn):
    """Run fn() with a log file. Returns the exit code (0 ok, 1 failed, or fn's own non-zero code)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    start = datetime.now()
    log_path = LOG_DIR / f"{start.strftime('%Y%m%d-%H%M%S')}_{command}.log"
    fh = open(log_path, "w", encoding="utf8")
    out, err = sys.stdout, sys.stderr
    sys.stdout = _Tee(out, fh)
    sys.stderr = _Tee(err, fh)
    t0 = time.time()
    code, outcome = 0, "ok"
    try:
        print(f"=== run started {start.isoformat(timespec='seconds')}: python run.py {' '.join(argv)}")
        print(f"    python {platform.python_version()} on {platform.platform()}")
        print(f"    study cap ${C.STUDY_CAP:.2f} (server counter) / ${C.GLOBAL_CAP:.2f} (journal); phase caps {C.PHASE_CAPS}")
        print(f"    prompt wording sha256 {C.prompt_sha256()[:12]}; config.py sha256 {_sha(Path(__file__).with_name('config.py'))}")
        for f in sorted(C.SAMPLES.glob("*.parquet")) if C.SAMPLES.exists() else []:
            print(f"    input {f.name} sha256 {_sha(f)}")
        print(f"    log file {log_path}")
        r = fn()
        if isinstance(r, int) and r != 0:
            code, outcome = r, {2: "STOPPED: S0 too small", 3: "INCOMPLETE: rerun the same command"}.get(r, f"exit {r}")
    except KeyboardInterrupt:
        code, outcome = 130, "interrupted"
        print("\n!!! INTERRUPTED by the user. Rerunning the same command resumes; finished requests are not repeated.")
    except BaseException as e:  # noqa: BLE001  (we log everything, then exit non-zero)
        code, outcome = 1, f"FAILED: {type(e).__name__}"
        what, fix = explain(e)
        summary = getattr(e, "summary", None)
        print("\n" + "!" * 78)
        print(f"!!! FAILED: {type(e).__name__}: {e}")
        print(f"!!! What happened: {what}")
        print(f"!!! How to fix:    {fix}")
        if isinstance(summary, dict):
            keep = {k: summary.get(k) for k in ("phase", "complete", "spend_phase", "spend_global", "stop_reason",
                                                 "n_incomplete", "warnings") if k in summary}
            print(f"!!! Phase state at the stop: {keep}")
        print("!" * 78)
        print("Full traceback (for diagnosis):")
        print(redact(traceback.format_exc()))
    finally:
        dur = time.time() - t0
        print(f"=== run finished: {outcome} after {dur:.1f} s; log: {log_path}")
        sys.stdout, sys.stderr = out, err
        fh.close()
        idx = LOG_DIR / "runs_index.csv"
        new = not idx.exists()
        with open(idx, "a", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["start", "command", "argv", "outcome", "seconds", "log_file"])
            w.writerow([start.isoformat(timespec="seconds"), command, redact(" ".join(argv)), outcome,
                        f"{dur:.1f}", log_path.name])
    return code
