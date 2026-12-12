"""Study-level spending guard measured by OpenRouter's own usage counter (SPEC §9, v0.2.2).

The study's key has a server-side limit of $50 with a DAILY reset, which we cannot change (no account access).
So the study cap is enforced here, on top of the client's per-request reservations and journal caps:

  * On the first paid phase, the key's current server-reported usage is stored as the study baseline
    (runs/key_baseline.json, never overwritten).
  * Before every paid phase: server usage - baseline + this phase's cap must be <= STUDY_CAP, and the key's
    remaining limit must cover the phase cap. Otherwise the phase does not start.
  * The client's own checks still apply; this module only relaxes check_key() to accept this key's limit.

Importing this module wraps decisions_client.run_phase for every caller (run.py and phases.py).
The key is read from the environment or, if absent, from the Windows user environment (no VS Code restart
needed). It is never printed or written.
"""
import inspect
import json
import os
from datetime import datetime, timezone

import config as C
import decisions_client as dc

BASELINE = C.RUNS / "key_baseline.json"
_original_run_phase = dc.run_phase
_SIG = inspect.signature(_original_run_phase)


def load_key():
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
                k = winreg.QueryValueEx(h, "OPENROUTER_API_KEY")[0]
        except OSError:
            k = None
        if k:
            os.environ["OPENROUTER_API_KEY"] = k
    if not k:
        raise dc.StopRun("OPENROUTER_API_KEY is not set (environment or Windows user settings)")
    return k


def baseline(status):
    if BASELINE.exists():
        return json.loads(BASELINE.read_text())
    b = {"usage_at_start": float(status["usage"]), "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "key_limit": status.get("limit"), "key_limit_reset": status.get("limit_reset"), "study_cap": C.STUDY_CAP}
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps(b, indent=1))
    print(f"[keyguard] study baseline recorded: key usage ${b['usage_at_start']:.4f} at {b['time']}")
    return b


def check_study_budget(phase, phase_cap, key=None, status=None):
    key = key or load_key()
    st = status or dc.key_status(key)
    if st.get("usage") is None:
        raise dc.StopRun("[keyguard] OpenRouter did not report key usage; refusing to spend without it")
    b = baseline(st)
    spent = float(st["usage"]) - b["usage_at_start"]
    remaining_key = st.get("limit_remaining")
    print(f"[keyguard] study spend by server counter ${spent:.4f} of cap ${C.STUDY_CAP:.2f}; "
          f"phase '{phase}' cap ${phase_cap:.2f}; key limit ${st.get('limit')} ({st.get('limit_reset')}), "
          f"remaining ${remaining_key}")
    if spent + phase_cap > C.STUDY_CAP:
        raise dc.StopRun(f"[keyguard] phase '{phase}' refused: study spend ${spent:.4f} + phase cap ${phase_cap:.2f} "
                         f"> study cap ${C.STUDY_CAP:.2f}")
    if remaining_key is not None and float(remaining_key) < phase_cap:
        raise dc.StopRun(f"[keyguard] phase '{phase}' refused: key has only ${remaining_key} left today")
    return spent


def guarded_run_phase(*args, **kwargs):
    kwargs["max_key_limit"] = C.KEY_LIMIT_MAX
    kwargs["allow_limit_reset"] = C.KEY_ALLOW_RESET
    bound = _SIG.bind_partial(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    a["global_cap"] = min(float(a["global_cap"]), C.GLOBAL_CAP)
    if not a["dry_run"]:
        a["api_key"] = a.get("api_key") or load_key()
        check_study_budget(a["phase"], float(a["phase_cap"]), key=a["api_key"])
    return _original_run_phase(*bound.args, **bound.kwargs)


dc.run_phase = guarded_run_phase
