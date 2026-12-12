"""OpenRouter Decisions API client for the link-validation study: hard budget, one append-only journal per
phase as the single source of truth, and no silent loss or stale results.

Endpoint: POST https://openrouter.ai/api/alpha/decisions (alpha). Key check: GET https://openrouter.ai/api/v1/key.
The API key is read from OPENROUTER_API_KEY (or passed in) and is never printed, logged or written to disk.

Files per phase in out_dir
--------------------------
<phase>.manifest.json   immutable list of planned keys (phase, model, item, run, payload_sha256), written before
                        anything is sent. A rerun with a different plan is refused; extend=True may only ADD keys.
<phase>.journal.jsonl   append-only, one JSON object per line, flush + fsync after every line:
                          rec="reserve"  written BEFORE each HTTP attempt (attempt number, reserved $)
                          rec="attempt"  the outcome of that attempt: status, http code, raw response JSON (or the
                                         raw text if it is not JSON), error text, reserved / actual cost, timestamps
                        Terminal statuses: ok, refusal, error_final, stopped_model. Non-terminal: retryable_error,
                        run_stopped. Exactly one terminal record per planned key; a second one is a fatal error.
<phase>.results.csv     derived (rewritten at phase end): one row per planned key, INCOMPLETE rows included.
<phase>.summary.json    derived: the reconcile() summary.
Spend = sum over reserve records of the proven usage.cost of the outcome, else the full reservation (an attempt
with unknown cost, a timeout, a malformed answer or a crash mid-request is counted at its reservation).

Usage
-----
    import decisions_client as dc

    LABELS = ["correct", "wrong", "cannot_tell"]          # criteria keys
    CRITERIA = {"correct": "...", "wrong": "...", "cannot_tell": "..."}

    def build_payload(model, item, run):                  # must be deterministic (it is hashed)
        order = LABELS if run % 2 == 0 else LABELS[::-1]  # option order is preserved in the request
        return dc.build_request(model, {"paper": item["title"], "concept": item["concept"]}, "link",
                                "Is this concept a correct tag for this paper?", CRITERIA, order)

    prices = dc.fetch_prices("cache/decision_prices.json")      # public model list, cached 24 h
    common = dict(models=["typesafe/jev-1.14"], items=items, build_payload=build_payload, question_key="link",
                  labels=LABELS, runs=2, out_dir="runs", prices=prices, global_cap=38.0,
                  provider_prefs={"typesafe/jev-1.14": {"allow_fallbacks": False}})

    dc.run_phase("pilot", phase_cap=1.0, dry_run=True, **common)    # validate + estimate; sends nothing
    s = dc.run_phase("pilot", phase_cap=1.0, dry_run=False, **common)
    # Before sending, check_key() refuses unless the key has a server-side limit <= max_key_limit ($40) that does
    # not reset; after the phase the server-reported usage increase is compared with the journal spend.
    if not s["complete"]:
        print(s["incomplete"][:10])      # rerun the same call to resume: only non-terminal keys are sent

    cpt = dc.calibrate_chars_per_token(["runs/pilot.journal.jsonl"])          # low percentile of chars/token
    dc.run_phase("main", phase_cap=30.0, dry_run=False, cost_model=dc.CostModel(chars_per_token=cpt), **common)
    # cost_model may also be {model: CostModel(...)}. Reservation per attempt = conservative token estimate x
    # input price + max output tokens x output price + per-request price + web_searches x web_search price. An
    # actual usage.cost above the reservation stops the run (StopRun) so that the estimate can be recalibrated.
    dc.reconcile("runs", "main")         # read-only integrity check / summary at any time

run_phase raises StopRun (HTTP 401/402/403, key check failed, cost above reservation) or BudgetExceeded after
writing the journal and the derived summary; the exception carries it as `.summary`.
"""
import csv
import hashlib
import http.client as httplib
import io
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
MODELS_URL = "https://openrouter.ai/api/v1/models?output_modalities=decisions"
KEY_URL = "https://openrouter.ai/api/v1/key"     # GET current API key: data.limit, limit_remaining, usage, ...
UA = "emerging-networks-link-validation/0.2 (research script)"

DEFAULT_CHARS_PER_TOKEN = 3.0    # conservative; replace by calibrate_chars_per_token() after the pilot
MAX_ATTEMPTS = 5                 # HTTP attempts per key per run_phase call
MAX_RETRY_AFTER = 900.0          # cap on an honoured Retry-After, seconds
PROB_TOL = 0.03                  # probabilities must sum to 1 +- PROB_TOL
TERMINAL = ("ok", "refusal", "error_final", "stopped_model")
NONTERMINAL = ("retryable_error", "run_stopped")

OUTCOME_FIELDS = ("rec", "phase", "model", "item", "run", "payload_sha256", "payload_chars", "attempt", "attempt_id",
                  "status", "terminal", "http_status", "error", "label", "probabilities", "probs_valid",
                  "probs_issue", "confidence", "model_snapshot", "provider", "response_id", "input_tokens",
                  "output_tokens", "reserved", "cost", "cost_estimated", "spent", "t_start", "t_end",
                  "raw", "raw_text")
CSV_FIELDS = ("phase", "model", "item", "run", "status", "label", "probabilities", "probs_valid", "probs_issue",
              "confidence", "model_snapshot", "provider", "response_id", "input_tokens", "output_tokens", "cost",
              "cost_estimated", "http_status", "error", "attempts", "payload_sha256")


class BudgetExceeded(RuntimeError):
    summary = None


class StopRun(RuntimeError):
    """Unrecoverable condition (bad key, no credit, no server-side limit): stop the whole run."""
    summary = None


class IntegrityError(RuntimeError):
    """The manifest or journal is inconsistent with itself or with the plan. Never ignored."""


class PriceError(ValueError):
    """A model's price is unknown, unparseable or zero."""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sleep(seconds):          # indirection so tests can skip back-off waits
    time.sleep(seconds)


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _atomic_write(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def canonical_body(payload):
    """The exact request body sent (and hashed). Key order is kept, so the option order survives."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def payload_sha256(payload):
    return hashlib.sha256(canonical_body(payload).encode("utf8")).hexdigest()


# --------------------------------------------------------------------------- prices and cost model

def _parse_price(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f >= 0 else None      # OpenRouter uses "-1" for variable pricing


def fetch_prices(cache_path, max_age_s=86400):
    """Pricing dict per decision model from OpenRouter's public model list (cached for max_age_s).
    Returns {model_id: {"prompt": usd_per_token, "completion": ..., "request": ..., ...}}; an unparseable or
    negative value is kept as None so that model_price() rejects the model."""
    cache_path = Path(cache_path)
    if cache_path.exists() and time.time() - cache_path.stat().st_mtime < max_age_s:
        return json.loads(cache_path.read_text(encoding="utf8"))
    req = urllib.request.Request(MODELS_URL, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)["data"]
    prices = {m["id"]: {k: _parse_price(v) for k, v in (m.get("pricing") or {}).items()} for m in data}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(cache_path, json.dumps(prices, indent=1))
    return prices


def model_price(prices, model):
    """Validated pricing dict for one model. Raises PriceError if the model is absent, any listed price field is
    unparseable, the prompt price is missing, or the model is free (prompt and per-request price both zero).
    A bare number is read as the prompt price per token."""
    if model not in prices:
        raise PriceError(f"model {model!r} is not in the fetched decision-model price list")
    p = prices[model]
    if _num(p):
        p = {"prompt": p}
    if not isinstance(p, dict):
        raise PriceError(f"{model}: price entry {p!r} is not understood")
    out = {}
    for k, v in p.items():
        f = _parse_price(v)
        if f is None:
            raise PriceError(f"{model}: price field {k!r}={v!r} is unknown or unparseable")
        out[k] = f
    if "prompt" not in out:
        raise PriceError(f"{model}: no prompt price in the price list")
    if out["prompt"] == 0 and out.get("request", 0.0) == 0:
        raise PriceError(f"{model}: price is zero (prompt and per-request); refusing a silent $0 estimate")
    return out


def estimate_tokens(payload, chars_per_token=DEFAULT_CHARS_PER_TOKEN):
    return len(canonical_body(payload)) / chars_per_token


class CostModel:
    """Conservative maximum cost of ONE attempt:
       ((chars / chars_per_token) + overhead_tokens) * margin * max(prompt, cache read/write price)
       + max_output_tokens * margin * (completion + internal_reasoning price) + request price
       + web_searches * web_search price."""

    def __init__(self, chars_per_token=DEFAULT_CHARS_PER_TOKEN, overhead_tokens=300, margin=1.5,
                 max_output_tokens=1000, web_searches=1):
        if not (chars_per_token > 0 and margin >= 1 and overhead_tokens >= 0 and max_output_tokens >= 0):
            raise ValueError("invalid cost model parameters")
        self.chars_per_token, self.overhead_tokens, self.margin = chars_per_token, overhead_tokens, margin
        self.max_output_tokens, self.web_searches = max_output_tokens, web_searches

    def reserve_amount(self, payload, price):
        tokens = (estimate_tokens(payload, self.chars_per_token) + self.overhead_tokens) * self.margin
        per_in = max(price.get(k, 0.0) for k in ("prompt", "input_cache_read", "input_cache_write"))
        per_out = price.get("completion", 0.0) + price.get("internal_reasoning", 0.0)
        return (tokens * per_in + self.max_output_tokens * self.margin * per_out + price.get("request", 0.0)
                + self.web_searches * price.get("web_search", 0.0))

    def __repr__(self):
        return (f"CostModel(chars_per_token={self.chars_per_token}, overhead_tokens={self.overhead_tokens}, "
                f"margin={self.margin}, max_output_tokens={self.max_output_tokens}, web_searches={self.web_searches})")


def calibrate_chars_per_token(journal_paths, percentile=5.0, min_records=20):
    """Chars-per-token ratio from journal outcome records with an actual usage.input_tokens: the given low
    percentile of payload_chars / input_tokens (a low ratio over-estimates tokens, i.e. is conservative)."""
    ratios = []
    for p in journal_paths:
        recs, _ = read_journal_lines(p)
        for r in recs:
            if (r.get("rec") == "attempt" and _num(r.get("input_tokens")) and r["input_tokens"] > 0
                    and _num(r.get("payload_chars")) and r["payload_chars"] > 0):
                ratios.append(r["payload_chars"] / r["input_tokens"])
    if len(ratios) < min_records:
        raise ValueError(f"only {len(ratios)} records with input_tokens; need {min_records} to calibrate")
    ratios.sort()
    k = int(math.floor(percentile / 100.0 * (len(ratios) - 1)))
    print(f"[calibrate] {len(ratios)} records: chars/token min {ratios[0]:.3f}, median {ratios[len(ratios) // 2]:.3f}, "
          f"p{percentile:g} {ratios[k]:.3f} (used)")
    return ratios[k]


# --------------------------------------------------------------------------- key check

def get_json(url, key, timeout=30):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def key_status(key):
    """GET /api/v1/key. Returns limit, limit_remaining, limit_reset, usage (USD) and a few flags. The key label
    (a partial key) is deliberately not returned."""
    try:
        obj = get_json(KEY_URL, key)
    except urllib.error.HTTPError as e:
        raise StopRun(f"key check failed: HTTP {e.code}") from None
    except (OSError, httplib.HTTPException, ValueError) as e:
        raise StopRun(f"key check failed: {type(e).__name__}: {e}") from None
    d = obj.get("data") if isinstance(obj, dict) else None
    if not isinstance(d, dict):
        raise StopRun("key check failed: response has no 'data' object")
    return {k: d.get(k) for k in ("limit", "limit_remaining", "limit_reset", "usage", "include_byok_in_limit",
                                  "is_free_tier", "is_management_key")}


def check_key(key, max_limit=40.0, allow_limit_reset=False):
    """Refuse (StopRun) unless the key has a server-side spending limit <= max_limit that does not reset
    (a daily/weekly/monthly reset would not be a hard total cap). Prints limit, usage and remaining credit."""
    s = key_status(key)
    lim, usage = s["limit"], s["usage"]
    if not _num(lim):
        raise StopRun(f"the API key has no server-side spending limit; set one <= ${max_limit:.2f} "
                      "at https://openrouter.ai/settings/keys before any paid phase")
    if lim > max_limit + 1e-9:
        raise StopRun(f"the API key limit ${lim:.2f} is above the allowed maximum ${max_limit:.2f}")
    if s["limit_reset"] and not allow_limit_reset:
        raise StopRun(f"the API key limit resets ({s['limit_reset']}), so it is not a hard total cap; "
                      "set reset to 'never' or pass allow_limit_reset=True")
    if not _num(usage):
        raise StopRun("the key check did not report usage")
    rem = s["limit_remaining"] if _num(s["limit_remaining"]) else lim - usage
    print(f"[key] server-side limit ${lim:.2f}, used ${usage:.6f}, remaining credit on this key ${rem:.6f}")
    return s


# --------------------------------------------------------------------------- request and response

def build_request(model, state, question_key, instructions, criteria, option_order, provider=None):
    """criteria: dict label -> definition; option_order: list of labels (permuted between runs) — the request
    lists the criteria exactly in this order. provider: optional routing preferences, e.g. {"allow_fallbacks": False}."""
    if len(option_order) != len(criteria) or set(option_order) != set(criteria):
        raise ValueError("option order must contain every criteria label exactly once")
    req = {"model": model, "state": state,
           "questions": {question_key: {"type": "choice", "instructions": instructions,
                                        "criteria": {k: criteria[k] for k in option_order}}}}
    if provider is not None:
        req["provider"] = provider
    return req


def check_probabilities(p, labels):
    """(probabilities, None) if present and valid (keys subset of labels, values in [0,1], sum 1 +- PROB_TOL),
    else (None, reason). Missing labels are NOT filled in."""
    if p is None:
        return None, "absent"
    if not isinstance(p, dict) or not p:
        return None, "not a non-empty object"
    extra = sorted(set(p) - set(labels))
    if extra:
        return None, f"unknown labels {extra}"
    for k, v in p.items():
        if not _num(v) or not 0.0 <= v <= 1.0:
            return None, f"value for {k!r} is {v!r}, not a number in [0,1]"
    s = sum(float(v) for v in p.values())
    if abs(s - 1.0) > PROB_TOL:
        return None, f"sum is {s:.4f}"
    return {k: float(v) for k, v in p.items()}, None


def extract_billing(obj):
    """Billing and provenance fields of a decoded response; anything absent or invalid is None (never 0)."""
    obj = obj if isinstance(obj, dict) else {}
    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}

    def nonneg_int(v):
        return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None
    cost = usage.get("cost")
    return {"cost": float(cost) if _num(cost) and cost >= 0 else None,
            "input_tokens": nonneg_int(usage.get("input_tokens")),
            "output_tokens": nonneg_int(usage.get("output_tokens")),
            "model_snapshot": obj.get("model") if isinstance(obj.get("model"), str) else None,
            "provider": obj.get("provider") if isinstance(obj.get("provider"), str) else None,
            "response_id": obj.get("id") if isinstance(obj.get("id"), str) else None}


def validate_answer(obj, question_key, labels):
    """Answer validation only (billing is separate). Returns (status, fields, error) with status 'ok', 'refusal'
    or 'malformed'. A valid answer is a choice among `labels` or a refusal."""
    empty = {"label": None, "probabilities": None, "probs_valid": False, "probs_issue": None, "confidence": None}
    if not isinstance(obj, dict):
        return "malformed", empty, "response is not a JSON object"
    answers = obj.get("answers")
    if not isinstance(answers, dict):
        return "malformed", empty, "no 'answers' object"
    ans = answers.get(question_key)
    if not isinstance(ans, dict):
        return "malformed", empty, f"no answer for question {question_key!r}"
    t = ans.get("type")
    if t == "refusal":
        return "refusal", {**empty, "probs_issue": "refusal"}, None
    if t != "choice":
        return "malformed", empty, f"unexpected answer type {t!r}"
    choice = ans.get("choice")
    if not isinstance(choice, str) or choice not in labels:
        return "malformed", empty, f"choice {choice!r} not among {list(labels)}"
    probs, issue = check_probabilities(ans.get("probabilities"), labels)
    conf = ans.get("confidence")
    return "ok", {"label": choice, "probabilities": probs, "probs_valid": probs is not None, "probs_issue": issue,
                  "confidence": float(conf) if _num(conf) else None}, None


def post(payload, key, timeout=120):
    """Send one request; return the raw response text. Non-2xx raises urllib.error.HTTPError."""
    body = canonical_body(payload).encode("utf8")
    req = urllib.request.Request(ENDPOINT, data=body, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf8", "replace")


def _retry_after(headers):
    if headers is None:
        return None
    try:
        v = headers.get("Retry-After")
    except Exception:
        return None
    if v is None:
        return None
    try:
        s = float(str(v).strip())
    except ValueError:
        return None          # HTTP-date form: fall back to exponential back-off
    return min(s, MAX_RETRY_AFTER) if math.isfinite(s) and s >= 0 else None


# --------------------------------------------------------------------------- manifest and journal

def _paths(out_dir, phase):
    out_dir = Path(out_dir)
    return (out_dir / f"{phase}.manifest.json", out_dir / f"{phase}.journal.jsonl",
            out_dir / f"{phase}.results.csv", out_dir / f"{phase}.summary.json")


def load_manifest(path):
    """{(model, item, run): payload_sha256} in planned order."""
    m = json.loads(Path(path).read_text(encoding="utf8"))
    out = {}
    for e in m["keys"]:
        k = (e["model"], e["item"], e["run"])
        if k in out:
            raise IntegrityError(f"{path}: duplicate key {k}")
        out[k] = e["payload_sha256"]
    return out


def _write_manifest(path, phase, plan, previous_sha=None):
    doc = {"phase": phase, "created": _now(), "previous_manifest_sha256": previous_sha, "n_keys": len(plan),
           "keys": [{"model": k[0], "item": k[1], "run": k[2], "payload_sha256": h} for k, h in plan.items()]}
    _atomic_write(path, json.dumps(doc, ensure_ascii=False, indent=0))


def read_journal_lines(path):
    """Parse a journal strictly. Returns (records, tail) where tail is None or a dict describing an unterminated
    last line: kind 'missing_newline' (a complete record, kept) or 'partial' (crash mid-write: reported and
    ignored). Any other unparseable line raises IntegrityError."""
    path = Path(path)
    if not path.exists():
        return [], None
    data = path.read_bytes()
    recs, pos, n, tail = [], 0, 0, None
    while pos < len(data):
        n += 1
        nl = data.find(b"\n", pos)
        if nl == -1:
            frag = data[pos:]
            try:
                rec = json.loads(frag.decode("utf8"))
            except (UnicodeDecodeError, ValueError):
                rec = None
            if isinstance(rec, dict):
                recs.append(rec)
                tail = {"kind": "missing_newline", "line": n, "offset": pos}
            else:
                tail = {"kind": "partial", "line": n, "offset": pos, "nbytes": len(frag)}
                print(f"WARNING {path.name}: last line {n} is truncated ({len(frag)} bytes, crash mid-write?); "
                      "it is ignored")
            break
        line = data[pos:nl]
        pos = nl + 1
        try:
            rec = json.loads(line.decode("utf8"))
        except (UnicodeDecodeError, ValueError):
            rec = None
        if not isinstance(rec, dict):
            raise IntegrityError(f"{path}: corrupt line {n} (not the last line); refusing to continue")
        recs.append(rec)
    return recs, tail


class JournalState:
    """Validated content of one phase journal."""

    def __init__(self, path, phase, plan=None):
        self.path, self.phase = Path(path), phase
        self.records, self.tail = read_journal_lines(path)
        self.terminal, self.attempts, self.last_event = {}, Counter(), {}
        reserves, outcomes = {}, {}
        for i, r in enumerate(self.records, 1):
            where = f"{self.path.name} record {i}"
            if r.get("phase") != phase:
                raise IntegrityError(f"{where}: phase {r.get('phase')!r} != {phase!r}")
            key = (r.get("model"), r.get("item"), r.get("run"))
            if plan is not None:
                if key not in plan:
                    raise IntegrityError(f"{where}: key {key} is not in the manifest/plan")
                if r.get("payload_sha256") != plan[key]:
                    raise IntegrityError(f"{where}: payload hash for {key} differs from the plan "
                                         "(payload changed since it was sent)")
            kind = r.get("rec")
            if kind == "reserve":
                aid = r.get("attempt_id")
                if not aid or aid in reserves:
                    raise IntegrityError(f"{where}: missing or duplicate attempt_id {aid!r}")
                if not _num(r.get("reserved")) or r["reserved"] < 0:
                    raise IntegrityError(f"{where}: invalid reservation {r.get('reserved')!r}")
                if key in self.terminal:
                    raise IntegrityError(f"{where}: attempt after the terminal record for {key}")
                reserves[aid] = r
                self.attempts[key] += 1
            elif kind == "attempt":
                st = r.get("status")
                if st not in TERMINAL + NONTERMINAL:
                    raise IntegrityError(f"{where}: unknown status {st!r}")
                if key in self.terminal:
                    raise IntegrityError(f"{where}: DUPLICATE terminal record for {key} "
                                         f"(first: {self.terminal[key]['status']}, then: {st})")
                if st != "stopped_model":
                    aid = r.get("attempt_id")
                    if aid not in reserves:
                        raise IntegrityError(f"{where}: outcome without a reserve record ({aid!r})")
                    if aid in outcomes:
                        raise IntegrityError(f"{where}: second outcome for attempt {aid!r}")
                    outcomes[aid] = r
                if st in TERMINAL:
                    self.terminal[key] = r
            else:
                raise IntegrityError(f"{where}: unknown record type {kind!r}")
            self.last_event[key] = r
        self.spend = self.spend_proven = self.spend_kept = 0.0
        self.n_unproven = 0
        for aid, rv in reserves.items():
            o = outcomes.get(aid)
            if o is not None and _num(o.get("cost")):
                self.spend_proven += o["cost"]
            else:
                self.spend_kept += rv["reserved"]
                self.n_unproven += 1
        self.spend = self.spend_proven + self.spend_kept
        self.n_attempts = len(reserves)


class Journal:
    """Appender for one phase journal. Repairs a crash-truncated last line first (the fragment is saved to a
    side file, never silently dropped), then appends whole lines with flush + os.fsync."""

    def __init__(self, path, phase, plan):
        self.path = Path(path)
        self.state = JournalState(path, phase, plan)
        self._repair_tail(self.state.tail)
        self.terminal = set(self.state.terminal)
        self.attempts = Counter(self.state.attempts)
        self.lock = threading.Lock()
        self.f = open(self.path, "ab")

    def _repair_tail(self, tail):
        if not tail:
            return
        if tail["kind"] == "missing_newline":
            with open(self.path, "ab") as f:
                f.write(b"\n")
                f.flush()
                os.fsync(f.fileno())
            return
        with open(self.path, "rb") as f:
            f.seek(tail["offset"])
            frag = f.read()
        side = self.path.with_name(f"{self.path.name}.truncated-{datetime.now().strftime('%Y%m%dT%H%M%S%f')}.bin")
        with open(side, "wb") as f:
            f.write(frag)
            f.flush()
            os.fsync(f.fileno())
        with open(self.path, "r+b") as f:
            f.truncate(tail["offset"])
            f.flush()
            os.fsync(f.fileno())
        print(f"WARNING {self.path.name}: removed truncated last line ({len(frag)} bytes), saved to {side.name}")

    def next_attempt(self, key):
        with self.lock:
            self.attempts[key] += 1
            return self.attempts[key]

    def append(self, rec):
        line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf8")
        key = (rec["model"], rec["item"], rec["run"])
        with self.lock:
            if key in self.terminal:
                raise IntegrityError(f"refusing to write a record for {key}: it already has a terminal record")
            self.f.write(line)
            self.f.flush()
            os.fsync(self.f.fileno())
            if rec["rec"] == "attempt" and rec["status"] in TERMINAL:
                self.terminal.add(key)

    def close(self):
        self.f.close()


# --------------------------------------------------------------------------- budget

class Budget:
    """Committed spend = journal spend + reservations of requests in flight. A request is sent only after its
    reservation fits under both caps, so the caps hold across threads. A reservation is released (replaced by
    the actual cost) only when the response proves the cost."""

    def __init__(self, global_spent, phase_spent, global_cap, phase_cap, phase):
        self.g, self.p, self.global_cap, self.phase_cap, self.phase = global_spent, phase_spent, global_cap, phase_cap, phase
        self.session = 0.0
        self.lock = threading.Lock()

    def check_plan(self, estimate):
        if self.g + estimate > self.global_cap:
            raise BudgetExceeded(f"global cap ${self.global_cap:.2f}: spent ${self.g:.6f} + estimate ${estimate:.6f}")
        if self.p + estimate > self.phase_cap:
            raise BudgetExceeded(f"phase '{self.phase}' cap ${self.phase_cap:.2f}: spent ${self.p:.6f} "
                                 f"+ estimate ${estimate:.6f}")

    def reserve(self, amount):
        with self.lock:
            if self.g + amount > self.global_cap or self.p + amount > self.phase_cap:
                raise BudgetExceeded(f"cap reached: committed global ${self.g:.6f}/{self.global_cap}, phase "
                                     f"${self.p:.6f}/{self.phase_cap}; next attempt reserves ${amount:.6f}")
            self.g += amount
            self.p += amount
            self.session += amount

    def settle(self, amount, cost):
        if cost is None:          # unknown cost: the reservation stays spent
            return
        with self.lock:
            d = cost - amount
            self.g += d
            self.p += d
            self.session += d


def _other_phases_spend(out_dir, phase):
    tot = 0.0
    for p in sorted(Path(out_dir).glob("*.journal.jsonl")):
        other = p.name[:-len(".journal.jsonl")]
        if other != phase:
            tot += JournalState(p, other).spend
    return tot


# --------------------------------------------------------------------------- reconcile

def reconcile(out_dir, phase, stop_reason=None, write=True, quiet=False):
    """Read-only check of a phase against its manifest. Every planned key is either terminal or listed in
    `incomplete` with a reason; `complete` is True only if nothing is incomplete. Also reports spend, unknown
    costs, invalid probabilities, and per model the distinct snapshots/providers seen (drift warning if > 1).
    With write=True the derived <phase>.results.csv and <phase>.summary.json are rewritten."""
    man_path, jr_path, csv_path, sum_path = _paths(out_dir, phase)
    if not man_path.exists():
        raise FileNotFoundError(f"no manifest for phase {phase!r} in {out_dir}")
    plan = load_manifest(man_path)
    st = JournalState(jr_path, phase, plan)
    incomplete, per_model, warnings, rows = [], {}, [], []
    snaps, provs = {}, {}
    n_cost_unknown = n_probs_invalid = 0
    for key, h in plan.items():
        m = key[0]
        pm = per_model.setdefault(m, {"planned": 0, "incomplete": 0, **{s: 0 for s in TERMINAL}})
        pm["planned"] += 1
        t = st.terminal.get(key)
        if t is None:
            last = st.last_event.get(key)
            if last is None:
                reason = "never attempted" + (f" (run stopped: {stop_reason})" if stop_reason else "")
            elif last["rec"] == "reserve":
                reason = f"attempt {last.get('attempt')} sent but no outcome recorded (crash or kill mid-request)"
            else:
                reason = f"{last['status']} after {st.attempts[key]} attempt(s): {last.get('error')}"
            incomplete.append({"model": m, "item": key[1], "run": key[2], "reason": reason})
            pm["incomplete"] += 1
            rows.append({"phase": phase, "model": m, "item": key[1], "run": key[2], "status": "INCOMPLETE",
                         "error": reason, "attempts": st.attempts[key], "payload_sha256": h})
            continue
        pm[t["status"]] += 1
        if t["status"] in ("ok", "refusal"):
            snaps.setdefault(m, Counter())[t.get("model_snapshot")] += 1
            provs.setdefault(m, Counter())[t.get("provider")] += 1
            if t.get("cost") is None:
                n_cost_unknown += 1
            if t["status"] == "ok" and not t.get("probs_valid"):
                n_probs_invalid += 1
        row = {k: t.get(k) for k in CSV_FIELDS}
        row["probabilities"] = json.dumps(t.get("probabilities")) if t.get("probabilities") is not None else ""
        row["attempts"] = st.attempts[key]
        rows.append(row)
    drift = {}
    for m in per_model:
        s = {k: v for k, v in snaps.get(m, Counter()).items() if k is not None}
        p = {k: v for k, v in provs.get(m, Counter()).items() if k is not None}
        per_model[m]["snapshots"], per_model[m]["providers"] = s, p
        per_model[m]["snapshot_missing"] = snaps.get(m, Counter()).get(None, 0)
        per_model[m]["provider_missing"] = provs.get(m, Counter()).get(None, 0)
        if len(s) > 1 or len(p) > 1:
            drift[m] = {"snapshots": s, "providers": p}
            warnings.append(f"DRIFT: {m} was served by {len(s)} snapshots {s} and {len(p)} providers {p}")
        if per_model[m]["stopped_model"]:
            warnings.append(f"{m}: {per_model[m]['stopped_model']} keys stopped (model unavailable, HTTP 404)")
    if n_cost_unknown:
        warnings.append(f"{n_cost_unknown} answers without usage.cost: counted at their reservation")
    if n_probs_invalid:
        warnings.append(f"{n_probs_invalid} ok answers have missing/invalid probabilities (stored as null)")
    if st.tail:
        warnings.append(f"journal tail: {st.tail['kind']} at line {st.tail['line']}")
    summary = {"phase": phase, "complete": not incomplete, "planned": len(plan), "terminal": len(st.terminal),
               "by_status": dict(Counter(t["status"] for t in st.terminal.values())),
               "n_incomplete": len(incomplete), "incomplete": incomplete, "per_model": per_model, "drift": drift,
               "spend_phase": st.spend, "spend_proven": st.spend_proven, "spend_reserved_kept": st.spend_kept,
               "attempts": st.n_attempts, "attempts_cost_unproven": st.n_unproven, "warnings": warnings,
               "stop_reason": stop_reason}
    if write:
        sio = io.StringIO()
        w = csv.DictWriter(sio, fieldnames=CSV_FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_FIELDS})
        _atomic_write(csv_path, sio.getvalue())
        _atomic_write(sum_path, json.dumps(summary, indent=1, ensure_ascii=False))
    if not quiet:
        for m, pm in per_model.items():
            counts = ", ".join(f"{s} {pm[s]}" for s in TERMINAL + ("incomplete",) if pm[s])
            print(f"[{phase}] {m}: planned {pm['planned']} -> {counts}; snapshots {pm['snapshots']}; "
                  f"providers {pm['providers']}")
        for wmsg in warnings:
            print(f"[{phase}] !!! WARNING {wmsg}")
        print(f"[{phase}] journal spend ${st.spend:.6f} (proven ${st.spend_proven:.6f}, "
              f"kept reservations ${st.spend_kept:.6f}) over {st.n_attempts} attempts")
        if incomplete:
            print(f"[{phase}] !!! PHASE INCOMPLETE: {len(incomplete)} of {len(plan)} keys have no terminal record "
                  f"(first: {incomplete[0]})")
        else:
            print(f"[{phase}] phase complete: all {len(plan)} planned keys are terminal")
    return summary


# --------------------------------------------------------------------------- phase runner

def run_phase(phase, models, items, build_payload, question_key, labels, runs, out_dir, prices,
              global_cap, phase_cap, dry_run=True, workers=4, provider_prefs=None, cost_model=None,
              extend=False, max_key_limit=40.0, allow_limit_reset=False, api_key=None, timeout=120,
              stop_on_underestimate=True):
    """Ask every model about every item, `runs` times; resumable.

    items: list of dicts with a unique 'item' id (str or int); build_payload(model, item, run) -> request dict
    (deterministic; its 'model' must equal `model` and its question criteria must equal `labels`).
    provider_prefs: optional {model: provider preferences dict}, put into the request as "provider".
    cost_model: a CostModel for all models, or {model: CostModel} (e.g. web_searches=0 for a model whose price
    list has a web_search price but that you have verified does not search; an under-reservation stops the run).
    Returns the reconcile() summary plus session fields (sent attempts, session spend, server usage delta).
    The summary's "complete" is False while any planned key lacks a terminal record.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", phase):
        raise ValueError(f"phase name {phase!r} must match [A-Za-z0-9_.-]+")
    if len(set(models)) != len(models):
        raise ValueError("duplicate models")
    cost_model = cost_model or CostModel()
    if isinstance(cost_model, dict):            # per-model cost models, e.g. web_searches=0 for some
        missing = [m for m in models if m not in cost_model]
        if missing:
            raise ValueError(f"cost_model has no entry for {missing}")
        cm = dict(cost_model)
    else:
        cm = {m: cost_model for m in models}
    provider_prefs = provider_prefs or {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path, jr_path, _, _ = _paths(out_dir, phase)
    ids = [it["item"] for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item ids in phase input")
    for i in ids:
        if isinstance(i, bool) or not isinstance(i, (str, int)):
            raise ValueError(f"item id {i!r} must be str or int")
    unknown_pref = set(provider_prefs) - set(models)
    if unknown_pref:
        raise ValueError(f"provider_prefs for models not in this phase: {sorted(unknown_pref)}")
    price = {m: model_price(prices, m) for m in models}          # PriceError on unknown/zero price

    # ---- plan: every key with its exact payload and hash
    plan, entries = {}, []
    for m in models:
        for it in items:
            for r in range(runs):
                p = build_payload(m, it, r)
                if not isinstance(p, dict) or p.get("model") != m:
                    raise ValueError(f"build_payload({m!r}, {it['item']!r}, {r}) returned a payload for "
                                     f"model {p.get('model') if isinstance(p, dict) else p!r}")
                q = (p.get("questions") or {}).get(question_key) or {}
                if set(q.get("criteria") or {}) != set(labels):
                    raise ValueError(f"payload criteria {list(q.get('criteria') or {})} != labels {list(labels)}")
                if m in provider_prefs:
                    if "provider" in p and p["provider"] != provider_prefs[m]:
                        raise ValueError(f"payload provider {p['provider']} conflicts with provider_prefs[{m!r}]")
                    p = {**p, "provider": provider_prefs[m]}
                key, h = (m, it["item"], r), payload_sha256(p)
                plan[key] = h
                entries.append((key, p, h, len(canonical_body(p)), cm[m].reserve_amount(p, price[m])))

    # ---- manifest: immutable unless explicitly extended (and then only by adding keys)
    manifest_action = "new"
    if man_path.exists():
        old = load_manifest(man_path)
        changed = [k for k in old if k in plan and old[k] != plan[k]]
        if changed:
            raise IntegrityError(f"[{phase}] payload hash changed for {len(changed)} planned keys "
                                 f"(e.g. {changed[0]}); refusing (results would be stale). Use a new phase name.")
        removed = [k for k in old if k not in plan]
        added = [k for k in plan if k not in old]
        if removed:
            raise IntegrityError(f"[{phase}] {len(removed)} keys of the existing manifest are not in this plan "
                                 f"(e.g. {removed[0]}); refusing")
        if added and not extend:
            raise IntegrityError(f"[{phase}] plan adds {len(added)} keys to the existing manifest "
                                 f"(e.g. {added[0]}); pass extend=True to add them")
        manifest_action = "extend" if added else "same"
        plan = {**old, **{k: plan[k] for k in added}}          # keep the original order, new keys last
    elif jr_path.exists():
        raise IntegrityError(f"[{phase}] journal exists without a manifest; refusing")

    state = JournalState(jr_path, phase, plan)
    todo = [e for e in entries if e[0] not in state.terminal]
    est = sum(e[4] for e in todo)
    g_spent = state.spend + _other_phases_spend(out_dir, phase)
    budget = Budget(g_spent, state.spend, global_cap, phase_cap, phase)
    print(f"[{phase}] plan: {len(plan)} keys ({len(models)} models x {len(items)} items x {runs} runs), "
          f"{len(state.terminal)} already terminal, {len(todo)} to send; manifest: {manifest_action}; {cost_model}")
    print(f"[{phase}] reserved estimate for one attempt each ${est:.6f}; spent so far: "
          f"global ${g_spent:.6f} / cap {global_cap}, phase ${state.spend:.6f} / cap {phase_cap}")
    budget.check_plan(est)
    if dry_run:
        print(f"[{phase}] dry run: nothing sent, nothing written")
        return {"dry_run": True, "planned": len(plan), "already_terminal": len(state.terminal),
                "requests": len(todo), "estimate": est, "manifest": manifest_action,
                "spent_phase": state.spend, "spent_global": g_spent}

    key_ = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key_:
        raise StopRun("OPENROUTER_API_KEY is not set")
    before = check_key(key_, max_key_limit, allow_limit_reset)
    rem = before["limit_remaining"]
    if _num(rem) and rem < est:
        print(f"[{phase}] !!! WARNING remaining key credit ${rem:.6f} < estimate ${est:.6f}: "
              "the run will stop with HTTP 402 before the end")
    if manifest_action != "same":
        _write_manifest(man_path, phase, plan,
                        hashlib.sha256(man_path.read_bytes()).hexdigest() if man_path.exists() else None)

    journal = Journal(jr_path, phase, plan)
    stop = threading.Event()
    stop_exc, stopped_models, lock = [], {}, threading.Lock()

    def halt(exc):
        with lock:
            if not stop_exc:
                stop_exc.append(exc)
        stop.set()

    def outcome(key, h, chars, **fields):
        rec = dict.fromkeys(OUTCOME_FIELDS)
        rec.update(rec="attempt", phase=phase, model=key[0], item=key[1], run=key[2], payload_sha256=h,
                   payload_chars=chars)
        rec.update(fields)
        journal.append(rec)

    def one(entry):
        key, payload, h, chars, amount = entry
        m = key[0]
        for local in range(1, MAX_ATTEMPTS + 1):
            if stop.is_set():
                return
            if m in stopped_models:
                t = _now()
                outcome(key, h, chars, status="stopped_model", terminal=True, reserved=0.0, spent=0.0,
                        error=f"not sent: model stopped ({stopped_models[m]})", t_start=t, t_end=t)
                return
            try:
                budget.reserve(amount)
            except BudgetExceeded as e:
                halt(e)
                return
            n, aid, t0 = journal.next_attempt(key), uuid.uuid4().hex, _now()
            journal.append({"rec": "reserve", "phase": phase, "model": m, "item": key[1], "run": key[2],
                            "payload_sha256": h, "attempt": n, "attempt_id": aid, "reserved": amount, "t": t0})
            code, text, err, retry_after = None, None, None, None
            try:
                text, code = post(payload, key_, timeout=timeout), 200
            except urllib.error.HTTPError as e:
                code, retry_after = e.code, _retry_after(e.headers)
                try:
                    text = e.read().decode("utf8", "replace")
                except Exception as e2:
                    text = f"<error body unreadable: {type(e2).__name__}: {e2}>"
                err = f"HTTP {code}: {text[:1000]}"
            except (OSError, httplib.HTTPException) as e:          # timeouts, resets, DNS, incomplete reads
                err = f"transport: {type(e).__name__}: {e}"
            base = dict(attempt=n, attempt_id=aid, http_status=code, reserved=amount, t_start=t0, t_end=_now())

            if code == 200:
                try:
                    obj = json.loads(text)
                except ValueError:
                    obj = None
                bill = extract_billing(obj)
                cost = bill["cost"]
                if obj is None:
                    status, fields, error = "error_final", {}, "malformed: response body is not JSON"
                else:
                    status, fields, error = validate_answer(obj, question_key, labels)
                    if status == "malformed":
                        status, error = "error_final", "malformed: " + error
                budget.settle(amount, cost)
                raw = {"raw": obj} if obj is not None else {"raw_text": text}
                outcome(key, h, chars, status=status, terminal=True, error=error, **base, **bill, **fields, **raw,
                        cost_estimated=None if cost is not None else amount,
                        spent=cost if cost is not None else amount)
                if cost is not None and cost > amount:
                    msg = (f"actual cost ${cost:.8f} > reservation ${amount:.8f} for {key}: the token estimate is "
                           "too low; recalibrate chars_per_token")
                    print(f"[{phase}] !!! WARNING {msg}")
                    if stop_on_underestimate:
                        halt(StopRun(msg))
                return

            cost_fields = dict(cost=None, cost_estimated=amount, spent=amount)   # cost unknown: keep reservation
            if code is None or code in (408, 429) or code >= 500:
                outcome(key, h, chars, status="retryable_error", terminal=False, error=err, raw_text=text,
                        **base, **cost_fields)
                if local < MAX_ATTEMPTS:
                    _sleep(retry_after if retry_after is not None else min(60.0, 2.0 ** local + random.random()))
                continue
            if code in (401, 402, 403):
                outcome(key, h, chars, status="run_stopped", terminal=False, error=err, raw_text=text,
                        **base, **cost_fields)
                halt(StopRun(f"HTTP {code} on {key}: {text[:300]}"))
                return
            outcome(key, h, chars, status="error_final", terminal=True, error=err, raw_text=text,
                    **base, **cost_fields)                           # 400, 404, 413 and other 4xx
            if code == 404:
                with lock:
                    if m not in stopped_models:
                        stopped_models[m] = f"HTTP 404 on item {key[1]!r} run {key[2]}"
                        print(f"[{phase}] !!! model {m} returned 404: stopping its remaining items")
            return
        # MAX_ATTEMPTS retryable failures: the key stays non-terminal (incomplete); a rerun retries it

    fatal = None
    try:
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(one, e) for e in todo]
            for n_done, f in enumerate(as_completed(futs), 1):
                try:
                    f.result()
                except Exception as e:                 # integrity or I/O error: stop everything, keep the first
                    if fatal is None:
                        fatal = e
                    stop.set()
                if n_done % 200 == 0:
                    print(f"[{phase}] {n_done}/{len(todo)} keys processed, committed phase spend ${budget.p:.6f}")
    finally:
        journal.close()
    if fatal is not None:
        raise fatal

    stop_reason = f"{type(stop_exc[0]).__name__}: {stop_exc[0]}" if stop_exc else None
    if stop_reason:
        print(f"[{phase}] !!! STOPPED: {stop_reason}")
    summary = reconcile(out_dir, phase, stop_reason=stop_reason, write=True)
    try:
        after = key_status(key_)
        delta = after["usage"] - before["usage"] if _num(after["usage"]) and _num(before["usage"]) else None
    except StopRun as e:
        delta = None
        print(f"[{phase}] !!! WARNING could not re-read the key after the phase: {e}")
    if delta is not None:
        print(f"[{phase}] server-reported usage increase ${delta:.6f} vs journal spend this session "
              f"${budget.session:.6f}: difference (server - journal) ${delta - budget.session:+.6f} "
              "(server usage can lag; other use of the same key also shows here)")
    summary.update(session_spend=budget.session, stopped_models=dict(stopped_models), server_usage_delta=delta,
                   server_minus_journal=None if delta is None else delta - budget.session)
    _atomic_write(_paths(out_dir, phase)[3], json.dumps(summary, indent=1, ensure_ascii=False))
    if stop_exc:
        stop_exc[0].summary = summary
        raise stop_exc[0]
    return summary
