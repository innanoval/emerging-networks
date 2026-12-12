"""Offline tests of decisions_client with a fake API: no network, no cost, no real key.
Run: python test_decisions_client.py        (exit code 1 if any test fails)"""
import contextlib
import csv
import email.message
import io
import json
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
from pathlib import Path

import decisions_client as dc

LABELS = ["correct", "wrong", "cannot_tell"]
CRIT = {k: f"definition of {k}" for k in LABELS}
PRICES = {"fake/model-a": 1e-7, "fake/model-b": {"prompt": "0.0000002", "completion": "0"}}
TEST_KEY = "sk-test-NOT-A-REAL-KEY-0000"
COST = 0.00002          # per-call cost reported by the fake (below the reservation)
SLEEPS = []


def _no_network(*a, **k):
    raise AssertionError("a test tried to use the network")


dc.urllib.request.urlopen = _no_network
dc._sleep = SLEEPS.append


# --------------------------------------------------------------------------- fakes

def ok_response(choice="correct", cost=COST, model="fake/model-a-2026", provider="Fake", probs="default",
                drop=()):
    if probs == "default":
        probs = {k: 0.0 for k in LABELS}
        probs[choice] = 0.9
        probs[[k for k in LABELS if k != choice][0]] = 0.1
    ans = {"type": "choice", "choice": choice, "confidence": 0.8}
    if probs is not None:
        ans["probabilities"] = probs
    r = {"id": "gen-dec-1", "model": model, "provider": provider, "answers": {"link": ans},
         "usage": {"input_tokens": 400, "output_tokens": 5, "cost": cost}}
    for d in drop:
        if d == "cost":
            del r["usage"]["cost"]
        else:
            del r[d]
    return r


def http_error(code, headers=None):
    h = email.message.Message()
    for k, v in (headers or {}).items():
        h[k] = v
    return urllib.error.HTTPError(dc.ENDPOINT, code, "err", h, io.BytesIO(b'{"error":{"code":%d}}' % code))


class Fake:
    """Fake Decisions endpoint and key endpoint. handler(payload, call_no) returns a dict (sent as JSON),
    a str (raw body) or raises."""

    def __init__(self, handler, limit=40.0, limit_reset=None):
        self.handler, self.limit, self.reset = handler, limit, limit_reset
        self.calls, self.key_calls, self.usage = [], 0, 0.0
        self.lock = threading.Lock()

    def post(self, payload, key, timeout=None):
        assert key == TEST_KEY
        with self.lock:
            self.calls.append(payload)
            n = len(self.calls)
        out = self.handler(payload, n)
        if isinstance(out, dict):
            c = (out.get("usage") or {}).get("cost")
            if isinstance(c, (int, float)):
                with self.lock:
                    self.usage += c
            return json.dumps(out)
        return out

    def get_json(self, url, key, timeout=30):
        assert url == dc.KEY_URL and key == TEST_KEY
        self.key_calls += 1
        rem = None if self.limit is None else self.limit - self.usage
        return {"data": {"label": "sk-or-v1-abc...xyz", "limit": self.limit, "limit_remaining": rem,
                         "limit_reset": self.reset, "usage": self.usage, "include_byok_in_limit": False,
                         "is_free_tier": False, "is_management_key": False}}

    def install(self):
        dc.post, dc.get_json = self.post, self.get_json
        return self


def ok_fake(**kw):
    return Fake(lambda p, n: ok_response(model=p["model"] + "-2026", **kw))


def payload(m, it, r):
    order = LABELS if r == 0 else LABELS[::-1]
    return dc.build_request(m, {"paper_title": it["title"]}, "link", "Is it right?", CRIT, order)


def items(n, title="x" * 400):
    return [{"item": f"W{i:03d}|C{i:03d}", "title": title} for i in range(n)]


def run(tmp, fake, n=10, runs=1, models=("fake/model-a",), phase="t", phase_cap=1.0, global_cap=35.0, dry=False,
        build=payload, prices=PRICES, workers=3, **kw):
    fake.install()
    return dc.run_phase(phase, list(models), items(n), build, "link", LABELS, runs, tmp, prices,
                        global_cap=global_cap, phase_cap=phase_cap, dry_run=dry, workers=workers,
                        api_key=TEST_KEY, **kw)


def reservation(model="fake/model-a", it=None, r=0):
    it = it or items(1)[0]
    return dc.CostModel().reserve_amount(payload(model, it, r), dc.model_price(PRICES, model))


def journal(tmp, phase="t"):
    return Path(tmp) / f"{phase}.journal.jsonl"


def outcomes(tmp, phase="t"):
    return [r for r in dc.read_journal_lines(journal(tmp, phase))[0] if r["rec"] == "attempt"]


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} not raised")


# --------------------------------------------------------------------------- unit tests

def test_option_order_and_provider(tmp):
    p0, p1 = payload("m", {"title": "t"}, 0), payload("m", {"title": "t"}, 1)
    assert list(p0["questions"]["link"]["criteria"]) == LABELS
    assert list(p1["questions"]["link"]["criteria"]) == LABELS[::-1]
    body = dc.canonical_body(p1)
    assert body.index('"cannot_tell"') < body.index('"wrong"') < body.index('"correct"'), "order lost in body"
    assert dc.payload_sha256(p0) != dc.payload_sha256(p1)
    p = dc.build_request("m", "s", "q", "i", CRIT, LABELS, provider={"allow_fallbacks": False})
    assert p["provider"] == {"allow_fallbacks": False}
    raises(ValueError, dc.build_request, "m", "s", "q", "i", CRIT, LABELS[:2])
    raises(ValueError, dc.build_request, "m", "s", "q", "i", CRIT, LABELS[:2] + LABELS[:1])


def test_validate_answer_and_billing(tmp):
    st, f, err = dc.validate_answer(ok_response("wrong"), "link", LABELS)
    assert st == "ok" and f["label"] == "wrong" and f["probs_valid"] and f["probabilities"]["wrong"] == 0.9
    st, f, _ = dc.validate_answer({"answers": {"link": {"type": "refusal"}}}, "link", LABELS)
    assert st == "refusal" and f["label"] is None and f["probabilities"] is None
    for bad in [None, [], {}, {"answers": {}}, {"answers": {"link": {"type": "noul", "noul": 0.5}}},
                {"answers": {"link": {"type": "choice", "choice": "maybe"}}}]:
        assert dc.validate_answer(bad, "link", LABELS)[0] == "malformed", bad
    # probabilities: only stored when present and valid, never padded with zeros
    sub = {"correct": 0.7, "wrong": 0.3}
    assert dc.check_probabilities(sub, LABELS) == (sub, None)
    for p, why in [(None, "absent"), ({"correct": 0.5}, "sum"), ({"correct": 0.5, "maybe": 0.5}, "unknown"),
                   ({"correct": 1.2, "wrong": -0.2}, "not a number in"), ({"correct": "1"}, "not a number"),
                   ({}, "non-empty")]:
        probs, issue = dc.check_probabilities(p, LABELS)
        assert probs is None and why in issue, (p, issue)
    assert dc.check_probabilities({"correct": 0.98, "wrong": 0.0}, LABELS)[0] is not None    # within 0.03
    b = dc.extract_billing(ok_response(drop=("cost", "provider", "id")))
    assert b["cost"] is None and b["provider"] is None and b["response_id"] is None and b["input_tokens"] == 400
    assert dc.extract_billing({"usage": {"cost": True}})["cost"] is None
    assert dc.extract_billing("garbage") == dict.fromkeys(b, None)


def test_unknown_or_zero_price_rejected(tmp):
    for prices, model in [({}, "fake/unknown"), ({"z": 0.0}, "z"), ({"z": {"prompt": "0", "completion": "0"}}, "z"),
                          ({"z": {"prompt": "-1"}}, "z"), ({"z": {"prompt": None}}, "z"),
                          ({"z": {"prompt": "1e-7", "request": "abc"}}, "z"), ({"z": {"completion": "1e-7"}}, "z")]:
        raises(dc.PriceError, dc.model_price, prices, model)
    assert dc.model_price({"z": {"prompt": "0", "request": "0.001"}}, "z")["request"] == 0.001   # per-request price
    fake = ok_fake()
    raises(dc.PriceError, run, tmp, fake, models=["fake/model-a", "fake/unknown"], dry=False)
    raises(dc.PriceError, run, tmp, fake, prices={"fake/model-a": 0.0})
    assert not fake.calls and not list(Path(tmp).iterdir()), "nothing may be written before prices are valid"


def test_cost_model_and_calibration(tmp):
    cm = dc.CostModel(chars_per_token=4.0, overhead_tokens=100, margin=2.0, max_output_tokens=10, web_searches=2)
    p = {"model": "m", "state": "x" * 393, "questions": {}}
    chars = len(dc.canonical_body(p))
    price = {"prompt": 1e-7, "completion": 1e-6, "request": 0.001, "web_search": 0.01, "input_cache_write": 2e-7}
    want = (chars / 4.0 + 100) * 2.0 * 2e-7 + 10 * 2.0 * 1e-6 + 0.001 + 2 * 0.01
    assert abs(cm.reserve_amount(p, price) - want) < 1e-15
    jp = Path(tmp) / "x.journal.jsonl"
    with open(jp, "w") as f:
        for i in range(1, 101):        # ratios 2.01 .. 3.00
            f.write(json.dumps({"rec": "attempt", "payload_chars": 200 + i, "input_tokens": 100}) + "\n")
        f.write(json.dumps({"rec": "attempt", "payload_chars": 500, "input_tokens": None}) + "\n")
    assert abs(dc.calibrate_chars_per_token([jp], percentile=5) - 2.05) < 1e-12
    raises(ValueError, dc.calibrate_chars_per_token, [jp], min_records=500)


def test_check_key_refusals(tmp):
    for kw, msg in [({"limit": None}, "no server-side"), ({"limit": 100.0}, "above"),
                    ({"limit": 40.0, "limit_reset": "monthly"}, "resets")]:
        fake = Fake(lambda p, n: ok_response(), **kw).install()
        e = raises(dc.StopRun, dc.check_key, TEST_KEY, 40.0)
        assert msg in str(e), e
        e = raises(dc.StopRun, run, tmp, fake, n=3)        # a paid phase refuses before sending or writing
        assert not fake.calls and not list(Path(tmp).iterdir())
    fake = Fake(lambda p, n: ok_response(), limit=40.0, limit_reset="monthly").install()
    assert dc.check_key(TEST_KEY, 40.0, allow_limit_reset=True)["limit"] == 40.0
    fake = Fake(lambda p, n: ok_response(), limit=25.0).install()
    s = dc.check_key(TEST_KEY, max_limit=40.0)
    assert s["limit"] == 25.0 and "label" not in s

    def unauthorized(url, key, timeout=30):
        raise http_error(401)
    dc.get_json = unauthorized
    assert "HTTP 401" in str(raises(dc.StopRun, dc.check_key, TEST_KEY))


# --------------------------------------------------------------------------- phase tests

def test_happy_path(tmp):
    fake = ok_fake()
    s = run(tmp, fake, n=10, runs=2, models=list(PRICES))
    assert s["complete"] and s["planned"] == 40 and s["by_status"] == {"ok": 40} and len(fake.calls) == 40
    assert abs(s["spend_phase"] - 40 * COST) < 1e-12 and s["spend_reserved_kept"] == 0
    assert abs(s["server_usage_delta"] - 40 * COST) < 1e-12 and abs(s["server_minus_journal"]) < 1e-12
    assert not s["drift"] and fake.key_calls == 2
    lines = journal(tmp).read_text(encoding="utf8").splitlines()
    assert len(lines) == 80                                     # one reserve + one outcome per attempt
    o = outcomes(tmp)
    assert all(r["raw"]["answers"]["link"]["choice"] == "correct" and r["probs_valid"] for r in o)
    assert {r["model_snapshot"] for r in o} == {"fake/model-a-2026", "fake/model-b-2026"}
    with open(Path(tmp) / "t.results.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40 and {r["status"] for r in rows} == {"ok"}
    assert json.loads(rows[0]["probabilities"])["correct"] == 0.9
    man = json.loads((Path(tmp) / "t.manifest.json").read_text(encoding="utf8"))
    assert man["n_keys"] == 40 and len({(k["model"], k["item"], k["run"]) for k in man["keys"]}) == 40


def test_resume_no_double_pay(tmp):
    run(tmp, ok_fake(), n=10, runs=2)
    before = journal(tmp).read_bytes()
    fake = ok_fake()
    s = run(tmp, fake, n=10, runs=2)
    assert not fake.calls, "resume must not pay twice"
    assert journal(tmp).read_bytes() == before and s["complete"] and abs(s["spend_phase"] - 20 * COST) < 1e-12


def test_dry_run_sends_and_writes_nothing(tmp):
    fake = ok_fake()
    s = run(tmp, fake, n=5, dry=True)
    assert s["dry_run"] and s["requests"] == 5 and s["manifest"] == "new"
    assert not fake.calls and fake.key_calls == 0 and not list(Path(tmp).iterdir())


def test_changed_payload_fails(tmp):
    run(tmp, ok_fake(), n=5)

    def changed(m, it, r):
        return payload(m, {**it, "title": it["title"] + "!"}, r)
    for kw in [{}, {"extend": True}, {"dry": True}]:
        fake = ok_fake()
        e = raises(dc.IntegrityError, run, tmp, fake, n=5, build=changed, **kw)
        assert "hash changed" in str(e) and not fake.calls
    # a journal record whose hash differs from the manifest is also caught
    lines = journal(tmp).read_text(encoding="utf8").splitlines()
    rec = json.loads(lines[-1])
    rec["payload_sha256"] = "0" * 64
    lines[-1] = json.dumps(rec)
    journal(tmp).write_text("\n".join(lines) + "\n", encoding="utf8")
    raises(dc.IntegrityError, dc.reconcile, tmp, "t")


def test_extend_only_adds(tmp):
    run(tmp, ok_fake(), n=5)
    e = raises(dc.IntegrityError, run, tmp, ok_fake(), n=8)
    assert "extend=True" in str(e)
    fake = ok_fake()
    s = run(tmp, fake, n=8, extend=True)
    assert len(fake.calls) == 3 and s["complete"] and s["planned"] == 8
    man = json.loads((Path(tmp) / "t.manifest.json").read_text(encoding="utf8"))
    assert man["n_keys"] == 8 and man["previous_manifest_sha256"]
    raises(dc.IntegrityError, run, tmp, ok_fake(), n=4, extend=True)     # removing keys is never allowed


def test_duplicate_terminal_fails(tmp):
    run(tmp, ok_fake(), n=3)
    last = journal(tmp).read_text(encoding="utf8").splitlines()[-1]
    assert json.loads(last)["status"] == "ok"
    with open(journal(tmp), "a", encoding="utf8") as f:
        f.write(last + "\n")
    assert "DUPLICATE" in str(raises(dc.IntegrityError, dc.reconcile, tmp, "t"))
    # also a second terminal record for the same key with its own (valid) attempt pair
    lines = journal(tmp).read_text(encoding="utf8").splitlines()[:-1]
    res, out = json.loads(lines[-2]), json.loads(lines[-1])
    res.update(attempt_id="x" * 32, attempt=2)
    out.update(attempt_id="x" * 32, attempt=2, status="refusal")
    journal(tmp).write_text("\n".join(lines + [json.dumps(res), json.dumps(out)]) + "\n", encoding="utf8")
    e = raises(dc.IntegrityError, dc.reconcile, tmp, "t")
    assert "terminal" in str(e), e
    fake = ok_fake()
    raises(dc.IntegrityError, run, tmp, fake, n=3)
    assert not fake.calls


def test_corrupt_middle_line_fails(tmp):
    run(tmp, ok_fake(), n=3)
    lines = journal(tmp).read_text(encoding="utf8").splitlines()
    lines.insert(2, '{"rec": "attempt", "phase": "t", "mod')
    journal(tmp).write_text("\n".join(lines) + "\n", encoding="utf8")
    assert "corrupt line 3" in str(raises(dc.IntegrityError, dc.reconcile, tmp, "t"))
    raises(dc.IntegrityError, run, tmp, ok_fake(), n=3)


def test_crash_truncated_last_line_then_resume(tmp):
    run(tmp, ok_fake(), n=5, workers=1)
    data = journal(tmp).read_bytes()
    start = data.rstrip(b"\n").rfind(b"\n") + 1
    last = json.loads(data[start:])
    assert last["rec"] == "attempt" and last["status"] == "ok"
    journal(tmp).write_bytes(data[:start + (len(data) - start) // 2])           # crash mid-write of the outcome
    s = dc.reconcile(tmp, "t", write=False)                                     # read-only: reported, not fixed
    assert not s["complete"] and s["n_incomplete"] == 1 and "no outcome recorded" in s["incomplete"][0]["reason"]
    res = last["reserved"]
    assert abs(s["spend_phase"] - (4 * COST + res)) < 1e-12, "crashed attempt must count at its reservation"
    fake = ok_fake()
    s = run(tmp, fake, n=5)
    assert len(fake.calls) == 1 and fake.calls[0]["state"]["paper_title"] and s["complete"]
    assert len(list(Path(tmp).glob("t.journal.jsonl.truncated-*.bin"))) == 1
    assert dc.JournalState(journal(tmp), "t").tail is None
    assert abs(s["spend_phase"] - (5 * COST + res)) < 1e-12
    retried = [r for r in outcomes(tmp) if (r["item"], r["run"]) == (last["item"], last["run"])]
    assert len(retried) == 1 and retried[0]["attempt"] == 2
    # a last line that only lacks its newline is a complete record: kept, file repaired, nothing resent
    journal(tmp).write_bytes(journal(tmp).read_bytes().rstrip(b"\n"))
    fake = ok_fake()
    s = run(tmp, fake, n=5)
    assert not fake.calls and s["complete"] and journal(tmp).read_bytes().endswith(b"}\n")


def test_429_retry_after_then_success(tmp):
    SLEEPS.clear()

    def flaky(p, n):
        if n % 2:
            raise http_error(429, {"Retry-After": "7"})
        return ok_response()
    s = run(tmp, Fake(flaky), n=3, workers=1)
    assert s["complete"] and s["by_status"] == {"ok": 3} and SLEEPS == [7.0, 7.0, 7.0]
    o = outcomes(tmp)
    assert [r["status"] for r in o] == ["retryable_error", "ok"] * 3 and o[0]["http_status"] == 429
    res = reservation()
    assert abs(s["spend_reserved_kept"] - 3 * res) < 1e-12 and abs(s["spend_proven"] - 3 * COST) < 1e-12


def test_retries_exhausted_then_resume(tmp):
    SLEEPS.clear()

    def down(p, n):
        raise http_error(503)
    s = run(tmp, Fake(down), n=2, workers=1)
    assert not s["complete"] and s["n_incomplete"] == 2 and s["terminal"] == 0
    assert all("retryable_error after 5 attempt" in i["reason"] for i in s["incomplete"])
    assert len(SLEEPS) == 8 and all(2 <= x <= 61 for x in SLEEPS)     # 4 back-offs per key, exponential
    assert SLEEPS[0] < SLEEPS[3]
    with open(Path(tmp) / "t.results.csv", encoding="utf8") as f:
        assert [r["status"] for r in csv.DictReader(f)] == ["INCOMPLETE", "INCOMPLETE"]
    fake = ok_fake()
    s = run(tmp, fake, n=2)
    assert len(fake.calls) == 2 and s["complete"]
    assert sorted(r["attempt"] for r in outcomes(tmp) if r["status"] == "ok") == [6, 6]


def test_transport_timeout_then_success(tmp):
    def slow(p, n):
        if n == 1:
            raise socket.timeout("timed out")
        if n == 2:
            raise urllib.error.URLError("connection reset")
        return ok_response()
    s = run(tmp, Fake(slow), n=1)
    o = outcomes(tmp)
    assert s["complete"] and [r["status"] for r in o] == ["retryable_error", "retryable_error", "ok"]
    assert o[0]["http_status"] is None and "timeout" in o[0]["error"]


def test_400_and_413_final(tmp):
    for code in (400, 413):
        d = Path(tmp) / str(code)
        fake = Fake(lambda p, n, c=code: (_ for _ in ()).throw(http_error(c)))
        s = run(d, fake, n=4)
        assert s["complete"] and s["by_status"] == {"error_final": 4} and len(fake.calls) == 4
        o = outcomes(d)
        assert all(r["http_status"] == code and r["raw_text"] and r["cost"] is None for r in o)


def test_404_stops_only_that_model(tmp):
    def h(p, n):
        if p["model"] == "fake/model-a":
            raise http_error(404)
        return ok_response(model="fake/model-b-2026")
    fake = Fake(h)
    s = run(tmp, fake, n=10, models=list(PRICES))
    a, b = s["per_model"]["fake/model-a"], s["per_model"]["fake/model-b"]
    assert b["ok"] == 10 and a["ok"] == 0 and a["error_final"] >= 1
    assert a["error_final"] + a["stopped_model"] == 10 and a["stopped_model"] >= 7
    assert sum(1 for p in fake.calls if p["model"] == "fake/model-a") == a["error_final"]
    assert s["complete"] and any("HTTP 404" in w for w in s["warnings"]) and "fake/model-a" in s["stopped_models"]


def test_401_402_403_stop_run(tmp):
    for code in (401, 402, 403):
        d = Path(tmp) / str(code)
        fake = Fake(lambda p, n, c=code: (_ for _ in ()).throw(http_error(c)))
        e = raises(dc.StopRun, run, d, fake, n=20)
        assert f"HTTP {code}" in str(e) and len(fake.calls) <= 3
        s = e.summary
        assert not s["complete"] and s["n_incomplete"] == 20 and s["terminal"] == 0
        assert any("never attempted (run stopped" in i["reason"] for i in s["incomplete"])
        assert any(i["reason"].startswith("run_stopped") for i in s["incomplete"])
        fake = ok_fake()                                       # resume after fixing the key / credit
        assert run(d, fake, n=20)["complete"] and len(fake.calls) == 20


def test_malformed_response_kept(tmp):
    s = run(tmp, Fake(lambda p, n: "<html>502 Bad Gateway</html>"), n=2)
    o = outcomes(tmp)
    assert s["by_status"] == {"error_final": 2} and s["complete"]
    assert all(r["raw_text"] == "<html>502 Bad Gateway</html>" and r["raw"] is None and "not JSON" in r["error"]
               for r in o)
    assert abs(s["spend_reserved_kept"] - 2 * reservation()) < 1e-12
    d = Path(tmp) / "b"
    s = run(d, Fake(lambda p, n: ok_response(choice="maybe")), n=2)
    o = outcomes(d)
    assert s["by_status"] == {"error_final": 2} and all(r["raw"]["answers"]["link"]["choice"] == "maybe" for r in o)
    assert abs(s["spend_proven"] - 2 * COST) < 1e-12 and s["spend_reserved_kept"] == 0   # cost proven anyway


def test_missing_cost_ok_with_reservation_kept(tmp):
    s = run(tmp, Fake(lambda p, n: ok_response(drop=("cost",))), n=3)
    o = outcomes(tmp)
    res = reservation()
    assert s["complete"] and s["by_status"] == {"ok": 3}
    assert all(r["cost"] is None and abs(r["cost_estimated"] - res) < 1e-15 and r["label"] == "correct" for r in o)
    assert abs(s["spend_phase"] - 3 * res) < 1e-12 and any("usage.cost" in w for w in s["warnings"])


def test_missing_or_invalid_probabilities(tmp):
    s = run(tmp, Fake(lambda p, n: ok_response(probs=None if n % 2 else {"correct": 0.5})), n=4, workers=1)
    o = outcomes(tmp)
    assert s["by_status"] == {"ok": 4} and all(r["probabilities"] is None and r["probs_valid"] is False for r in o)
    assert sorted(r["probs_issue"][:6] for r in o) == ["absent", "absent", "sum is", "sum is"]
    assert any("probabilities" in w for w in s["warnings"])
    d = Path(tmp) / "b"
    run(d, Fake(lambda p, n: ok_response(probs={"correct": 0.6, "wrong": 0.4}, drop=("provider", "id"))), n=1)
    r = outcomes(d)[0]
    assert r["probabilities"] == {"correct": 0.6, "wrong": 0.4}, "missing labels must not be filled with 0"
    assert r["provider"] is None and r["response_id"] is None


def test_budget_cap_with_concurrent_workers(tmp):
    """The plan fits under the cap, but retries (each reserving again, unknown cost kept) and answers without
    cost use it up mid-run. With 8 workers in flight the journal spend must still never exceed the cap."""
    res = max(reservation(it=it) for it in items(60))

    def h(p, n):
        time.sleep(0.002)
        if n % 3:
            raise http_error(503)
        return ok_response(drop=("cost",)) if n % 2 else ok_response(cost=res / 2)
    fake = Fake(h)
    cap = 70.5 * res
    e = raises(dc.BudgetExceeded, run, tmp, fake, n=60, phase_cap=cap, workers=8)
    s = e.summary
    assert s["spend_phase"] <= cap + 1e-15, f"overspent: {s['spend_phase']} > {cap}"
    assert s["spend_phase"] > cap - 2 * res, "the cap should have been used up"
    assert not s["complete"] and s["n_incomplete"] > 0 and s["attempts"] == len(fake.calls) >= 70
    assert any("cap reached" in i["reason"] for i in s["incomplete"])
    j = dc.JournalState(journal(tmp), "t")
    assert abs(j.spend - s["spend_phase"]) < 1e-15


def test_per_model_cost_model(tmp):
    prices = {**PRICES, "fake/search": {"prompt": "0.0000001", "completion": "0", "web_search": "0.014"}}
    fake = ok_fake()
    s = run(tmp, fake, n=10, models=["fake/model-a", "fake/search"], prices=prices, dry=True, phase_cap=1.0)
    assert s["estimate"] > 10 * 0.014                                  # default reserves one web search
    s = run(tmp, fake, n=10, models=["fake/model-a", "fake/search"], prices=prices, dry=True,
            cost_model={"fake/model-a": dc.CostModel(), "fake/search": dc.CostModel(web_searches=0)})
    assert s["estimate"] < 0.01
    raises(ValueError, run, tmp, fake, n=1, models=["fake/model-a", "fake/search"], prices=prices, dry=True,
           cost_model={"fake/model-a": dc.CostModel()})
    assert not fake.calls


def test_plan_refused(tmp):
    fake = ok_fake()
    raises(dc.BudgetExceeded, run, tmp, fake, n=10, phase_cap=1e-9, dry=True)
    raises(dc.BudgetExceeded, run, tmp, fake, n=10, global_cap=1e-9)
    assert not fake.calls


def test_underestimate_stops(tmp):
    fake = Fake(lambda p, n: ok_response(cost=1.0))
    e = raises(dc.StopRun, run, tmp, fake, n=10, workers=1)
    assert "recalibrate" in str(e) and len(fake.calls) == 1 and e.summary["by_status"] == {"ok": 1}


def test_drift_warning(tmp):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s = run(tmp, Fake(lambda p, n: ok_response(model=f"fake/model-a-{2026 + n % 2}",
                                                   provider="P1" if n < 3 else "P2")), n=6)
    d = s["drift"]["fake/model-a"]
    assert set(d["snapshots"]) == {"fake/model-a-2026", "fake/model-a-2027"} and set(d["providers"]) == {"P1", "P2"}
    assert "DRIFT" in out.getvalue()


def test_provider_prefs_in_request(tmp):
    prefs = {"fake/model-a": {"allow_fallbacks": False}}
    fake = ok_fake()
    s = run(tmp, fake, n=3, models=list(PRICES), provider_prefs=prefs)
    assert s["complete"]
    assert all(p.get("provider") == prefs[p["model"]] if p["model"] in prefs else "provider" not in p
               for p in fake.calls)
    assert {r["provider"] for r in outcomes(tmp)} == {"Fake"}

    def conflicting(m, it, r):
        return {**payload(m, it, r), "provider": {"allow_fallbacks": True}}
    raises(ValueError, run, Path(tmp) / "c", ok_fake(), n=1, build=conflicting, provider_prefs=prefs)


def test_key_never_written_or_printed(tmp):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run(tmp, ok_fake(), n=3)
        raises(dc.StopRun, run, Path(tmp) / "x", Fake(lambda p, n: (_ for _ in ()).throw(http_error(401))), n=3)
    assert TEST_KEY not in out.getvalue()
    for f in Path(tmp).rglob("*"):
        if f.is_file():
            assert TEST_KEY.encode() not in f.read_bytes(), f


TESTS = [test_option_order_and_provider, test_validate_answer_and_billing, test_unknown_or_zero_price_rejected,
         test_cost_model_and_calibration, test_check_key_refusals, test_happy_path, test_resume_no_double_pay,
         test_dry_run_sends_and_writes_nothing, test_changed_payload_fails, test_extend_only_adds,
         test_duplicate_terminal_fails, test_corrupt_middle_line_fails, test_crash_truncated_last_line_then_resume,
         test_429_retry_after_then_success, test_retries_exhausted_then_resume, test_transport_timeout_then_success,
         test_400_and_413_final, test_404_stops_only_that_model, test_401_402_403_stop_run,
         test_malformed_response_kept, test_missing_cost_ok_with_reservation_kept,
         test_missing_or_invalid_probabilities, test_budget_cap_with_concurrent_workers, test_plan_refused,
         test_per_model_cost_model, test_underestimate_stops, test_drift_warning, test_provider_prefs_in_request,
         test_key_never_written_or_printed]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        d = tempfile.mkdtemp()
        log = io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                t(d)
            print("PASS", t.__name__)
        except Exception:
            failed += 1
            print("FAIL", t.__name__)
            print(log.getvalue())
            traceback.print_exc()
        finally:
            shutil.rmtree(d, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} tests passed")
    sys.exit(1 if failed else 0)
