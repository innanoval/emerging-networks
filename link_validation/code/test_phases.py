"""Offline end-to-end tests of phases.py on a tiny synthetic study in a temporary directory: no network, no paid
call, no project file touched. Run: python test_phases.py        (exit code 1 if any test fails)"""
import contextlib
import csv
import hashlib
import io
import json
import shutil
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="A NumPy version")

import pandas as pd
from openpyxl import load_workbook

import config as C
import decisions_client as dc
import phases as P
import sheets


def _no_network(*a, **k):
    raise AssertionError("a test tried to use the network or send a request")


dc.urllib.request.urlopen = _no_network
dc.post = _no_network
dc.get_json = _no_network

WIKI = "http://en.wikipedia.org/wiki/"
GOOD = ["typesafe/jev-1.14", "openai/gpt-6-luna-decisions", "perplexity/pplx-decider-v1.2"]
BAD = "google/gemini-decision-1"
MODELS = GOOD + [BAD]
ERR = {m: 0.05 for m in GOOD} | {BAD: 0.35}
N_BOOT = 30


def h(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 2 ** 32


def other(label):
    return {"correct": "wrong", "wrong": "correct", "cannot_tell": "correct"}[label]


def truth(item):
    u = h("truth", item)
    if item.endswith("|" + WIKI + "A0"):           # a bad AI concept: mostly wrong links
        return "wrong" if u < 0.7 else "correct"
    return "wrong" if u < 0.33 else "cannot_tell" if u < 0.40 else "correct"


def model_out(m, item, run):
    u = h("status", m, item)
    if u < 0.01:
        return "refusal"
    if u < 0.02:
        return "error"
    t = truth(item)
    if t == "cannot_tell":
        out = "cannot_tell" if h("ct", m, item) < 0.5 else ("correct" if h("ct2", m, item) < 0.5 else "wrong")
    else:
        out = other(t) if h("flip", m, item) < ERR[m] else t
    if run > 0 and h("run", m, item, run) < (0.02 if run == 1 else 0.05):
        out = other(out)
    return out


def state(item):
    doc, concept = item.split("|", 1)
    return {"paper_title": f"Title of {doc}", "paper_abstract": f"Abstract of {doc}" if h("abs", doc) < 0.7
            else "(no abstract)", "concept": concept.rsplit("/", 1)[-1], "concept_label": "", "concept_aliases": "",
            "concept_description": "d", "concept_wikipedia_url": concept}


# --------------------------------------------------------------------------- synthetic world
def setup(tmp):
    tmp = Path(tmp)
    for name in ("FRAMES", "SAMPLES", "REFERENCE_LABELS", "RUNS", "RESULTS", "CACHE"):
        setattr(C, name, tmp / name.lower())
        getattr(C, name).mkdir(parents=True, exist_ok=True)
    C.ROOT = tmp
    C.EDGES = tmp / "edges.parquet"
    rows = []
    for i in range(400):
        links = {f"O{i % 6}"}
        if i % 2 == 0:
            links.add(f"A{(i // 2) % 5}")
        if i % 3 == 0:
            links.add(f"O{(i // 3) % 6}")
        if i in (5, 11, 17):
            links.add("A5")
        rows += [{"doc": f"W{1000 + i}", "concept": WIKI + c, "weight": 1.0} for c in sorted(links)]
    edges = pd.DataFrame(rows)
    edges.to_parquet(C.EDGES, index=False)
    cnt = edges["concept"].value_counts()
    ai = pd.DataFrame({"concept": [WIKI + f"A{k}" for k in range(7)], "name": [f"A{k}" for k in range(7)]})
    ai["n_links"] = ai["concept"].map(cnt).fillna(0).astype(int)        # A6: zero-link alias
    ai["qid"] = [f"Q{k}" for k in range(7)]
    ai.to_parquet(C.FRAMES / "ai_frame.parquet", index=False)
    e = edges.assign(k=[h("remap", d, c) for d, c in zip(edges["doc"], edges["concept"])]).sort_values("k").head(150)
    remap = e[["doc", "concept"]].assign(created_by_remap=[True] * 100 + [False] * 50)
    remap.to_parquet(C.FRAMES / "remap_surviving.parquet", index=False)
    prices = {m: {"prompt": 4e-8, "completion": 0.0, "request": 0.0} for m in C.CANDIDATES}
    (C.CACHE / "decision_prices.json").write_text(json.dumps(prices))
    return edges, ai, remap


def make_s0(edges):
    e = edges.assign(k=[h("s0", d, c) for d, c in zip(edges["doc"], edges["concept"])]).sort_values("k").head(130)
    strata = ["R0"] * 70 + ["H1"] * 15 + ["H2a"] * 10 + ["H2b"] * 10 + ["H3"] * 10 + ["H4"] * 15
    s0 = e[["doc", "concept"]].reset_index(drop=True).assign(stratum=strata, incl_prob=0.1)
    s0["item"] = s0["doc"] + "|" + s0["concept"]
    s0["no_input"] = [i in (3, 90) for i in range(len(s0))]
    s0["state"] = [None if ni else json.dumps(state(i)) for i, ni in zip(s0["item"], s0["no_input"])]
    s0["has_abstract"] = [st is not None and "(no abstract)" not in st for st in s0["state"]]
    s0.to_parquet(C.SAMPLES / "S0.parquet", index=False)
    return s0


def result_row(phase, m, item, run, out, invalid_probs=False):
    st_ = {"refusal": "refusal", "error": "error_final"}.get(out, "ok")
    r = {k: "" for k in dc.CSV_FIELDS}
    r.update(phase=phase, model=m, item=item, run=run, status=st_, attempts=1, payload_sha256="x" * 64,
             model_snapshot=m + "-2026", provider="Fake", input_tokens=400, output_tokens=5, cost=0.00002)
    if st_ == "ok":
        r["label"] = out
        if invalid_probs:
            r["probs_valid"], r["probs_issue"] = False, "absent"
        else:
            pw = 0.85 if out == "wrong" else 0.1
            r["probabilities"] = json.dumps({"correct": round(0.95 - pw, 4), "wrong": pw, "cannot_tell": 0.05})
            r["probs_valid"] = True
    elif st_ == "error_final":
        r["error"] = "HTTP 400"
    return r


def write_results(phase, rows):
    with open(C.RUNS / f"{phase}.results.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=dc.CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fill_sheet(set_name, annotator, label_fn):
    x = C.REFERENCE_LABELS / f"{set_name}_{annotator}.xlsx"
    key = pd.read_csv(C.REFERENCE_LABELS / "_keys" / f"{set_name}_{annotator}_key.csv")
    wb = load_workbook(x)
    ws = wb.active
    for row, item in zip(key["row"], key["item"]):
        lab = label_fn(item)
        ws.cell(row + 1, 9).value = lab
        ws.cell(row + 1, 10).value = "phrase" if lab == "correct" else None
    wb.save(x)
    return x


def boris(item):
    t = truth(item)
    return t if h("boris", item) >= 0.1 else {"correct": "wrong", "wrong": "cannot_tell", "cannot_tell": "correct"}[t]


def reference_s0(s0):
    send = s0[s0["state"].notna()]
    for a in ("anna", "boris"):
        sheets.export(send[["item", "state"]], "S0", a, C.REFERENCE_LABELS, C.SEED)
    fill_sheet("S0", "anna", truth)
    fill_sheet("S0", "boris", boris)


def selection_results(s0):
    send = s0[s0["state"].notna()]
    rows = [result_row("selection", m, i, r, model_out(m, i, r), invalid_probs=h("pv", m, i) < 0.05)
            for m in MODELS for i in send["item"] for r in (0, 1, 2)]
    write_results("selection", rows)
    return rows


def raises(fn, *a, match=None, exc=(P.PipelineError, ValueError), **k):
    try:
        fn(*a, **k)
    except exc as e:
        if match is not None and match not in str(e):
            raise AssertionError(f"raised, but message lacks {match!r}: {e}")
        return e
    raise AssertionError(f"{fn.__name__} did not fail")


class Backup:
    """Restore a file after a tampering check."""

    def __init__(self, path):
        self.path, self.copy = Path(path), Path(str(path) + ".bak")

    def __enter__(self):
        shutil.copy(self.path, self.copy)
        return self.path

    def __exit__(self, *exc):
        shutil.move(str(self.copy), str(self.path))


def delete_sheet_row(x, row=5):
    wb = load_workbook(x)
    wb.active.delete_rows(row)
    wb.save(x)


def duplicate_sheet_row(x, row=5):
    wb = load_workbook(x)
    ws = wb.active
    ws.append([c.value for c in ws[row]])
    wb.save(x)


# --------------------------------------------------------------------------- tests
def test_agreement_numbers(tmp):
    a = ["correct"] * 6 + ["wrong"] * 4
    b = ["correct"] * 5 + ["wrong"] * 5
    ag = P.agreement(a, b)
    assert ag["n"] == 10 and abs(ag["raw"] - 0.9) < 1e-12
    pe = 0.6 * 0.5 + 0.4 * 0.5
    assert abs(ag["kappa"] - (0.9 - pe) / (1 - pe)) < 1e-12
    assert abs(ag["class_specific"]["correct"] - 10 / 11) < 1e-12
    assert abs(ag["class_specific"]["wrong"] - 8 / 9) < 1e-12
    raises(P.agreement, ["correct"], ["maybe"])


def test_draw_s1_sampling_and_memberships(tmp):
    edges, ai, remap = setup(tmp)
    s0 = make_s0(edges)
    out, design = P.draw_s1_links(C.EDGES, s0["item"], ai, remap, n_r1=200, n_a1=10, n_m1=60)
    assert out["item"].is_unique
    s0i = set(s0["item"])
    r1 = out[out["in_R1"]]
    assert len(r1) == 200 and not r1["item"].isin(s0i).any()
    # R1 equals the Python hash-order SRS of the non-S0 links (DuckDB and Python agree)
    e = edges.assign(item=edges["doc"] + "|" + edges["concept"])
    e = e[~e["item"].isin(s0i)]
    want = sorted(e["item"], key=lambda i: P.rkey("R1", *i.split("|", 1)))[:200]
    assert set(r1["item"]) == set(want)
    alls = edges["doc"] + "|" + edges["concept"]
    first = sorted(alls, key=lambda i: P.rkey("R1", *i.split("|", 1)))[:200]
    assert set(design["R1"]["s0_links_displaced"]) == set(first) & s0i
    assert abs(r1["p_R1"].iloc[0] - 200 / (len(edges) - len(s0))) < 1e-15
    # A1: min(10, n) per AI concept with links, probability min(10, n) / n; zero-link alias not sampled
    a1 = out[out["in_A1"]]
    nl = dict(zip(ai["concept"], ai["n_links"]))
    for c, g in a1.groupby("concept"):
        assert len(g) == min(10, nl[c]) and abs(g["p_A1"].iloc[0] - min(10, nl[c]) / nl[c]) < 1e-15
    assert set(a1["concept"]) == set(ai.loc[ai["n_links"] > 0, "concept"])
    assert design["A1"]["zero_link_concepts_not_sampled"] == [WIKI + "A6"]
    assert len(a1[a1["concept"] == WIKI + "A5"]) == 3
    # M1 within the remap-created frame
    m1 = out[out["in_M1"]]
    created = set(remap.loc[remap["created_by_remap"], "doc"] + "|" + remap.loc[remap["created_by_remap"], "concept"])
    assert len(m1) == 60 and set(m1["item"]) <= created and abs(m1["p_M1"].iloc[0] - 60 / 100) < 1e-15
    # overlaps: one row, several memberships, each with its own probability; nothing removed
    both = out[out["in_R1"] & out["in_A1"]]
    assert len(both) > 0 and both["p_R1"].notna().all() and both["p_A1"].notna().all()
    assert (both["domains"].str.contains("R1") & both["domains"].str.contains("A1")).all()
    assert sum(design[d]["n"] for d in P.DOMAINS) == len(out) + sum(
        int((out[f"in_{a}"] & out[f"in_{b}"]).sum()) for a, b in (("R1", "A1"), ("R1", "M1"), ("A1", "M1"))) - int(
        (out["in_R1"] & out["in_A1"] & out["in_M1"]).sum())
    assert (out[~out["in_R1"]]["p_R1"].isna()).all()
    # reproducible
    out2, _ = P.draw_s1_links(C.EDGES, s0["item"], ai, remap, n_r1=200, n_a1=10, n_m1=60)
    pd.testing.assert_frame_equal(out, out2)
    # frame inconsistencies fail loudly
    bad_ai = ai.copy()
    bad_ai.loc[0, "n_links"] += 1
    raises(P.draw_s1_links, C.EDGES, s0["item"], bad_ai, remap, n_r1=20, n_a1=5, n_m1=5, match="AI frame link counts")
    bad_remap = pd.concat([remap, pd.DataFrame([{"doc": "W9", "concept": WIKI + "X", "created_by_remap": True}])])
    raises(P.draw_s1_links, C.EDGES, s0["item"], ai, bad_remap, n_r1=20, n_a1=5, n_m1=5, match="not in the edges")
    raises(P.draw_s1_links, C.EDGES, list(s0["item"]) + ["W1|nope"], ai, remap, n_r1=20, n_a1=5, n_m1=5,
           match="S0 links are not in the edges")


def build_s1(edges, ai, remap, s0):
    out, design = P.draw_s1_links(C.EDGES, s0["item"], ai, remap, n_r1=200, n_a1=10, n_m1=60)
    out["no_input"] = [h("noinput", i) < 0.04 for i in out["item"]]
    out["state"] = [None if ni else json.dumps(state(i)) for i, ni in zip(out["item"], out["no_input"])]
    out["has_abstract"] = [s is not None and "(no abstract)" not in s for s in out["state"]]
    out["has_title"] = ~out["no_input"]
    P.save_s1(out, design)
    return out


def main_results(s1, panel, with_errors=True):
    send = s1[s1["state"].notna()]["item"]
    rows = []
    for m in panel:
        for i in send:
            o = model_out(m, i, 0)
            if not with_errors and o == "error":
                o = "refusal"
            rows.append(result_row("main", m, i, 0, o))
    write_results("main", rows)
    err_items = sorted({r["item"] for r in rows if r["status"] == "error_final"})
    return rows, err_items


def test_end_to_end(tmp):
    edges, ai, remap = setup(tmp)
    s0 = make_s0(edges)
    reference_s0(s0)
    sel_rows = selection_results(s0)

    # ---- reference_labels: tampered sheets fail, adjudication sheet, then the final labels
    with Backup(C.REFERENCE_LABELS / "S0_boris.xlsx") as x:
        delete_sheet_row(x)
        raises(P.reference_labels, "S0", ["anna", "boris"], "cara", match="deleted")
    with Backup(C.REFERENCE_LABELS / "S0_boris.xlsx") as x:
        duplicate_sheet_row(x)
        raises(P.reference_labels, "S0", ["anna", "boris"], "cara", match="duplicate")
    assert P.reference_labels("S0", ["anna", "boris"], None) is None                 # disagreements, no adjudicator yet
    assert P.reference_labels("S0", ["anna", "boris"], "cara") is None               # writes the adjudication sheet
    adj = C.REFERENCE_LABELS / "S0adj_cara.xlsx"
    hdr = [c.value for c in load_workbook(adj).active[1]]
    assert hdr[len(sheets.COLS):] == P.ADJ_EXTRA, hdr
    raises(P.reference_labels, "S0", ["anna", "boris"], "cara", match="without an answer")      # not filled yet
    fill_sheet("S0adj", "cara", truth)
    fin = P.reference_labels("S0", ["anna", "boris"], "cara")
    assert len(fin) == len(s0) and fin["item"].is_unique
    ok = fin[fin["final_label"] != "no_input"]
    assert (ok["final_label"] == ok["item"].map(truth)).all()
    assert (fin["final_label"] == "no_input").sum() == 2
    assert int(fin["adjudicated"].sum()) == sum(truth(i) != boris(i) for i in ok["item"])
    assert (C.REFERENCE_LABELS / "S0_agreement.md").exists()

    # ---- select: missing / duplicate / incomplete outcomes fail; then the panel
    sel = C.RUNS / "selection.results.csv"
    write_results("selection", sel_rows[:-1])
    raises(P.select, n_boot=N_BOOT, match="missing model outcome")
    write_results("selection", sel_rows + [sel_rows[7]])
    raises(P.select, n_boot=N_BOOT, match="share a (model, item, run) key")
    write_results("selection", sel_rows[:5] + [{**sel_rows[5], "status": "INCOMPLETE", "label": ""}] + sel_rows[6:])
    raises(P.select, n_boot=N_BOOT, match="INCOMPLETE")
    write_results("selection", sel_rows)
    r = P.select(n_boot=N_BOOT)
    assert r["size_ok"]
    fr = json.loads((C.RUNS / "panel_frozen.json").read_text())
    assert sorted(fr["models"]) == sorted(GOOD), fr["models"]
    assert fr["prompt_sha256"] == C.prompt_sha256() and fr["provider_prefs"] == C.PROVIDER_PREFS
    assert set(fr["snapshots_seen_in_selection"]) == set(GOOD)
    g = r["panel"]["gates"].set_index("model")
    assert not g.loc[BAD, "eligible"] and "fpr" in g.loc[BAD, "failed_gates"]
    md = (C.RESULTS / "selection.md").read_text(encoding="utf8")
    for s in ("R0", "challenge (H1–H4)", "H2a", "H4", "Paired bootstrap", "repeatability", "order_agreement"):
        assert s in md, s
    met = r["metrics"]
    assert set(met["group"]) == {"all S0", "R0", "challenge (H1–H4)", "H1", "H2a", "H2b", "H3", "H4"}
    raises(P.select, n_boot=N_BOOT, match="frozen")                   # never overwritten silently
    panel = fr["models"]

    # ---- S1 and the paid main phase (dry run only)
    s1 = build_s1(edges, ai, remap, s0)
    (C.RUNS / "preflight_findings.json").write_text(json.dumps(
        {"chars_per_token": 3.5, "models": {m: {"passed": True, "web_searches": 0} for m in MODELS}}))
    d = P.main_phase(go=False)
    assert d["dry_run"] and d["requests"] == len(panel) * int(s1["state"].notna().sum())
    assert not (C.RUNS / "main.manifest.json").exists()

    rows, err_items = main_results(s1, panel)
    assert err_items, "the synthetic main run should contain error outcomes"
    raises(P.draw_s2, ["dora", "emil"], match="no re-run")             # SPEC §8.1: errors get one re-run
    write_results("main_rerun", [result_row("main_rerun", m, i, 0, "correct" if truth(i) == "correct" else "wrong")
                                 for m in panel for i in err_items])
    # missing outcome, duplicate key and duplicate S1 item fail loudly
    write_results("main", rows[:10] + rows[11:])
    raises(P.draw_s2, ["dora", "emil"], match="missing model outcome")
    write_results("main", rows + [rows[3]])
    raises(P.draw_s2, ["dora", "emil"], match="share a (model, item, run) key")
    write_results("main", rows)
    with Backup(C.SAMPLES / "S1.parquet") as p:
        pd.concat([s1, s1.iloc[[0]]]).to_parquet(p, index=False)
        raises(P.draw_s2, ["dora", "emil"], match="duplicate items")

    S2, dz = P.draw_s2(["dora", "emil"])
    assert S2["item"].is_unique and S2["item"].isin(s1["item"]).all() and S2["state"].notna().all()
    for rr in dz.itertuples():
        if rr.cell != "no_input":
            assert rr.n_h == min(rr.target, rr.N_h)
    assert int(S2["double"].sum()) == -(-len(S2) * 2 // 10)
    assert (C.REFERENCE_LABELS / "S2_dora.xlsx").exists() and (C.REFERENCE_LABELS / "S2double_emil.xlsx").exists()
    raises(P.draw_s2, ["dora", "emil"], match="already exist")         # filled sheets are never overwritten

    # ---- estimate
    fill_sheet("S2", "dora", truth)
    fill_sheet("S2double", "emil", boris)
    with Backup(C.REFERENCE_LABELS / "S2_dora.xlsx") as x:
        delete_sheet_row(x, 7)
        raises(P.estimate, ["dora", "emil"], n_boot=N_BOOT, match="deleted")
    with Backup(C.RUNS / "main.results.csv"):
        write_results("main", rows[1:])
        raises(P.estimate, ["dora", "emil"], n_boot=N_BOOT, match="missing model outcome")
    with Backup(C.RUNS / "main.results.csv"):
        flip = [dict(r) for r in rows]
        k = next(j for j, r in enumerate(flip) if r["status"] == "ok" and r["label"] == "correct")
        for j, r in enumerate(flip):                                   # make one link's verdict change
            if r["item"] == flip[k]["item"]:
                flip[j] = result_row("main", r["model"], r["item"], 0, "wrong")
        write_results("main", flip)
        raises(P.estimate, ["dora", "emil"], n_boot=N_BOOT, match="differ")
    out = P.estimate(["dora", "emil"], n_boot=N_BOOT)
    for f in ("estimates.md", "flags.md", "integrity.md", "flags_per_concept.csv", "estimates.json"):
        assert (C.RESULTS / f).exists(), f
    r1 = out["estimates"]["R1"]
    assert r1["n_s1"] == int(s1["in_R1"].sum())
    lo, cond, up = r1["lower"]["estimate"], r1["conditional"]["estimate"], r1["upper"]["estimate"]
    assert 0 <= lo <= up <= 1 and 0.4 < cond < 0.85, (lo, cond, up)
    assert out["A1"]["n_concepts"] == 6
    fl = out["flags"]
    assert fl.loc[fl["concept"] == WIKI + "A0", "flag"].iloc[0], "the bad concept should be flagged"
    assert WIKI + "A0" in set(out["candidates"]["concept"])
    integ = (C.RESULTS / "integrity.md").read_text(encoding="utf8")
    for s in ("frame → sample", "sample → text", "sample → model outcomes", "verdicts → S2", "S2 → labels",
              "labels → estimates"):
        assert s in integ, s
    assert out["agreement"]["n"] == int(S2["double"].sum())


def test_size_rule_stops(tmp):
    edges, ai, remap = setup(tmp)
    s0 = make_s0(edges)
    selection_results(s0)
    fin = pd.DataFrame({"item": s0["item"], "stratum": s0["stratum"],
                        "final_label": ["no_input" if ni else "correct" for ni in s0["no_input"]]})
    fin.to_parquet(C.REFERENCE_LABELS / "S0_final.parquet", index=False)
    r = P.select(n_boot=N_BOOT)
    assert not r["size_ok"] and r["reference_wrong"] == 0
    assert not (C.RUNS / "panel_frozen.json").exists() and not (C.RESULTS / "selection.md").exists()


def test_stale_sheet_detected(tmp):
    edges, ai, remap = setup(tmp)
    s0 = make_s0(edges)
    reference_s0(s0)
    s0.loc[s0["state"].notna().idxmax(), "state"] = json.dumps({**state("x|y"), "paper_title": "changed"})
    s0.to_parquet(C.SAMPLES / "S0.parquet", index=False)
    raises(P.reference_labels, "S0", ["anna", "boris"], "cara", match="stale")


TESTS = [test_agreement_numbers, test_draw_s1_sampling_and_memberships, test_size_rule_stops,
         test_stale_sheet_detected, test_end_to_end]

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
            print(log.getvalue()[-6000:])
            traceback.print_exc()
        finally:
            shutil.rmtree(d, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} tests passed")
    sys.exit(1 if failed else 0)
