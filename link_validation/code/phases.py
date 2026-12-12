"""Analysis phases after the S0 model runs (SPEC v0.2 §5.2-5.4, §7, §8, §10). Called from run.py:

  python run.py reference_labels S0 --annotators anna,boris [--adjudicator cara]
        import the two filled S0 sheets, agreement BEFORE adjudication, adjudication sheet for the
        disagreements; once that sheet is filled, the same command writes reference_labels/S0_final.parquet
  python run.py select [--force] [--n-boot N]
        score every candidate on S0 (R0, challenge set and each challenge stratum, bootstrap CIs), gates,
        triple choice; results/selection.md and runs/panel_frozen.json (never overwritten without --force)
  python run.py draw-s1 [--edges PATH] [--force]
        S1 = R1 (SRS of all links minus S0) + A1 (per AI concept) + M1 (SRS of remap-created links), one row
        per link with all its memberships, frozen inputs attached; samples/S1.parquet + design
  python run.py main [--go]                     frozen panel on S1, run 0, canonical order (paid; dry run default)
  python run.py main --rerun-errors [--go]      the one later re-run of error outcomes (SPEC §8.1)
  python run.py draw-s2 --annotators ann,dbl [--no-rerun]
        panel verdicts, S2 by domain x verdict, blind sheets (all S2 for ann, the 20% double subset for dbl)
  python run.py estimate --annotators ann,dbl [--n-boot N] [--no-rerun]
        two-phase estimates, AI aggregate, per-concept flags, results/estimates.md, flags.md, integrity.md

Integrity (SPEC §10.4): every hand-off is reconciled BY KEY (the link id "doc|concept"). Missing, extra or
duplicated keys, unknown labels and stale files raise PipelineError; nothing is dropped silently. Every file
location is read from config at call time, so tests can point config at a temporary directory.
"""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import decisions_client as dc
import sheets
import stats as st

DOMAINS = ["R1", "A1", "M1"]
CELLS = ["correct", "wrong", "unresolved"]
NO_INPUT = "no_input"
STATUS_OUTCOME = {"refusal": "refusal", "error_final": "error", "stopped_model": "error"}
INCOMPLETE = "INCOMPLETE"


class PipelineError(RuntimeError):
    """A hand-off does not reconcile, or a file is missing or stale. Never ignored."""


def fail(msg):
    raise PipelineError(msg)


# --------------------------------------------------------------------------- small helpers
def rkey(*parts):
    """Reproducible random key: sha256 of 'SEED|part|part|...' (same form as sample_s0.rkey and DuckDB below)."""
    return hashlib.sha256("|".join([str(C.SEED)] + [str(p) for p in parts]).encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")
    print(f"  -> {path}")


def _isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _f(x, d=3):
    return "–" if _isnan(x) else f"{x:.{d}f}"


def _ci(r, d=3):
    return f"{_f(r['estimate'], d)} [{_f(r['lo'], d)}, {_f(r['hi'], d)}]"


def _md(df, index=False):
    """Markdown table without extra dependencies."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in d.itertuples(index=False):
        out.append("| " + " | ".join(_f(v) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(out)


def _examples(xs, k=5):
    xs = sorted(xs, key=str)
    return f"{xs[:k]}" + (" ..." if len(xs) > k else "")


def _same_keys(expected, got, what):
    """Fail unless two key collections are the same set without duplicates."""
    got = list(got)
    dup = pd.Series(got).duplicated()
    if dup.any():
        fail(f"{what}: {int(dup.sum())} duplicated keys, e.g. {_examples(pd.Series(got)[dup].tolist())}")
    e, g = set(expected), set(got)
    if e - g or g - e:
        fail(f"{what}: {len(e - g)} keys missing (e.g. {_examples(e - g)}), {len(g - e)} unexpected "
             f"(e.g. {_examples(g - e)})")


def _domains_str(df, prefix):
    """'R1;A1'-style membership string from the boolean flag columns <prefix><domain>."""
    flags = zip(*(df[f"{prefix}{dn}"].astype(bool) for dn in DOMAINS))
    return [";".join(dn for dn, f in zip(DOMAINS, fs) if f) for fs in flags]


def load_sample(name):
    p = C.SAMPLES / f"{name}.parquet"
    if not p.exists():
        fail(f"{p} not found")
    df = pd.read_parquet(p)
    if "item" not in df or df["item"].isna().any():
        fail(f"{name}: missing item ids")
    if df["item"].duplicated().any():
        fail(f"{name}: duplicate items, e.g. {_examples(df.loc[df['item'].duplicated(), 'item'].tolist())}")
    if {"doc", "concept"} <= set(df.columns) and not (df["item"] == df["doc"] + "|" + df["concept"]).all():
        fail(f"{name}: item != doc|concept for some rows")
    if "state" not in df:
        fail(f"{name}: no state column")
    if "no_input" in df and not (df["state"].isna() == df["no_input"].astype(bool)).all():
        fail(f"{name}: state missing <-> no_input flag disagree")
    return df


def _load_json(p, what):
    p = Path(p)
    if not p.exists():
        fail(f"{what} not found: {p}")
    return json.loads(p.read_text(encoding="utf8"))


def _prices():
    return dc.fetch_prices(C.CACHE / "decision_prices.json")


def _findings():
    p = C.RUNS / "preflight_findings.json"
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


# --------------------------------------------------------------------------- agreement (SPEC §5.4)
def agreement(a, b, labels=None):
    """Raw agreement, class-specific agreement 2 n_kk / (n_k. + n_.k), Cohen's kappa, confusion table."""
    labels = list(labels or C.LABELS)
    a, b = np.asarray(list(a), object), np.asarray(list(b), object)
    if len(a) != len(b):
        fail("agreement: label vectors of different length")
    for v, nm in ((a, "first"), (b, "second")):
        bad = [x for x in v if x not in labels]
        if bad:
            fail(f"agreement: {len(bad)} {nm}-annotator labels outside {labels}: {bad[:5]}")
    n = len(a)
    M = np.array([[int(((a == x) & (b == y)).sum()) for y in labels] for x in labels])
    if n == 0:
        return {"n": 0, "raw": float("nan"), "kappa": float("nan"), "class_specific": {k: float("nan") for k in labels},
                "confusion": pd.DataFrame(M, index=labels, columns=labels)}
    po = np.trace(M) / n
    pa, pb = M.sum(1) / n, M.sum(0) / n
    pe = float((pa * pb).sum())
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    cs = {}
    for i, k in enumerate(labels):
        den = M[i, :].sum() + M[:, i].sum()
        cs[k] = 2 * M[i, i] / den if den > 0 else float("nan")
    conf = pd.DataFrame(M, index=pd.Index(labels, name="first \\ second"), columns=labels)
    return {"n": n, "raw": float(po), "kappa": float(kappa), "class_specific": cs, "confusion": conf}


def _agreement_md(title, groups):
    lines = [f"## {title}", "", "| Set | n | raw % | Cohen's κ | " + " | ".join(f"agree. {k}" for k in C.LABELS) + " |",
             "|---|---:|---:|---:|" + "---:|" * len(C.LABELS)]
    for name, ag in groups:
        lines.append(f"| {name} | {ag['n']} | {_f(100 * ag['raw'], 1)} | {_f(ag['kappa'])} | "
                     + " | ".join(_f(ag["class_specific"][k]) for k in C.LABELS) + " |")
    for name, ag in groups[:1]:
        lines += ["", f"Confusion ({name}; rows first annotator, columns second):", "", _md(ag["confusion"], index=True)]
    return "\n".join(lines)


def _agreement_json(ag):
    return {"n": ag["n"], "raw": ag["raw"], "kappa": ag["kappa"], "class_specific": ag["class_specific"],
            "confusion": ag["confusion"].to_dict()}


# --------------------------------------------------------------------------- sheets in, reconciled by key
def _state_sha(s):
    s = s if isinstance(s, dict) else json.loads(s)
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:16]


def import_sheet(set_name, annotator, expected_items, states):
    """Strict import of one filled sheet; its key must hold exactly the expected items with unchanged inputs."""
    x = C.REFERENCE_LABELS / f"{set_name}_{annotator}.xlsx"
    k = C.REFERENCE_LABELS / "_keys" / f"{set_name}_{annotator}_key.csv"
    for p in (x, k):
        if not p.exists():
            fail(f"sheet file not found: {p}")
    key = pd.read_csv(k, dtype={"item": str, "sha": str})
    _same_keys(expected_items, key["item"], f"{x.name} key vs sample")
    stale = [i for i, s in zip(key["item"], key["sha"]) if _state_sha(states[i]) != s]
    if stale:
        fail(f"{x.name}: {len(stale)} rows were exported from a different input text (stale sheet), "
             f"e.g. {_examples(stale)}")
    lab = sheets.import_labels(x, k)           # every row exactly once with a valid answer, else ValueError
    _same_keys(expected_items, lab["item"], f"{x.name} imported labels")
    if not lab["answer"].isin(C.LABELS).all():
        fail(f"{x.name}: invalid answers after import")
    return lab


def _blank(v):
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == ""


# --------------------------------------------------------------------------- 1. reference_labels S0
ADJ_EXTRA = ["answer_A", "phrase_A", "note_A", "answer_B", "phrase_B", "note_B"]


def make_adjudication_sheet(send, dis, adjudicator):
    """Blind sheet of the disagreements, plus both (anonymised) answers in extra columns."""
    from openpyxl import load_workbook
    x, k = sheets.export(send.loc[send["item"].isin(dis["item"]), ["item", "state"]], "S0adj", adjudicator,
                         C.REFERENCE_LABELS, C.SEED)
    key = pd.read_csv(k, dtype={"item": str})
    by_item = dis.set_index("item")
    wb = load_workbook(x)
    ws = wb.active
    c0 = len(sheets.COLS) + 1
    for j, h in enumerate(ADJ_EXTRA):
        ws.cell(1, c0 + j).value = h
    for row, item in zip(key["row"], key["item"]):
        r = by_item.loc[item]
        vals = [r["label_1"], r["phrase_1"], r["note_1"], r["label_2"], r["phrase_2"], r["note_2"]]
        for j, v in enumerate(vals):
            ws.cell(int(row) + 1, c0 + j).value = None if _blank(v) else str(v)
    wb.save(x)
    return x


def reference_labels(set_name="S0", annotators=(), adjudicator=None):
    """Returns the final DataFrame, or None while adjudication is pending."""
    if set_name != "S0":
        fail("reference_labels: only S0 (S2 labels are imported by 'estimate')")
    annotators = list(annotators)
    if len(annotators) != 2 or annotators[0] == annotators[1]:
        fail("reference_labels: give exactly two different annotators, e.g. --annotators anna,boris")
    if adjudicator is not None and adjudicator in annotators:
        fail("reference_labels: the adjudicator must be a third person")
    a, b = annotators
    s0 = load_sample("S0")
    send = s0[s0["state"].notna()].copy()
    states = dict(zip(send["item"], send["state"]))
    exp = set(send["item"])
    la = import_sheet("S0", a, exp, states)
    lb = import_sheet("S0", b, exp, states)
    m = (send[["item", "stratum"]]
         .merge(la.rename(columns={"answer": "label_1", "supporting_phrase": "phrase_1", "note": "note_1"}),
                on="item", how="left", validate="one_to_one")
         .merge(lb.rename(columns={"answer": "label_2", "supporting_phrase": "phrase_2", "note": "note_2"}),
                on="item", how="left", validate="one_to_one"))
    if len(m) != len(send) or m["label_1"].isna().any() or m["label_2"].isna().any():
        fail("reference_labels: labels do not cover every S0 item after the merge")

    # agreement BEFORE adjudication
    groups = [("all S0", agreement(m["label_1"], m["label_2"]))]
    r0 = m["stratum"] == "R0"
    groups.append(("R0", agreement(m.loc[r0, "label_1"], m.loc[r0, "label_2"])))
    groups.append(("challenge (H1–H4)", agreement(m.loc[~r0, "label_1"], m.loc[~r0, "label_2"])))
    dis = m[m["label_1"] != m["label_2"]].copy()
    no_phrase = {f"annotator {i}": int(((m[f"label_{i}"] == "correct") & m[f"phrase_{i}"].map(_blank)).sum())
                 for i in (1, 2)}
    md = [f"# S0 reference-label agreement before adjudication ({_now()})", "",
          f"Annotators: 1 = {a}, 2 = {b}. Items labelled: {len(m)} (S0 has {len(s0)}; "
          f"{len(s0) - len(send)} no_input links are not labelled).", "",
          _agreement_md("Agreement", groups), "",
          f"Disagreements: {len(dis)} (sent to the adjudicator).", "",
          f"'correct' labels without a supporting phrase: {no_phrase}.", ""]
    _write(C.REFERENCE_LABELS / "S0_agreement.md", "\n".join(md))
    _write(C.REFERENCE_LABELS / "S0_agreement.json", json.dumps({n: _agreement_json(g) for n, g in groups}, indent=1))
    dis[["item", "stratum", "label_1", "label_2"]].to_csv(C.REFERENCE_LABELS / "S0_disagreements.csv", index=False)
    print(f"[reference_labels] agreement all S0: raw {groups[0][1]['raw']:.3f}, kappa {groups[0][1]['kappa']:.3f}; "
          f"{len(dis)} disagreements")

    m["label_adj"], m["phrase_adj"], m["note_adj"] = None, None, None
    if len(dis):
        if adjudicator is None:
            print("[reference_labels] adjudication needed: rerun with --adjudicator NAME")
            return None
        adj_x = C.REFERENCE_LABELS / f"S0adj_{adjudicator}.xlsx"
        if not adj_x.exists():
            x = make_adjudication_sheet(send, dis, adjudicator)
            print(f"[reference_labels] adjudication sheet written: {x}. Rerun this command when it is filled.")
            return None
        lc = import_sheet("S0adj", adjudicator, set(dis["item"]), states)
        lc = lc.rename(columns={"answer": "label_adj", "supporting_phrase": "phrase_adj", "note": "note_adj"})
        m = m.drop(columns=["label_adj", "phrase_adj", "note_adj"]).merge(lc, on="item", how="left",
                                                                         validate="one_to_one")
    adjudicated = m["label_1"] != m["label_2"]
    m["adjudicated"] = adjudicated
    m["final_label"] = np.where(adjudicated, m["label_adj"], m["label_1"])
    if m.loc[adjudicated, "label_adj"].isna().any():
        fail("reference_labels: an adjudicated item has no adjudicator label")
    m["final_phrase"] = [p_adj if adj else (p1 if not _blank(p1) else p2)
                         for adj, p_adj, p1, p2 in zip(adjudicated, m["phrase_adj"], m["phrase_1"], m["phrase_2"])]
    m["annotator_1"], m["annotator_2"] = a, b
    m["adjudicator"] = np.where(adjudicated, adjudicator or "", "")
    ni = s0[s0["state"].isna()][["item", "stratum"]].assign(final_label=NO_INPUT, adjudicated=False)
    final = pd.concat([m, ni], ignore_index=True)
    cols = ["item", "stratum", "final_label", "label_1", "label_2", "label_adj", "adjudicated", "annotator_1",
            "annotator_2", "adjudicator", "final_phrase", "phrase_1", "phrase_2", "phrase_adj", "note_1", "note_2",
            "note_adj"]
    final = final[cols]
    for c in cols[3:]:
        if c != "adjudicated":
            final[c] = final[c].map(lambda v: None if _blank(v) else str(v))
    _same_keys(s0["item"], final["item"], "S0 final labels vs S0")
    if not final["final_label"].isin(C.LABELS + [NO_INPUT]).all():
        fail("reference_labels: invalid final labels")
    final.to_parquet(C.REFERENCE_LABELS / "S0_final.parquet", index=False)
    print(f"[reference_labels] S0_final.parquet: {len(final)} items, final labels "
          f"{final['final_label'].value_counts().to_dict()}, adjudicated {int(final['adjudicated'].sum())}")
    return final


# --------------------------------------------------------------------------- model outcomes, reconciled by key
def load_results(phase):
    """The derived results CSV of a phase; fails on INCOMPLETE keys, duplicates, unknown statuses or labels, and
    (if the manifest/journal is there) on any difference from the journal."""
    p = C.RUNS / f"{phase}.results.csv"
    if not p.exists():
        fail(f"{p} not found (run the phase first)")
    df = pd.read_csv(p, dtype=str, keep_default_na=False, na_filter=False)
    miss = [c for c in dc.CSV_FIELDS if c not in df.columns]
    if miss:
        fail(f"{p.name}: columns missing {miss}")
    if df.empty:
        fail(f"{p.name}: no rows")
    try:
        df["run"] = df["run"].astype(int)
    except ValueError:
        fail(f"{p.name}: non-integer run values")
    bad = ~df["status"].isin(list(dc.TERMINAL) + [INCOMPLETE])
    if bad.any():
        fail(f"{p.name}: {int(bad.sum())} rows with unknown status {sorted(df.loc[bad, 'status'].unique())[:5]}")
    inc = df[df["status"] == INCOMPLETE]
    if len(inc):
        fail(f"{p.name}: {len(inc)} keys are INCOMPLETE (no terminal outcome), e.g. "
             f"{inc[['model', 'item', 'run']].head(3).values.tolist()}; resume the phase before analysis")
    dup = df.duplicated(["model", "item", "run"], keep=False)
    if dup.any():
        fail(f"{p.name}: {int(dup.sum())} rows share a (model, item, run) key, e.g. "
             f"{df.loc[dup, ['model', 'item', 'run']].head(3).values.tolist()}")
    ok = df["status"] == "ok"
    badlab = ok & ~df["label"].isin(C.LABELS)
    if badlab.any():
        fail(f"{p.name}: {int(badlab.sum())} ok rows with a label outside {C.LABELS}")
    df["outcome"] = np.where(ok, df["label"], df["status"].map(STATUS_OUTCOME).fillna(""))
    if (df["outcome"] == "").any():
        fail(f"{p.name}: outcome mapping failed")
    man = C.RUNS / f"{phase}.manifest.json"
    if man.exists():
        s = dc.reconcile(C.RUNS, phase, write=False, quiet=True)
        if not s["complete"]:
            fail(f"{phase}: the journal has {s['n_incomplete']} incomplete keys")
        counts = {k: int(v) for k, v in df["status"].value_counts().items()}
        if s["planned"] != len(df) or s["by_status"] != counts:
            fail(f"{p.name} is stale: journal says {s['planned']} keys {s['by_status']}, CSV has {len(df)} {counts}; "
                 f"rerun 'python run.py status {phase}'")
        df.attrs["journal_checked"] = True
    else:
        print(f"[{phase}] WARNING no manifest in {C.RUNS}: the results CSV is not cross-checked against a journal")
        df.attrs["journal_checked"] = False
    return df


def outcome_matrix(df, models, items, run, col="outcome"):
    """items x models table of one run; every (model, item) must have exactly one row."""
    items = list(items)
    sub = df[df["run"] == run]
    W = pd.DataFrame(index=pd.Index(items, name="item"))
    for m in models:
        g = sub[sub["model"] == m]
        got = set(g["item"])
        missing, extra = set(items) - got, got - set(items)
        if missing:
            fail(f"missing model outcome: {m} run {run} has no result for {len(missing)} items, "
                 f"e.g. {_examples(missing)}")
        if extra:
            fail(f"{m} run {run}: {len(extra)} results for items not in the sample, e.g. {_examples(extra)}")
        W[m] = g.set_index("item")[col].reindex(items).to_numpy()
    return W


def prob_wrong(df):
    """P(wrong) per row where the answer is ok and its probabilities are valid and name 'wrong'; else NaN."""
    out, n_no_wrong = [], 0
    for s, v, p in zip(df["status"], df["probs_valid"], df["probabilities"]):
        if s != "ok" or str(v).strip().lower() not in ("true", "1") or not p:
            out.append(np.nan)
            continue
        d = json.loads(p)
        w = d.get("wrong")
        if w is None:                      # valid probabilities that do not name 'wrong': not filled in
            n_no_wrong += 1
            out.append(np.nan)
        else:
            out.append(float(w))
    if n_no_wrong:
        print(f"[probabilities] {n_no_wrong} valid probability sets without a 'wrong' entry are left out of Brier")
    return pd.Series(out, index=df.index, dtype=float)


# --------------------------------------------------------------------------- 2. select (SPEC §7)
def _r(a, b):
    return float(a) / float(b) if b > 0 else float("nan")


def metric_fns(m):
    """Fast versions of the stats.py metrics for the bootstrap (cross-checked against stats.py on the data)."""
    def parts(d):
        h, o = d["reference_label"].to_numpy(object), d[m].to_numpy(object)
        return h == "wrong", h == "correct", o == "wrong", o == "correct"

    def coverage(d):
        hw, hc, mw, mc = parts(d)
        dec = hw | hc
        return _r((dec & (mw | mc)).sum(), dec.sum())

    def recall(d):
        hw, hc, mw, mc = parts(d)
        return _r((hw & mw).sum(), hw.sum())

    def fpr(d):
        hw, hc, mw, mc = parts(d)
        return _r((hc & mw).sum(), hc.sum())

    def ba(d):
        hw, hc, mw, mc = parts(d)
        return (_r((hw & mw).sum(), hw.sum()) + _r((hc & mc).sum(), hc.sum())) / 2

    def brier(d):
        hw, hc, _, _ = parts(d)
        p = d[m + "#pw"].to_numpy(float)
        use = (hw | hc) & np.isfinite(p)
        return float(np.mean((p[use] - hw[use]) ** 2)) if use.any() else float("nan")

    def agree(col):
        return lambda d: float((d[m].to_numpy(object) == d[col].to_numpy(object)).mean()) if len(d) else float("nan")

    return {"coverage": coverage, "recall_wrong": recall, "fpr": fpr, "balanced_accuracy": ba, "brier": brier,
            "repeatability": agree(m + "@1"), "order_agreement": agree(m + "@2")}


def _reference_metrics(d, m):
    mm = st.model_metrics(d, "reference_label", m)
    return {"coverage": mm["coverage"], "recall_wrong": mm["recall_wrong"], "fpr": mm["fpr"],
            "balanced_accuracy": mm["balanced_accuracy"], "brier": st.brier(d, "reference_label", m + "#pw")["brier"],
            "repeatability": st.repeatability(d, m, m + "@1"), "order_agreement": st.repeatability(d, m, m + "@2")}, mm


def _close(a, b):
    return (_isnan(a) and _isnan(b)) or (not _isnan(a) and not _isnan(b) and abs(a - b) < 1e-12)


def score_groups(d):
    """(name, mask, strata_col for the bootstrap)."""
    strata = sorted(d["stratum"].unique(), key=lambda s: (s != "R0", s))
    g = [("all S0", np.ones(len(d), bool), "stratum")]
    if "R0" in strata:
        g.append(("R0", (d["stratum"] == "R0").to_numpy(), None))
    ch = (d["stratum"] != "R0").to_numpy()
    if ch.any():
        g.append(("challenge (H1–H4)", ch, "stratum"))
        g += [(s, (d["stratum"] == s).to_numpy(), None) for s in strata if s != "R0"]
    return g


def model_costs(res, models, prices, findings):
    """Expected $ per 1,000 links from the price list, with the tokens observed in selection run 0."""
    out, basis = {}, {}
    for m in models:
        p = dc.model_price(prices, m)
        g = res[(res["model"] == m) & (res["run"] == 0) & (res["status"] == "ok")]
        tin = pd.to_numeric(g["input_tokens"], errors="coerce").mean()
        tout = pd.to_numeric(g["output_tokens"], errors="coerce").mean()
        how = "observed tokens"
        if _isnan(tin):
            tin, how = 500.0, "500 assumed input tokens (none reported)"
        tout = 0.0 if _isnan(tout) else tout
        ws = (findings or {}).get("models", {}).get(m, {}).get("web_searches", 0)
        per = tin * p["prompt"] + tout * p.get("completion", 0.0) + p.get("request", 0.0) + ws * p.get("web_search", 0.0)
        out[m] = 1000 * per
        basis[m] = f"{how}: in {tin:.0f}, out {tout:.1f}, web searches {ws}"
    return out, basis


def select(force=False, n_boot=None):
    n_boot = n_boot or C.N_BOOT
    frozen_p = C.RUNS / "panel_frozen.json"
    if frozen_p.exists() and not force:
        fail(f"{frozen_p} exists: the panel is frozen. Refusing to overwrite (use --force deliberately).")
    s0 = load_sample("S0")
    fp = C.REFERENCE_LABELS / "S0_final.parquet"
    if not fp.exists():
        fail(f"{fp} not found: run 'reference_labels S0' first")
    fin = pd.read_parquet(fp)
    _same_keys(s0["item"], fin["item"], "S0 final labels vs S0")
    send = s0[s0["state"].notna()]
    ni = set(s0["item"]) - set(send["item"])
    fl = dict(zip(fin["item"], fin["final_label"]))
    if any(fl[i] != NO_INPUT for i in ni) or any(fl[i] not in C.LABELS for i in send["item"]):
        fail("S0 final labels: no_input links must be labelled no_input and all others correct/wrong/cannot_tell")

    res = load_results("selection")
    journal_checked = bool(res.attrs.get("journal_checked"))
    models = sorted(res["model"].unique())
    unknown = [m for m in models if m not in C.CANDIDATES]
    if unknown:
        fail(f"selection results contain models that are not candidates: {unknown}")
    runs = sorted(res["run"].unique())
    if runs != [0, 1, 2]:
        fail(f"selection results have runs {runs}, expected [0, 1, 2]")
    W = {r: outcome_matrix(res, models, send["item"], r) for r in (0, 1, 2)}
    res = res.assign(pw=prob_wrong(res))
    PW = outcome_matrix(res, models, send["item"], 0, col="pw")

    d = send[["item", "stratum"] + (["has_abstract"] if "has_abstract" in send else [])].reset_index(drop=True)
    d["reference_label"] = d["item"].map(fl)
    for m in models:
        d[m] = W[0][m].to_numpy()
        d[m + "@1"] = W[1][m].to_numpy()
        d[m + "@2"] = W[2][m].to_numpy()
        d[m + "#pw"] = PW[m].to_numpy(float)

    # ---- size rule (SPEC §5.1)
    n_hw = int((d["reference_label"] == "wrong").sum())
    dec = d[models].to_numpy(object)
    n_dis = int(((dec == "correct").any(1) & (dec == "wrong").any(1)).sum())
    n_any = int((dec != dec[:, :1]).any(1).sum())
    print(f"[select] {len(d)} scored links ({len(ni)} no_input set aside), {len(models)} models; reference wrong {n_hw}, "
          f"links where models disagree correct-vs-wrong {n_dis} (any outcome difference {n_any})")
    if n_hw < C.S0_MIN_REFERENCE_WRONG or n_dis < C.S0_MIN_MODEL_DISAGREEMENTS:
        print(f"[select] !!! S0 IS TOO SMALL: reference_label-wrong {n_hw} (need >= {C.S0_MIN_REFERENCE_WRONG}), "
              f"model disagreements {n_dis} (need >= {C.S0_MIN_MODEL_DISAGREEMENTS}). S0 must be extended with a "
              "further 100 challenge links under the same rules before selection (SPEC §5.1). Nothing written.")
        return {"size_ok": False, "reference_wrong": n_hw, "disagreements": n_dis}

    # ---- per-model metrics with bootstrap CIs
    groups = score_groups(d)
    rows, conf = [], {}
    for m in models:
        cols = ["item", "stratum", "reference_label", m, m + "@1", m + "@2", m + "#pw"]
        fns = metric_fns(m)
        for gname, mask, sc in groups:
            dg = d.loc[mask, cols].reset_index(drop=True)
            ref, mm = _reference_metrics(dg, m)
            br = st.brier(dg, "reference_label", m + "#pw")
            row = {"model": m, "group": gname, "n": len(dg), "reference_wrong": mm["n"]["reference_wrong"],
                   "reference_correct": mm["n"]["reference_correct"], "reference_cannot_tell": mm["n"]["reference_cannot_tell"],
                   "brier_n": br["n"], "brier_coverage": br["coverage"],
                   "balanced_accuracy_covered": mm["balanced_accuracy_covered"],
                   "recall_wrong_covered": mm["recall_wrong_covered"], "fpr_covered": mm["fpr_covered"]}
            for name, fn in fns.items():
                ci = st.bootstrap_ci(dg, fn, n_boot=n_boot, seed=C.SEED, strata_col=sc)
                if not _close(ci["estimate"], ref[name]):
                    fail(f"internal: fast {name} {ci['estimate']} != stats.py {ref[name]} for {m} / {gname}")
                row[name], row[name + "_lo"], row[name + "_hi"] = ci["estimate"], ci["lo"], ci["hi"]
            rows.append(row)
            if gname in ("all S0", "R0", "challenge (H1–H4)"):
                conf[(m, gname)] = mm["confusion"]
    met = pd.DataFrame(rows)

    # ---- paired differences in balanced accuracy vs the best model on all of S0
    allm = met[met["group"] == "all S0"].sort_values(["balanced_accuracy", "model"], ascending=[False, True])
    best = allm["model"].iloc[0]
    diffs = []
    for gname, mask, sc in groups[:3]:
        dg = d.loc[mask].reset_index(drop=True)
        for m in models:
            if m == best:
                continue
            r = st.paired_diff_ci(dg, metric_fns(m)["balanced_accuracy"], metric_fns(best)["balanced_accuracy"],
                                  n_boot=n_boot, seed=C.SEED, strata_col=sc)
            diffs.append({"group": gname, "model": m, "vs": best, "BA difference": _ci(r)})

    # ---- gates and panel (SPEC §7.2-7.3)
    findings = _findings()
    costs, cost_basis = model_costs(res, models, _prices(), findings)
    rep = {m: st.repeatability(d, m, m + "@1") for m in models}
    makers = {m: C.CANDIDATES[m][0] for m in models}
    ow = {m: C.CANDIDATES[m][1] for m in models}
    ch = st.choose_panel(d[["item", "stratum", "reference_label"] + models], "reference_label", models, makers, ow, costs, C.GATES, rep,
                         n_boot=n_boot, seed=C.SEED, strata_col="stratum")
    print(f"[select] panel: {ch['chosen']} (fallback {ch['fallback']}): {ch['reason']}")

    snaps, provs = {}, {}
    for m in models:
        g = res[(res["model"] == m) & res["status"].isin(["ok", "refusal"])]
        snaps[m] = {k: int(v) for k, v in g.loc[g["model_snapshot"] != "", "model_snapshot"].value_counts().items()}
        provs[m] = {k: int(v) for k, v in g.loc[g["provider"] != "", "provider"].value_counts().items()}

    write_selection_md(d, models, ni, n_hw, n_dis, n_any, met, conf, diffs, best, ch, costs, cost_basis, snaps, provs,
                       res, n_boot)
    if ch["fallback"] == "undecided":
        fail(f"panel choice needs a decision: {ch['reason']} (selection.md written, nothing frozen)")
    frozen = {
        "created": _now(), "spec": "v0.2", "models": list(ch["chosen"]), "fallback": ch["fallback"],
        "reason": ch["reason"], "makers": {m: makers[m] for m in ch["chosen"]},
        "open_weights": {m: bool(ow[m]) for m in ch["chosen"]},
        "snapshots_seen_in_selection": {m: snaps[m] for m in ch["chosen"]},
        "providers_seen_in_selection": {m: provs[m] for m in ch["chosen"]},
        "prompt_sha256": C.prompt_sha256(), "question_key": C.QUESTION_KEY, "labels": C.LABELS,
        "instructions": C.INSTRUCTIONS, "criteria": C.CRITERIA, "provider_prefs": C.PROVIDER_PREFS,
        "gates": C.GATES, "cost_per_1000_links": {m: costs[m] for m in ch["chosen"]},
        "findings": None if findings is None else {
            "chars_per_token": findings.get("chars_per_token"),
            "models": {m: findings.get("models", {}).get(m) for m in ch["chosen"]}},
        "inputs": {"selection.results.csv": _sha_file(C.RUNS / "selection.results.csv"),
                   "S0_final.parquet": _sha_file(fp), "S0.parquet": _sha_file(C.SAMPLES / "S0.parquet"),
                   "journal_checked": journal_checked},
        "s0_counts": {"items": len(s0), "scored": len(d), "no_input": len(ni), "reference_wrong": n_hw,
                      "model_disagreements": n_dis},
    }
    if not ch["chosen"]:
        print("[select] !!! no eligible model: no model estimate (SPEC §7.3); the frozen file records this")
    frozen_p.parent.mkdir(parents=True, exist_ok=True)
    frozen_p.write_text(json.dumps(frozen, indent=1, ensure_ascii=False), encoding="utf8")
    print(f"  -> {frozen_p}")
    return {"size_ok": True, "panel": ch, "metrics": met, "frozen": frozen}


def write_selection_md(d, models, ni, n_hw, n_dis, n_any, met, conf, diffs, best, ch, costs, cost_basis, snaps, provs,
                       res, n_boot):
    L = [f"# Model selection on S0 ({_now()})", "",
         f"Scored links: {len(d)} (no_input set aside: {len(ni)}). Reference final labels: "
         f"{d['reference_label'].value_counts().to_dict()}. Strata: {d['stratum'].value_counts().to_dict()}.",
         f"Size rule (SPEC §5.1): reference wrong {n_hw} (>= {C.S0_MIN_REFERENCE_WRONG}), links where candidate models "
         f"disagree correct-vs-wrong on run 0: {n_dis} (>= {C.S0_MIN_MODEL_DISAGREEMENTS}); any outcome difference: {n_any}.",
         f"Bootstrap: {n_boot} resamples, percentile 95% intervals, resampling within strata for pooled groups. "
         "Metrics use run 0; repeatability = run 0 vs run 1; order agreement = run 0 vs run 2 (permuted options; "
         "order sensitivity only, SPEC §6.4). Brier uses P(wrong) on decisive links with valid probabilities.",
         "R0 is a probability sample; the challenge set is not representative and is never pooled with R0 as such.",
         "", "## Gates (whole S0) and panel", "",
         _md(ch["gates"].assign(cost_per_1000=lambda x: x["cost"]).drop(columns=["cost"])), "",
         f"**Panel:** {', '.join(ch['chosen']) or '(none)'}; fallback: {ch['fallback']}; {ch['reason']}", ""]
    if len(ch["table"]):
        t = ch["table"][["models", "makers", "has_open_weight", "cost", "balanced_accuracy", "recall_wrong", "fpr",
                         "coverage", "diff_vs_best", "diff_lo", "diff_hi", "tie", "chosen"]]
        L += [f"Triples ({len(t)}; top 20 by balanced accuracy):", "", _md(t.head(20)), ""]
    L += ["## Metrics per model and group (estimate [95% CI])", ""]
    show = ["coverage", "recall_wrong", "fpr", "balanced_accuracy", "brier", "repeatability", "order_agreement"]
    tab = met[["model", "group", "n", "reference_wrong", "reference_correct", "reference_cannot_tell"]].copy()
    for c in show:
        tab[c] = [_ci({"estimate": e, "lo": lo, "hi": hi}) for e, lo, hi in zip(met[c], met[c + "_lo"], met[c + "_hi"])]
    tab["brier coverage"] = met["brier_coverage"]
    L += [_md(tab), "", "Covered links only (model gave correct/wrong):", "",
          _md(met[["model", "group", "balanced_accuracy_covered", "recall_wrong_covered", "fpr_covered"]]), "",
          f"## Paired bootstrap differences in balanced accuracy vs the best model on all S0 ({best})", "",
          _md(pd.DataFrame(diffs)) if diffs else "(single model)", "", "## Confusion tables (reference x model outcome, run 0)", ""]
    for (m, g), c in conf.items():
        L += [f"**{m} — {g}**", "", _md(c, index=True), ""]
    L += ["## Cost basis (from the price list)", ""]
    L += [f"- {m}: ${costs[m]:.5f} per 1,000 links ({cost_basis[m]})" for m in models]
    L += ["", "## Snapshots and providers seen in selection", ""]
    for m in models:
        drift = " **DRIFT**" if len(snaps[m]) > 1 or len(provs[m]) > 1 else ""
        L.append(f"- {m}: snapshots {snaps[m]}; providers {provs[m]}{drift}")
    L += ["", "## Outcome counts per model and run", "",
          _md(res.pivot_table(index=["model", "run"], columns="outcome", values="item", aggfunc="count", fill_value=0),
              index=True), ""]
    _write(C.RESULTS / "selection.md", "\n".join(L))


# --------------------------------------------------------------------------- 3. draw-s1 (SPEC §5.2)
def draw_s1_links(edges, s0_items, ai, remap, n_r1=None, n_a1=None, n_m1=None):
    """Membership table of S1 (one row per link) and the design record. Pure sampling: no text."""
    import duckdb
    n_r1 = C.S1_R1 if n_r1 is None else n_r1
    n_a1 = C.S1_A1_PER_CONCEPT if n_a1 is None else n_a1
    n_m1 = C.S1_M1 if n_m1 is None else n_m1
    E = "read_parquet('" + Path(edges).as_posix().replace("'", "''") + "')"
    con = duckdb.connect()
    n_edges = con.execute(f"SELECT count(*) FROM {E}").fetchone()[0]
    s0_items = list(s0_items)
    if len(set(s0_items)) != len(s0_items):
        fail("draw-s1: duplicate S0 items")
    n_s0_in = con.execute(f"SELECT count(*) FROM {E} WHERE doc || '|' || concept IN (SELECT unnest(?::VARCHAR[]))",
                          [s0_items]).fetchone()[0]
    if n_s0_in != len(s0_items):
        fail(f"draw-s1: {len(s0_items) - n_s0_in} S0 links are not in the edges table")
    design = {"seed": C.SEED, "edges": str(edges), "n_edges": int(n_edges), "s0_excluded": len(s0_items)}

    # R1: SRS of all links minus S0 (hash order; the same key as rkey('R1', doc, concept))
    s = f"sha256('{C.SEED}|R1|' || doc || '|' || concept)"
    top = con.execute(f"SELECT doc, concept, {s} AS k FROM {E} ORDER BY k LIMIT {n_r1 + len(s0_items)}").df()
    top["item"] = top["doc"] + "|" + top["concept"]
    if not all(k == rkey("R1", a, b) for k, a, b in zip(top["k"], top["doc"], top["concept"])):
        fail("draw-s1: DuckDB sha256 order differs from the Python hash")
    s0_set = set(s0_items)
    displaced = top.head(n_r1)
    displaced = displaced[displaced["item"].isin(s0_set)]      # S0 links that would have been drawn without exclusion
    r1 = top[~top["item"].isin(s0_set)].head(n_r1)
    N_r1 = int(n_edges) - len(s0_items)
    if len(r1) < min(n_r1, N_r1):
        fail(f"draw-s1: R1 drew {len(r1)} of {n_r1}")
    design["R1"] = {"frame": N_r1, "n": len(r1), "p": len(r1) / N_r1,
                    "s0_links_displaced": displaced["item"].tolist()}

    # A1: per AI concept with links, SRS of min(n_a1, links)
    ai = ai.copy()
    if ai["concept"].duplicated().any():
        fail("draw-s1: duplicate concepts in the AI frame")
    ai_l = ai[ai["n_links"] > 0]
    zero = ai[ai["n_links"] == 0]["concept"].tolist()
    cnt = con.execute(f"SELECT concept, count(*) AS n FROM {E} WHERE concept IN (SELECT unnest(?::VARCHAR[])) "
                      "GROUP BY concept", [ai["concept"].tolist()]).df()
    got = dict(zip(cnt["concept"], cnt["n"]))
    mism = [(c, n, got.get(c, 0)) for c, n in zip(ai["concept"], ai["n_links"]) if got.get(c, 0) != n]
    if mism:
        fail(f"draw-s1: AI frame link counts differ from the edges table for {len(mism)} concepts, e.g. {mism[:3]}")
    s = f"sha256('{C.SEED}|A1|' || doc || '|' || concept)"
    a1 = con.execute(f"""SELECT doc, concept, k FROM (
        SELECT doc, concept, {s} AS k, row_number() OVER (PARTITION BY concept ORDER BY {s}) AS rn
        FROM {E} WHERE concept IN (SELECT unnest(?::VARCHAR[]))) WHERE rn <= {n_a1}""",
                     [ai_l["concept"].tolist()]).df()
    a1["item"] = a1["doc"] + "|" + a1["concept"]
    per = a1["concept"].value_counts()
    want = {c: min(n_a1, int(n)) for c, n in zip(ai_l["concept"], ai_l["n_links"])}
    bad = [c for c in want if per.get(c, 0) != want[c]]
    if bad or set(per.index) - set(want):
        fail(f"draw-s1: A1 per-concept counts wrong for {len(bad)} concepts, e.g. {bad[:3]}")
    pa1 = {c: want[c] / int(n) for c, n in zip(ai_l["concept"], ai_l["n_links"])}
    design["A1"] = {"cap": n_a1, "concepts": len(ai_l), "zero_link_concepts_not_sampled": zero,
                    "frame": int(ai_l["n_links"].sum()), "n": len(a1),
                    "concepts_below_cap": int(sum(1 for c in want if want[c] < n_a1))}

    # M1: SRS of the remap-created links
    mf = remap[remap["created_by_remap"].astype(bool)][["doc", "concept"]].copy()
    mf["item"] = mf["doc"] + "|" + mf["concept"]
    if mf["item"].duplicated().any():
        fail("draw-s1: duplicate links in the remap frame")
    n_mf_in = con.execute(f"SELECT count(*) FROM {E} WHERE doc || '|' || concept IN (SELECT unnest(?::VARCHAR[]))",
                          [mf["item"].tolist()]).fetchone()[0]
    if n_mf_in != len(mf):
        fail(f"draw-s1: {len(mf) - n_mf_in} remap-created links are not in the edges table")
    mf["k"] = [rkey("M1", a, b) for a, b in zip(mf["doc"], mf["concept"])]
    m1 = mf.sort_values("k").head(n_m1)
    design["M1"] = {"frame": len(mf), "n": len(m1), "p": len(m1) / len(mf) if len(mf) else float("nan")}

    # memberships: one row per link, every domain kept
    parts = [r1[["item", "doc", "concept"]].assign(dom="R1", p=design["R1"]["p"]),
             a1[["item", "doc", "concept"]].assign(dom="A1", p=a1["concept"].map(pa1)),
             m1[["item", "doc", "concept"]].assign(dom="M1", p=design["M1"]["p"])]
    long = pd.concat(parts, ignore_index=True)
    if long.duplicated(["item", "dom"]).any():
        fail("draw-s1: a link was drawn twice within one domain")
    out = long.drop_duplicates("item")[["item", "doc", "concept"]].set_index("item")
    for dname in DOMAINS:
        g = long[long["dom"] == dname].set_index("item")["p"]
        out[f"in_{dname}"] = out.index.isin(g.index)
        out[f"p_{dname}"] = g.reindex(out.index).astype(float)
    out["domains"] = _domains_str(out, "in_")
    out = out.reset_index()
    out = out.sort_values("item").reset_index(drop=True)
    n_rows = {dn: int(out[f"in_{dn}"].sum()) for dn in DOMAINS}
    for dn in DOMAINS:
        if n_rows[dn] != design[dn]["n"]:
            fail(f"draw-s1: membership count {dn} {n_rows[dn]} != drawn {design[dn]['n']}")
    if out["item"].isin(s0_set).any() and out.loc[out["item"].isin(s0_set), "in_R1"].any():
        fail("draw-s1: an S0 link is in R1")
    design["unique_links"] = len(out)
    design["overlaps"] = {"R1&A1": int((out["in_R1"] & out["in_A1"]).sum()),
                          "R1&M1": int((out["in_R1"] & out["in_M1"]).sum()),
                          "A1&M1": int((out["in_A1"] & out["in_M1"]).sum()),
                          "S0 links in A1 or M1 (allowed)": int(out["item"].isin(s0_set).sum())}
    print(f"[draw-s1] R1 {design['R1']['n']}, A1 {design['A1']['n']} ({design['A1']['concepts']} concepts), "
          f"M1 {design['M1']['n']}; unique links {len(out)}; overlaps {design['overlaps']}")
    return out, design


def attach_text(df, edges):
    """Frozen inputs exactly as sample_s0.build_and_save: verify every link in the graph, then textsource."""
    import duckdb
    import textsource as T
    df = df.copy()
    E = "read_parquet('" + Path(edges).as_posix().replace("'", "''") + "')"
    n_in = duckdb.connect().execute(
        f"SELECT count(*) FROM {E} WHERE doc || '|' || concept IN (SELECT unnest(?::VARCHAR[]))",
        [df["item"].tolist()]).fetchone()[0]
    if n_in != len(df):
        fail(f"S1: {len(df) - n_in} sampled links are not in the graph")
    papers, missing = T.fetch_papers(df["doc"].unique().tolist())
    cinfo, _ = T.fetch_concept_info(df["concept"].unique().tolist(), C.CACHE / "wikidata_cache.json")
    states, fl = [], []
    for d, c in zip(df["doc"], df["concept"]):
        s, f = T.prepare_input(papers.get(d), cinfo[c])
        p = papers.get(d) or {}
        f.update({k: p.get(k) for k in ("abs_tokens", "abs_gaps", "abs_collisions")})
        states.append(json.dumps(s, ensure_ascii=False) if s else None)
        fl.append(f)
    df["state"] = states
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(fl)], axis=1)
    return df, {"papers_missing": len(missing)}


def save_s1(df, design):
    _same_keys(df["item"], df["item"], "S1")
    if df["state"].isna().sum() != int(df["no_input"].sum()):
        fail("S1: state/no_input mismatch")
    for dn in DOMAINS:
        sub = df[df[f"in_{dn}"]]
        design[dn]["no_input"] = int(sub["no_input"].sum())
        design[dn]["no_abstract"] = int((~sub["has_abstract"].astype(bool)).sum())
    design["no_input_total"] = int(df["no_input"].sum())
    C.SAMPLES.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.SAMPLES / "S1.parquet", index=False)
    (C.SAMPLES / "S1_design.json").write_text(json.dumps(design, indent=1, ensure_ascii=False), encoding="utf8")
    write_s1_design(design)
    print(f"[draw-s1] saved {len(df)} links -> {C.SAMPLES / 'S1.parquet'}")


def write_s1_design(design):
    rows = [{"domain": dn, "frame": design[dn]["frame"], "n": design[dn]["n"],
             "incl_prob": f"{design[dn]['p']:.6g}" if "p" in design[dn]
             else f"per concept: min({design['A1']['cap']}, n_c) / n_c",
             "no_input": design[dn]["no_input"], "no_abstract": design[dn]["no_abstract"]} for dn in DOMAINS]
    pd.DataFrame(rows).to_csv(C.SAMPLES / "S1_design.csv", index=False)
    L = [f"# S1 design as drawn ({_now()}, seed {C.SEED})", "", _md(pd.DataFrame(rows)), "",
         f"Unique links: {design['unique_links']}; overlaps (kept as memberships of one link): {design['overlaps']}.",
         f"Edges: {design['n_edges']:,}. R1 frame excludes the {design['s0_excluded']} S0 links "
         f"(listed in S1_excluded_S0.csv); S0 links among the first {design['R1']['n']} hash ranks of all links "
         f"(drawn into R1 had S0 not been excluded; replaced by the next ranks): "
         f"{len(design['R1']['s0_links_displaced'])}.",
         f"A1: {design['A1']['concepts']} AI concepts with links; zero-link concepts not sampled: "
         f"{design['A1']['zero_link_concepts_not_sampled']}; concepts with fewer than "
         f"{design['A1']['cap']} links: {design['A1']['concepts_below_cap']}.",
         f"no_input links (kept, never sent to a model): {design['no_input_total']}."]
    _write(C.SAMPLES / "S1_design.md", "\n".join(L) + "\n")


def draw_s1(edges=None, force=False):
    edges = Path(edges or C.EDGES)
    if (C.SAMPLES / "S1.parquet").exists() and not force:
        fail(f"{C.SAMPLES / 'S1.parquet'} exists; refusing to redraw (use --force deliberately)")
    s0 = load_sample("S0")
    ai = pd.read_parquet(C.FRAMES / "ai_frame.parquet")
    remap = pd.read_parquet(C.FRAMES / "remap_surviving.parquet")
    links, design = draw_s1_links(edges, s0["item"].tolist(), ai, remap)
    pd.DataFrame({"item": s0["item"], "stratum": s0["stratum"], "displaced_from_R1": s0["item"].isin(
        design["R1"]["s0_links_displaced"])}).to_csv(C.SAMPLES / "S1_excluded_S0.csv", index=False)
    df, info = attach_text(links, edges)
    design.update(info)
    save_s1(df, design)
    return df


# --------------------------------------------------------------------------- 4. main (paid; dry run default)
def load_frozen():
    fr = _load_json(C.RUNS / "panel_frozen.json", "frozen panel (run 'select')")
    if not fr.get("models"):
        fail(f"the frozen panel has no models (fallback {fr.get('fallback')}): SPEC §7.3 reference-only estimation by "
             "expanding S2 to an SRS per domain is not implemented here")
    return fr


def main_phase(go=False, rerun_errors=False):
    from run import payload_builder
    fr = load_frozen()
    models = fr["models"]
    if C.prompt_sha256() != fr["prompt_sha256"]:
        fail("prompt wording changed since the panel was frozen (prompt_sha256 differs); refusing")
    if C.PROVIDER_PREFS != fr["provider_prefs"]:
        fail("provider preferences changed since the panel was frozen; refusing")
    f = _load_json(C.RUNS / "preflight_findings.json", "preflight findings")
    miss = [m for m in models if m not in f.get("models", {})]
    if miss:
        fail(f"no preflight findings for {miss}")
    cpt = f.get("chars_per_token") or dc.DEFAULT_CHARS_PER_TOKEN
    cm = {m: dc.CostModel(chars_per_token=cpt, web_searches=f["models"][m]["web_searches"]) for m in models}
    s1 = load_sample("S1")
    send = s1[s1["state"].notna()]
    print(f"[main] S1 {len(s1)} links: {len(send)} sent, {len(s1) - len(send)} no_input counted separately")
    phase, cap = "main", C.PHASE_CAPS["main"]
    if rerun_errors:
        W, _ = panel_outcomes(s1, fr, rerun=False)
        err = W.index[(W[models] == "error").any(axis=1)].tolist()
        if not err:
            print("[main] no error outcomes: nothing to re-run")
            return None
        send = send[send["item"].isin(err)]
        spent = _load_json(C.RUNS / "main.summary.json", "main summary").get("spend_phase", 0.0)
        phase, cap = "main_rerun", max(0.0, C.PHASE_CAPS["main"] - spent)
        print(f"[main] re-run of {len(send)} links with an error outcome (all panel models; only the error "
              f"outcomes are replaced); phase cap = main cap - main spend = ${cap:.4f}")
    items = [{"item": r.item, "state": json.loads(r.state)} for r in send.itertuples()]
    return dc.run_phase(phase, models, items, payload_builder({0: C.LABELS}), C.QUESTION_KEY, C.LABELS, 1, C.RUNS,
                        _prices(), C.GLOBAL_CAP, cap, dry_run=not go, cost_model=cm, max_key_limit=C.KEY_LIMIT_MAX)


# --------------------------------------------------------------------------- 5. draw-s2 (SPEC §5.3, §8.1)
def panel_outcomes(s1, fr, rerun=True, allow_no_rerun=False):
    """items (sendable S1) x panel models outcome table of main run 0, with the one re-run of errors applied."""
    models = fr["models"]
    send = s1[s1["state"].notna()]
    res = load_results("main")
    if set(res["model"]) != set(models):
        fail(f"main results models {sorted(set(res['model']))} != frozen panel {sorted(models)}")
    if set(res["run"]) != {0}:
        fail(f"main results have runs {sorted(set(res['run']))}, expected only 0")
    W = outcome_matrix(res, models, send["item"], 0)
    info = {"main_rows": len(res), "main_status": {k: int(v) for k, v in res["status"].value_counts().items()},
            "replaced_by_rerun": 0, "errors_left": 0, "journal_checked": bool(res.attrs.get("journal_checked")),
            "snapshots": {m: sorted(set(res.loc[(res["model"] == m) & (res["model_snapshot"] != ""), "model_snapshot"]))
                          for m in models}}
    if not rerun:
        return W, info
    n_err = int((W[models] == "error").to_numpy().sum())
    rr_p = C.RUNS / "main_rerun.results.csv"
    if rr_p.exists():
        rr = load_results("main_rerun")
        extra = set(rr["item"]) - set(send["item"])
        if extra:
            fail(f"main_rerun has {len(extra)} items not in S1, e.g. {_examples(extra)}")
        for m in models:
            g = rr[(rr["model"] == m) & (rr["run"] == 0)].set_index("item")["outcome"]
            errs = W.index[W[m] == "error"]
            uncovered = set(errs) - set(g.index)
            if uncovered:
                fail(f"main_rerun does not cover {len(uncovered)} error outcomes of {m}, e.g. {_examples(uncovered)}")
            W.loc[errs, m] = g.reindex(errs).to_numpy()
            info["replaced_by_rerun"] += len(errs)
    elif n_err and not allow_no_rerun:
        fail(f"main has {n_err} error outcomes and no re-run (SPEC §8.1): run 'python run.py main --rerun-errors --go' "
             "or pass --no-rerun to treat them as no vote now")
    info["errors_left"] = int((W[models] == "error").to_numpy().sum())
    return W, info


def s1_verdicts(s1, fr, allow_no_rerun=False):
    models = fr["models"]
    W, info = panel_outcomes(s1, fr, allow_no_rerun=allow_no_rerun)
    v = st.panel_verdicts(W, models)
    keep = ["item", "doc", "concept", "domains"] + [f"{p}_{dn}" for dn in DOMAINS for p in ("in", "p")] + \
           ["has_abstract", "no_input", "state"]
    miss = [c for c in keep if c not in s1.columns]
    if miss:
        fail(f"S1 lacks columns {miss}")
    V = s1[keep].copy()
    out = W.rename(columns={m: f"out:{m}" for m in models})
    out["verdict"] = v
    V = V.merge(out, left_on="item", right_index=True, how="left", validate="one_to_one")
    V.loc[V["state"].isna(), "verdict"] = NO_INPUT
    if V["verdict"].isna().any():
        fail(f"{int(V['verdict'].isna().sum())} S1 links without a verdict")
    for dn in DOMAINS:
        if not ((V[f"in_{dn}"] & V[f"p_{dn}"].between(0, 1, inclusive="right"))
                | (~V[f"in_{dn}"] & V[f"p_{dn}"].isna())).all():
            fail(f"S1 membership/probability columns of {dn} are inconsistent")
    if not (V["domains"] == _domains_str(V, "in_")).all():
        fail("S1 'domains' column disagrees with the membership flags")
    if (V["domains"] == "").any():
        fail("S1 has links without a domain")
    return V, info


def draw_s2(annotators=(), force=False, allow_no_rerun=False):
    annotators = list(annotators)
    if len(annotators) != 2 or annotators[0] == annotators[1]:
        fail("draw-s2: give --annotators MAIN,SECOND (two different people; SECOND double-labels 20%)")
    a, b = annotators
    sheet_paths = [C.REFERENCE_LABELS / f"S2_{a}.xlsx", C.REFERENCE_LABELS / f"S2double_{b}.xlsx"]
    existing = [p for p in sheet_paths if p.exists()]
    if existing:
        fail(f"S2 sheets already exist {existing}: they may hold labels. Move them away by hand to redraw.")
    if (C.SAMPLES / "S2.parquet").exists() and not force:
        fail(f"{C.SAMPLES / 'S2.parquet'} exists; refusing to redraw (use --force deliberately)")
    fr = load_frozen()
    s1 = load_sample("S1")
    V, info = s1_verdicts(s1, fr, allow_no_rerun)
    C.SAMPLES.mkdir(parents=True, exist_ok=True)
    V.drop(columns=["state"]).to_parquet(C.SAMPLES / "S1_verdicts.parquet", index=False)

    design, long = [], []
    for dn in DOMAINS:
        pop = V[V[f"in_{dn}"]]
        for cell in CELLS:
            P = pop[pop["verdict"] == cell]
            target = C.S2_CELLS[dn][cell]
            keys = [rkey("S2", dn, cell, i) for i in P["item"]]
            take = P.assign(k=keys).sort_values("k").head(min(target, len(P)))
            prob = len(take) / len(P) if len(P) else float("nan")
            design.append({"domain": dn, "cell": cell, "N_h": len(P), "target": target, "n_h": len(take),
                           "incl_prob": prob, "whole_cell": len(take) == len(P)})
            long.append(pd.DataFrame({"item": take["item"], "dom": dn, "p": prob}))
        design.append({"domain": dn, "cell": NO_INPUT, "N_h": int((pop["verdict"] == NO_INPUT).sum()), "target": 0,
                       "n_h": 0, "incl_prob": 0.0, "whole_cell": False})
    long = pd.concat(long, ignore_index=True)
    S2 = V[V["item"].isin(long["item"])][["item", "doc", "concept", "verdict", "has_abstract", "state"]].copy()
    for dn in DOMAINS:
        g = long[long["dom"] == dn].set_index("item")["p"]
        S2[f"s2_in_{dn}"] = S2["item"].isin(g.index)
        S2[f"s2_p_{dn}"] = S2["item"].map(g).astype(float)
    S2["s2_domains"] = _domains_str(S2, "s2_in_")
    if S2["state"].isna().any():
        fail("internal: a no_input link was drawn into S2")
    k = math.ceil(C.S2_DOUBLE_SHARE * len(S2))
    dbl = set(sorted(S2["item"], key=lambda i: rkey("S2double", i))[:k])
    S2["double"] = S2["item"].isin(dbl)
    S2 = S2.sort_values("item").reset_index(drop=True)
    dz = pd.DataFrame(design)
    for r in dz.itertuples():
        if r.cell != NO_INPUT and int(S2[f"s2_in_{r.domain}"][S2["verdict"] == r.cell].sum()) != r.n_h:
            fail(f"internal: S2 cell {r.domain}/{r.cell} count mismatch")
    S2.to_parquet(C.SAMPLES / "S2.parquet", index=False)
    dz.to_csv(C.SAMPLES / "S2_design.csv", index=False)
    meta = {"created": _now(), "annotator": a, "double_annotator": b, "n_items": len(S2), "n_double": len(dbl),
            "outcomes": info, "panel": fr["models"]}
    (C.SAMPLES / "S2_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf8")
    sheets.export(S2[["item", "state"]], "S2", a, C.REFERENCE_LABELS, C.SEED)
    sheets.export(S2.loc[S2["double"], ["item", "state"]], "S2double", b, C.REFERENCE_LABELS, C.SEED)
    print(f"[draw-s2] verdicts {V['verdict'].value_counts().to_dict()}; S2 {len(S2)} links "
          f"({len(long)} cell memberships), double-labelled {len(dbl)}")
    print(dz.to_string(index=False))
    return S2, dz


# --------------------------------------------------------------------------- 6. estimate (SPEC §8)
def _est_row(name, r):
    return {"set": name, "n S1": r["n_s1"], "n S2": r["n_s2"], "conditional": _ci(r["conditional"]),
            "lower (full frame)": _ci(r["lower"]), "upper (full frame)": _ci(r["upper"]),
            "assessable share": r.get("assessable_share", float("nan")),
            "no_input share": r.get("no_input_share", float("nan"))}


def estimate(annotators=(), n_boot=None, allow_no_rerun=False, s2_labels=None):
    n_boot = n_boot or C.N_BOOT
    annotators = list(annotators)
    if len(annotators) != 2:
        fail("estimate: give --annotators MAIN,SECOND as used for draw-s2")
    a, b = annotators
    meta = _load_json(C.SAMPLES / "S2_meta.json", "S2 meta (run draw-s2)")
    if (meta["annotator"], meta["double_annotator"]) != (a, b):
        fail(f"S2 was exported for {meta['annotator']},{meta['double_annotator']}, not {a},{b}")
    integ = []                                                      # (hand-off, check, count/detail)

    def log(stage, what, value):
        integ.append({"hand-off": stage, "check": what, "value": value})

    fr = load_frozen()
    design1 = _load_json(C.SAMPLES / "S1_design.json", "S1 design")
    s1 = load_sample("S1")
    for dn in DOMAINS:
        n = int(s1[f"in_{dn}"].sum())
        if n != design1[dn]["n"]:
            fail(f"S1 {dn} has {n} links, the design record says {design1[dn]['n']}")
        log("frame → sample", f"{dn}: frame {design1[dn]['frame']:,}, drawn {n}", "ok")
    log("frame → sample", f"unique links {len(s1)}, overlaps {design1['overlaps']}", "ok")
    log("frame → sample", f"S0 links excluded from R1: {design1['s0_excluded']}", "ok")
    for dn in DOMAINS:
        sub = s1[s1[f"in_{dn}"]]
        log("sample → text", f"{dn}: no_input {int(sub['no_input'].sum())}, no abstract "
            f"{int((~sub['has_abstract'].astype(bool)).sum())}", "ok")

    V, info = s1_verdicts(s1, fr, allow_no_rerun)
    saved = pd.read_parquet(C.SAMPLES / "S1_verdicts.parquet")
    _same_keys(V["item"], saved["item"], "S1 verdicts (saved at draw-s2) vs S1")
    if not (saved.set_index("item")["verdict"].reindex(V["item"]).to_numpy() == V["verdict"].to_numpy()).all():
        fail("panel verdicts recomputed now differ from those used to draw S2 (results changed after draw-s2)")
    n_send = int(s1["state"].notna().sum())
    for m in fr["models"]:
        log("sample → model outcomes", f"{m}: {n_send} sendable links, {n_send} outcomes "
            f"{V[f'out:{m}'].value_counts().to_dict()}", "ok")
    log("sample → model outcomes", f"main status counts {info['main_status']}; errors replaced by the re-run "
        f"{info['replaced_by_rerun']}; errors left (no vote) {info['errors_left']}; "
        f"journal cross-checked: {info['journal_checked']}", "ok")
    log("model outcomes → verdicts", f"{len(V)} links, verdicts {V['verdict'].value_counts().to_dict()}", "ok")
    drift = {m: s for m, s in info["snapshots"].items()
             if set(s) - set(fr.get("snapshots_seen_in_selection", {}).get(m, {}))}
    log("model outcomes → verdicts", f"snapshots not seen in selection: {drift or 'none'}",
        "DRIFT" if drift else "ok")

    S2 = load_sample("S2")
    dz = pd.read_csv(C.SAMPLES / "S2_design.csv")
    vmap = dict(zip(V["item"], V["verdict"]))
    notin = [i for i in S2["item"] if i not in vmap]
    if notin:
        fail(f"S2 has {len(notin)} links not in S1, e.g. {_examples(notin)}")
    if (S2["item"].map(vmap) != S2["verdict"]).any():
        fail("S2 verdicts differ from the S1 verdicts")
    for r in dz.itertuples():
        if r.cell == NO_INPUT:
            continue
        nv = int(((V[f"in_{r.domain}"]) & (V["verdict"] == r.cell)).sum())
        ns = int((S2[f"s2_in_{r.domain}"] & (S2["verdict"] == r.cell)).sum())
        if nv != r.N_h or ns != r.n_h:
            fail(f"S2 design {r.domain}/{r.cell}: N_h {r.N_h} vs S1 {nv}, n_h {r.n_h} vs S2 {ns}")
        log("verdicts → S2", f"{r.domain}/{r.cell}: N_h {r.N_h}, target {r.target}, drawn {r.n_h}", "ok")

    states = dict(zip(S2["item"], S2["state"]))
    if s2_labels:
        # Reference labels from two LLM judges on ALL of S2, adjudicated (judges.py adjudicate S2 ...)
        lf = pd.read_parquet(s2_labels)
        _same_keys(set(S2["item"]), lf["item"], f"S2 reference labels ({Path(s2_labels).name}) vs S2")
        if not lf["final_label"].isin(C.LABELS).all():
            fail(f"{Path(s2_labels).name}: invalid final labels {sorted(set(lf['final_label']) - set(C.LABELS))}")
        hl = dict(zip(lf["item"], lf["final_label"]))
        ag = agreement(lf["label_1"], lf["label_2"])
        log("S2 → labels", f"{Path(s2_labels).name}: {len(S2)} links, {len(lf)} final labels "
            f"{lf['final_label'].value_counts().to_dict()}; adjudicated {int(lf['adjudicated'].sum())}", "ok")
        agreement_title = "Agreement of the two reference judges on all of S2 (before adjudication)"
    else:
        la = import_sheet("S2", a, set(S2["item"]), states)
        lb = import_sheet("S2double", b, set(S2.loc[S2["double"], "item"]), states)
        log("S2 → labels", f"S2_{a}: {len(S2)} rows out, {len(la)} labels back {la['answer'].value_counts().to_dict()}", "ok")
        log("S2 → labels", f"S2double_{b}: {int(S2['double'].sum())} rows out, {len(lb)} labels back", "ok")
        hl = dict(zip(la["item"], la["answer"]))
        dd = lb.merge(la[["item", "answer"]], on="item", suffixes=("_2", "_1"), validate="one_to_one")
        ag = agreement(dd["answer_1"], dd["answer_2"])
        agreement_title = "Reference-label agreement on the double-labelled part of S2 (before any reconciliation)"
    S2["reference_label"] = S2["item"].map(hl)

    s1_long = pd.concat([V[V[f"in_{dn}"]].assign(domain=dn) for dn in DOMAINS], ignore_index=True)
    s2_long = pd.concat([S2[S2[f"s2_in_{dn}"]].assign(domain=dn) for dn in DOMAINS], ignore_index=True)
    res, rows, details = {}, [], []
    for dn in ("R1", "M1"):
        r = st.two_phase_estimate(s1_long, s2_long, dn, "verdict", "reference_label", n_boot=n_boot, seed=C.SEED,
                                  domain_col="domain", id_col="item")
        if r["n_s1"] != int(V[f"in_{dn}"].sum()) or r["n_s2"] != int(S2[f"s2_in_{dn}"].sum()):
            fail(f"estimate {dn}: estimator used {r['n_s1']}/{r['n_s2']} links, files have "
                 f"{int(V[f'in_{dn}'].sum())}/{int(S2[f's2_in_{dn}'].sum())}")
        log("labels → estimates", f"{dn}: n S1 {r['n_s1']}, n S2 {r['n_s2']}", "ok")
        res[dn] = r
        rows.append(_est_row(dn, r))
        details.append((dn, r))
        for ha in (True, False):
            a1_ = s1_long[s1_long["has_abstract"].astype(bool) == ha]
            a2_ = s2_long[s2_long["has_abstract"].astype(bool) == ha]
            name = f"{dn}, {'with' if ha else 'without'} abstract"
            try:
                rr = st.two_phase_estimate(a1_, a2_, dn, "verdict", "reference_label", n_boot=n_boot, seed=C.SEED,
                                           domain_col="domain", id_col="item")
                rows.append(_est_row(name, rr))
                res[name] = rr
            except ValueError as e:
                rows.append({"set": name, "n S1": int((a1_["domain"] == dn).sum()),
                             "n S2": int((a2_["domain"] == dn).sum()), "conditional": f"not estimable: {e}"})

    # A1: per-concept verdict counts -> link-weighted aggregate (two-phase), and flags
    ai = pd.read_parquet(C.FRAMES / "ai_frame.parquet")
    ai_l = ai[ai["n_links"] > 0]
    A = V[V["in_A1"]]
    pc = pd.crosstab(A["concept"], A["verdict"]).reindex(columns=CELLS + [NO_INPUT], fill_value=0)
    _same_keys(ai_l["concept"], pc.index, "A1 concepts vs AI frame concepts with links")
    pc = pc.reset_index().merge(ai_l[["concept", "name", "n_links"]], on="concept", how="left", validate="one_to_one")
    pc["n"] = pc[CELLS].sum(1)
    pc["n_sampled"] = pc["n"] + pc[NO_INPUT]
    a2 = s2_long[s2_long["domain"] == "A1"]
    wa = st.weighted_ai_precision(pc, n_boot=n_boot, seed=C.SEED, s2=a2, verdict_col="verdict", reference_col="reference_label",
                                  n_links_col="n_links", resample_concepts=False)
    wa_sp = st.weighted_ai_precision(pc, n_boot=n_boot, seed=C.SEED, s2=a2, verdict_col="verdict", reference_col="reference_label",
                                     n_links_col="n_links", resample_concepts=True)
    if wa["n_concepts"] != len(ai_l):
        fail("A1 aggregate did not use every AI concept")
    log("labels → estimates", f"A1: {wa['n_concepts']} concepts, {int(pc['n_sampled'].sum())} S1 links, "
        f"{len(a2)} S2 links", "ok")
    for nm, w in (("A1 aggregate (link-weighted; design-based)", wa),
                  ("A1 aggregate (link-weighted; concepts resampled, super-population)", wa_sp)):
        rows.append({"set": nm, "n S1": int(pc["n_sampled"].sum()), "n S2": len(a2), "conditional": _ci(w["conditional"]),
                     "lower (full frame)": _ci(w["lower"]), "upper (full frame)": _ci(w["upper"])})
    fl = st.concept_flags(pc, "n", "wrong")
    fl = fl.sort_values(["p_value", "concept"]).reset_index(drop=True)
    cand = fl[fl["flag"]].head(C.FLAG_CONFIRM_MAX)

    # ---- write
    est_tab = pd.DataFrame(rows).fillna("")
    L = [f"# Estimates ({_now()})", "",
         f"Panel: {', '.join(fr['models'])} (fallback {fr['fallback']}). Bootstrap {n_boot} resamples, 95% percentile "
         "intervals (nested: S1 within the domain, then S2 within each cell).",
         "**Conditional** = precision among links whose text the reference labellers could assess (reference cannot_tell and no_input "
         "removed). **Lower / upper (full frame)** = reference cannot_tell and no_input counted as wrong / as correct.",
         "Rows split by abstract are domain estimates within the subgroup (S2 within a cell is a simple random "
         "sample, so its subgroup part is one of the subgroup's cell).", "",
         _md(est_tab), "", "## Two-phase details", ""]
    for dn, r in details:
        cells = pd.DataFrame([{"cell": c, "N_h": r["N_h"][c], "W_h": r["W_h"][c], "n_h": r["n_h"].get(c, "–")}
                              for c in CELLS + [NO_INPUT]])
        L += [f"**{dn}**", "", _md(cells), "", _md(r["p_h"], index=True), "",
              _md(r["s2_label_counts"], index=True), ""] + [f"- warning: {w}" for w in r["warnings"]] + [""]
    L += ["**A1** cell proportions (shared across concepts):", "", _md(wa["p_h"], index=True), "",
          f"## {agreement_title}", "",
          _agreement_md("S2 double labels", [("S2 double", ag)]), "",
          ("The estimates use the final reference labels: two judges on every S2 link, disagreements adjudicated by a third (" + Path(s2_labels).name + ")." if s2_labels else "The estimates use the main annotator's labels.")]
    _write(C.RESULTS / "estimates.md", "\n".join(L) + "\n")
    _write(C.REFERENCE_LABELS / "S2_agreement.json", json.dumps(_agreement_json(ag), indent=1))
    show = fl[["concept", "name", "n_links", "n_sampled", "n", "correct", "wrong", "unresolved", NO_INPUT, "error_rate",
               "p_value", "p_bh", "p_rank", "flag"]]
    show.to_csv(C.RESULTS / "flags_per_concept.csv", index=False)
    F = [f"# Per-concept flags (exploratory, SPEC §8.3) ({_now()})", "",
         f"Panel-wrong links out of n per AI concept (n = sampled links with text; no_input listed separately). "
         f"One-sided exact binomial test of H0: error <= {C.FLAG_H0_ERROR}, Benjamini–Hochberg at q = {C.FLAG_BH_Q} "
         f"across {len(fl)} concepts. Flagged concepts are **candidates**, not findings.", "",
         f"Flagged: {int(fl['flag'].sum())}. Candidates for confirmation (up to {C.FLAG_CONFIRM_MAX}, by p-value): "
         f"{len(cand)}.", "", "## Candidates for confirmation", "",
         _md(cand[["p_rank", "concept", "name", "n", "wrong", "error_rate", "p_value", "p_bh"]]) if len(cand) else "(none)",
         "", f"All concepts: results/flags_per_concept.csv. Top 30 by p-value:", "",
         _md(show.head(30).drop(columns=["concept"]))]
    _write(C.RESULTS / "flags.md", "\n".join(F) + "\n")
    log("estimates", f"flags: {int(fl['flag'].sum())} flagged, {len(cand)} candidates", "ok")
    I = [f"# Integrity: reconciliation by key at every hand-off ({_now()})", "",
         "Every reconciliation below passed (on any missing, extra or duplicated key the pipeline stops instead). "
         "A snapshot not seen in selection is reported as DRIFT and is not fatal.", "",
         _md(pd.DataFrame(integ))]
    if (C.REFERENCE_LABELS / "S0_final.parquet").exists():
        s0f = pd.read_parquet(C.REFERENCE_LABELS / "S0_final.parquet")
        I += ["", f"S0: {len(s0f)} items with exactly one final label {s0f['final_label'].value_counts().to_dict()}; "
              f"panel frozen from selection results sha256 {fr.get('inputs', {}).get('selection.results.csv', '')[:12]}."]
    _write(C.RESULTS / "integrity.md", "\n".join(I) + "\n")
    est_json = {k: {kk: vv for kk, vv in v.items() if kk in ("conditional", "lower", "upper", "n_s1", "n_s2",
                                                             "assessable_share", "no_input_share", "N_h", "n_h")}
                for k, v in res.items()}
    est_json["A1"] = {k: wa[k] for k in ("conditional", "lower", "upper", "n_concepts", "n_links")}
    est_json["A1_superpopulation"] = {k: wa_sp[k] for k in ("conditional", "lower", "upper")}
    (C.RESULTS / "estimates.json").write_text(json.dumps(est_json, indent=1), encoding="utf8")
    return {"estimates": res, "A1": wa, "flags": fl, "candidates": cand, "agreement": ag, "integrity": integ}


# --------------------------------------------------------------------------- CLI dispatch (from run.py)
def cli(a):
    # Errors propagate to run.py, where logsetup.run_logged writes the traceback and a how-to-fix hint.
    ann = [x for x in (a.annotators or "").split(",") if x]
    if a.cmd == "reference_labels":
        reference_labels(a.arg or "S0", ann, a.adjudicator)
    elif a.cmd == "select":
        r = select(force=a.force, n_boot=a.n_boot)
        if not r["size_ok"]:
            print("!!! select stopped: S0 is too small for model selection (SPEC §5.1); extend S0 first. Exit code 2.")
            return 2
    elif a.cmd == "draw-s1":
        draw_s1(a.edges, force=a.force)
    elif a.cmd == "main":
        r = main_phase(go=a.go, rerun_errors=a.rerun_errors)
        if a.go and isinstance(r, dict) and r.get("complete") is False:
            print("!!! main: INCOMPLETE - some requests have no final outcome. How to fix: run the same command "
                  "again; only the missing requests are sent, nothing is paid twice.")
            return 3
    elif a.cmd == "draw-s2":
        draw_s2(ann, force=a.force, allow_no_rerun=a.no_rerun)
    elif a.cmd == "estimate":
        estimate(ann, n_boot=a.n_boot, allow_no_rerun=a.no_rerun, s2_labels=getattr(a, "s2_labels", None))
    return 0
