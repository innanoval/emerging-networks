"""Paid phases of the link-validation study (SPEC v0.2 §6, §9). Everything is a DRY RUN unless --go is given.

  python run.py preflight          # pilot set P (10 links) x 8 candidates; writes runs/preflight_findings.json
  python run.py preflight --go
  python run.py selection [--go]   # S0 (200 links) x models that passed the preflight x 3 runs
  python run.py sheets S0 --annotators anna,boris      # blind annotation sheets (free)
  python run.py status <phase>     # read-only reconciliation of a phase

Analysis commands (phases.py; see its docstring):
  python run.py reference_labels S0 --annotators anna,boris [--adjudicator cara]
  python run.py select [--force] [--n-boot N]
  python run.py draw-s1 [--edges PATH] [--force]
  python run.py main [--rerun-errors] [--go]
  python run.py draw-s2 --annotators ann,dbl [--no-rerun] [--force]
  python run.py estimate --annotators ann,dbl [--n-boot N] [--no-rerun]

Before any paid phase, keyguard.py checks OpenRouter's usage counter: total study spend since the first paid
phase plus the phase's cap must stay within config.STUDY_CAP ($10). The key is read from the Windows user
environment if it is not in the process environment.
"""
import argparse
import json
import sys

import pandas as pd

import config as C
import decisions_client as dc
import keyguard  # noqa: F401  (wraps dc.run_phase with the study-level spending guard for every phase)
import sheets

PRICES_CACHE = C.CACHE / "decision_prices.json"
FINDINGS = C.RUNS / "preflight_findings.json"


def load_items(set_name):
    df = pd.read_parquet(C.SAMPLES / f"{set_name}.parquet")
    n_all = len(df)
    sendable = df[df["state"].notna()]
    if len(sendable) != n_all:
        print(f"[{set_name}] {n_all - len(sendable)} no_input links are counted separately and not sent")
    items = [{"item": r.item, "state": json.loads(r.state)} for r in sendable.itertuples()]
    assert len({i["item"] for i in items}) == len(items)
    return items


def payload_builder(order_by_run):
    def build(model, item, run):
        return dc.build_request(model, item["state"], C.QUESTION_KEY, C.INSTRUCTIONS, C.CRITERIA,
                                order_by_run[run], provider=C.PROVIDER_PREFS)
    return build


def common(models, items, runs, build, cost_model):
    return dict(models=models, items=items, build_payload=build, question_key=C.QUESTION_KEY, labels=C.LABELS,
                runs=runs, out_dir=C.RUNS, prices=dc.fetch_prices(PRICES_CACHE), global_cap=C.GLOBAL_CAP,
                cost_model=cost_model, max_key_limit=C.KEY_LIMIT_MAX)


def incomplete(summary, phase):
    """True (and an explanation) if a paid phase ended with keys that have no final outcome."""
    if isinstance(summary, dict) and summary.get("complete") is False:
        n = len(summary.get("incomplete") or [])
        print(f"!!! {phase}: INCOMPLETE - {n} request(s) have no final outcome (e.g. repeated rate limits).")
        print(f"!!! How to fix: run the same command again (python run.py {phase} --go); only the missing "
              f"requests are sent, nothing is paid twice. Details: runs/{phase}.results.csv (status INCOMPLETE).")
        return True
    return False


def preflight(go):
    C.RUNS.mkdir(parents=True, exist_ok=True)
    items = load_items("P")
    models = list(C.CANDIDATES)
    print(f"prompt sha256 {dc.payload_sha256({'p': C.prompt_sha256()})[:12]} (wording hash {C.prompt_sha256()[:12]})")
    # worst case: every model searches the web once per request; the findings decide this for later phases
    s = dc.run_phase("preflight", phase_cap=C.PHASE_CAPS["preflight"], dry_run=not go,
                     **common(models, items, 1, payload_builder({0: C.LABELS}), dc.CostModel(web_searches=1)))
    if go:
        if incomplete(s, "preflight"):
            return 3
        analyse_preflight(s)
    return 0


def analyse_preflight(summary):
    prices = dc.fetch_prices(PRICES_CACHE)
    res = pd.read_csv(C.RUNS / "preflight.results.csv")
    out, lines = {}, ["| Model | ok | refusal | error | cost $ | cost / token cost | snapshot | provider |",
                      "|---|---:|---:|---:|---:|---:|---|---|"]
    for m, g in res.groupby("model"):
        p = dc.model_price(prices, m)
        ok = g[g["status"] == "ok"]
        token_cost = (ok["input_tokens"].fillna(0) * p["prompt"]).sum()
        ratio = ok["cost"].sum() / token_cost if token_cost > 0 else None
        searched = ratio is not None and ratio > 1.3          # cost well above input tokens => extra charges
        passed = len(ok) >= 8 and not g["status"].isin(["error_final", "stopped_model"]).any()
        out[m] = {"passed": bool(passed), "n_ok": int(len(ok)), "web_searches": 1 if (searched or ratio is None) else 0,
                  "cost_ratio": ratio, "snapshots": sorted(g["model_snapshot"].dropna().unique().tolist()),
                  "providers": sorted(g["provider"].dropna().unique().tolist()),
                  "labels_diag": dict(zip(g["item"], g["label"])),
                  "statuses": g["status"].value_counts().to_dict()}
        lines.append(f"| {m} | {len(ok)} | {(g['status'] == 'refusal').sum()} | {(~g['status'].isin(['ok', 'refusal'])).sum()} "
                     f"| {g['cost'].sum():.5f} | {ratio if ratio is None else round(ratio, 2)} | "
                     f"{', '.join(out[m]['snapshots'])} | {', '.join(out[m]['providers'])} |")
    try:
        cpt = dc.calibrate_chars_per_token([C.RUNS / "preflight.journal.jsonl"], min_records=20)
    except Exception as e:                       # too few records: keep the conservative default
        print("chars/token calibration not possible:", e)
        cpt = None
    FINDINGS.write_text(json.dumps({"chars_per_token": cpt, "models": out}, indent=1, ensure_ascii=False))
    (C.RESULTS).mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "preflight.md").write_text("# Preflight\n\n" + "\n".join(lines) + f"\n\nchars per token (calibrated): {cpt}\n",
                                           encoding="utf8")
    print("\n".join(lines))
    print("findings ->", FINDINGS)


def selection(go):
    if not FINDINGS.exists():
        sys.exit("run the preflight first (python run.py preflight --go)")
    f = json.loads(FINDINGS.read_text())
    models = [m for m, v in f["models"].items() if v["passed"]]
    dropped = [m for m in f["models"] if m not in models]
    print("models:", models, "| dropped at preflight:", dropped)
    cpt = f["chars_per_token"] or dc.DEFAULT_CHARS_PER_TOKEN
    cm = {m: dc.CostModel(chars_per_token=cpt, web_searches=f["models"][m]["web_searches"]) for m in models}
    order = {0: C.LABELS, 1: C.LABELS, 2: C.PERMUTED_ORDER}   # run 0 scored, 1 repeatability, 2 order sensitivity
    s = dc.run_phase("selection", phase_cap=C.PHASE_CAPS["selection"], dry_run=not go,
                     **common(models, load_items("S0"), 3, payload_builder(order), cm))
    return 3 if go and incomplete(s, "selection") else 0


def make_sheets(set_name, annotators):
    df = pd.read_parquet(C.SAMPLES / f"{set_name}.parquet")
    df = df[df["state"].notna()]
    for a in annotators:
        sheets.export(df[["item", "state"]], set_name, a, C.REFERENCE_LABELS, C.SEED)


PHASE_COMMANDS = ["reference_labels", "select", "draw-s1", "main", "draw-s2", "estimate"]   # implemented in phases.py

if __name__ == "__main__":
    ap = argparse.ArgumentParser(epilog="Analysis commands (phases.py): " + ", ".join(PHASE_COMMANDS))
    ap.add_argument("cmd", choices=["preflight", "selection", "sheets", "status"] + PHASE_COMMANDS)
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--go", action="store_true", help="actually send paid requests")
    ap.add_argument("--annotators", default="")
    ap.add_argument("--adjudicator", default=None, help="reference_labels: third person who adjudicates S0 disagreements")
    ap.add_argument("--force", action="store_true", help="select/draw-s1/draw-s2: overwrite a frozen panel or sample")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT, help="select/estimate: bootstrap resamples")
    ap.add_argument("--edges", default=None, help="draw-s1: edges parquet (default config.EDGES)")
    ap.add_argument("--rerun-errors", action="store_true", help="main: the one later re-run of error outcomes")
    ap.add_argument("--s2-labels", default=None, help="estimate: adjudicated S2 reference labels from the LLM judges "
                    "(reference_labels/S2_final.parquet) instead of reference sheets")
    ap.add_argument("--no-rerun", action="store_true", help="draw-s2/estimate: treat main errors as no vote without a re-run")
    a = ap.parse_args()

    def dispatch():
        if a.cmd in PHASE_COMMANDS:
            import phases
            return phases.cli(a)
        if a.cmd == "preflight":
            return preflight(a.go)
        elif a.cmd == "selection":
            return selection(a.go)
        elif a.cmd == "sheets":
            make_sheets(a.arg or "S0", [x for x in a.annotators.split(",") if x])
        elif a.cmd == "status":
            dc.reconcile(C.RUNS, a.arg)
        return 0

    import logsetup
    sys.exit(logsetup.run_logged(a.cmd, sys.argv[1:], dispatch))
