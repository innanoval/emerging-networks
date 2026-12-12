"""Summary of burst-layer sensitivity runs against the baseline in results/rq2_burst.

Per variant: cascade size, how often computer science bursts first, significant field orderings, rank
correlation of the burst field order with baseline and with uptake order, burst timing against uptake, and
the earliest and latest subfields. Writes results/robustness_burst/summary.csv and the log.
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results/rq2_burst"
VAR = ROOT / "results/robustness_burst"
VARIANTS = ["ep5", "ep20", "s57only", "s2only", "minsub20", "minsub50", "ai_union", "globald", "observed", "no_abstract", "late_records", "share02", "lin09"]


def load(d):
    s = json.loads((d / "summary.json").read_text())
    order = pd.read_csv(d / "field_burst_order.csv", dtype={"Unnamed: 0": str}).rename(columns={"Unnamed: 0": "field"}).set_index("field")
    se = pd.read_csv(d / "subfield_burst_precedence.csv", dtype={"source": str, "target": str})
    sig = se[se.q_bh < 0.05]
    bal = sig.groupby("source_name").size().sub(sig.groupby("target_name").size(), fill_value=0).sort_values()
    return s, order, bal


def main():
    bs, border, bbal = load(BASE)
    keep = border[border.concepts_bursting >= 10].median_lag_from_takeoff
    rows = []
    for name, d in [("baseline", BASE)] + [(v, VAR / v) for v in VARIANTS]:
        if not (d / "summary.json").exists():
            print("missing", name)
            continue
        s, order, bal = load(d)
        o = order[order.concepts_bursting >= 10].median_lag_from_takeoff
        common = keep.index.intersection(o.index)
        rho = spearmanr(keep[common], o[common]).correlation if len(common) > 3 else float("nan")
        rows.append(dict(variant=name, cascade=s["cascade_concepts"], cs_first=f"{s['cs_first_or_tied']}/{s['cs_any']}", cs_first_share=round(s["cs_first_or_tied"] / max(s["cs_any"], 1), 2),
                         cs_strict=s["cs_strictly_first"], field_sig=f"{s['field_sig']}/{s['field_tests']}", order_vs_base=round(rho, 2), order_vs_uptake=s["rho_burst_uptake"],
                         before_same_after=f"{s['burst_before_uptake']}/{s['burst_same']}/{s['burst_after_uptake']}", uptake_no_burst=s["uptake_without_burst"],
                         subfields=s["subfields_tested"], sub_sig=f"{s['subfield_sig']}/{s['subfield_tests']}",
                         earliest=", ".join(bal.iloc[::-1].head(3).index), latest=", ".join(bal.head(3).index)))
    t = pd.DataFrame(rows).set_index("variant")
    t.to_csv(VAR / "summary.csv")
    pd.set_option("display.width", 250)
    print(t.drop(columns=["earliest", "latest"]).to_string())
    print()
    print(t[["earliest", "latest"]].to_string())


if __name__ == "__main__":
    main()
