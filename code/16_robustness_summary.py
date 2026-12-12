"""Compare RQ2 results across robustness variants and write one summary table."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ["takeoff05", "takeoff20", "k5", "k20", "minpair2", "minpair3", "observed", "ai_union", "no_abstract", "late_records", "share02", "lin09"]
METRICS = ["noncs_share", "eff_fields", "rare_fields", "majority_share", "rare_new"]


def read(path):
    did = pd.read_csv(path / "did_results.csv").set_index("metric")
    ll = pd.read_csv(path / "lead_lag.csv")
    summary = pd.read_csv(path / "focal_concepts_summary.csv", keep_default_na=False, na_values=[""])
    entries = pd.read_csv(path / "field_entries.csv", dtype={"field": str})
    lag = entries.groupby("field").lag.agg(["size", "median"])
    row = {"focal": len(summary)}
    for m in METRICS:
        row[m] = f"{did.loc[m, 'did']:+.3f} [{did.loc[m, 'ci_low']:.3f}, {did.loc[m, 'ci_high']:.3f}]" if m in did.index else ""
    row["raw_earlier"] = int((ll.dt_raw < -1).sum())
    row["adj_earlier"] = int((ll.excess < -1).sum())
    row["adj_within1"] = int(ll.excess.between(-1, 1).sum())
    row["adj_later"] = int((ll.excess > 1).sum())
    edges = pd.read_csv(path / "field_precedence_edges.csv")
    row["sig_edges"] = int((edges.q_bh < 0.05).sum())
    scores = path / "cluster_scores.json"
    if scores.exists():
        c = json.loads(scores.read_text())
        row["best_k"] = c["best"]
        row["ari_k"] = round(c["scores"][str(c["best"])]["stability_ari"], 2)
    sizes = summary.cluster.value_counts().sort_values(ascending=False).astype(int).tolist()
    row["cluster_sizes"] = "/".join(map(str, sizes))
    auc = path / "auroc.json"
    if auc.exists():
        a = json.loads(auc.read_text())
        row["auc_freq"], row["auc_all"] = [round(a.get(k, np.nan), 3) for k in ("frequency only", "network and field features")]
    return row, lag


def main():
    rows, lags = {}, {}
    rows["baseline"], lags["baseline"] = read(ROOT / "results/robustness/baseline")
    for v in VARIANTS:
        rows[v], lags[v] = read(ROOT / "results/robustness" / v)
    t = pd.DataFrame(rows).T
    t.to_csv(ROOT / "results/robustness/summary.csv", encoding="utf8")
    print(t.drop(columns=METRICS).to_string())
    print(t[METRICS].to_string())
    base = lags["baseline"]
    base = base[base["size"] >= 10]["median"]
    print("Field-order rank correlation with baseline:", {v: round(float(base.corr(lags[v]["median"].reindex(base.index), method="spearman")), 2) for v in VARIANTS})
    base_c = pd.read_csv(ROOT / "results/rq2/focal_concepts_summary.csv", keep_default_na=False, na_values=[""]).set_index("url").cluster
    for v in VARIANTS:
        c = pd.read_csv(ROOT / "results/robustness" / v / "focal_concepts_summary.csv", keep_default_na=False, na_values=[""]).set_index("url").cluster
        j = pd.concat([base_c, c], axis=1, keys=["a", "b"]).dropna()
        tab = pd.crosstab(j.a, j.b)
        same = max(np.trace(tab.values), np.trace(tab.values[::-1])) / max(len(j), 1) if tab.shape == (2, 2) else np.nan
        print(v, "shared", len(j), "same two-group assignment", None if np.isnan(same) else round(float(same), 3))


if __name__ == "__main__":
    main()
