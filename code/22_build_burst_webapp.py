"""Export the burst-diffusion tab's data (webapp/bursts.json) from 21_burst_graph.py outputs.

Concepts: AI concepts with at least one burst episode, with their overall and subfield episodes. The page's
burst network reuses the RQ2 network (networks.json) and marks which concepts burst in each period.
The subfield mode of 21 (summary.json: subfield_mode, all = subfields of any of the paper's topics) is passed to
the page, which labels the subfield views accordingly; it must match the burst index in results/rq1.
"""
import json
import urllib.parse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KG = ROOT / "data_processed/burst"
R = ROOT / "results/rq2_burst"
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
QI = {q: i for i, q in enumerate(QUARTERS)}
name = lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " ")
cid = lambda u: u.rsplit("/", 1)[-1]


def main():
    summary = json.loads((R / "summary.json").read_text())
    mode = summary.get("subfield_mode", "primary")
    meta = ROOT / "results/rq1/burst_index_meta.json"
    index_mode = json.loads(meta.read_text())["subfield_mode"] if meta.exists() else "primary"
    if mode != index_mode:
        raise SystemExit(f"subfield mode of the burst layer ({mode}) differs from the burst index in results/rq1 ({index_mode})")
    summary["subfield_mode"] = mode
    ep = pd.read_parquet(KG / "burst_episodes.parquet")
    cn = pd.read_parquet(KG / "concepts.parquet")
    subs = pd.read_parquet(KG / "subfields.parquet")
    ep = ep[ep.ai]
    # Overall s = 5.7 bursts on their own, for the strict network overlay.
    bi = pd.read_csv(ROOT / "results/rq1/burst_index_all_scopes.csv", usecols=["url", "subfield", "kl57_intervals"], dtype={"subfield": str}, keep_default_na=False)
    kl57 = {u: [[iv[0], iv[1]] for iv in json.loads(v)] for u, sf, v in zip(bi.url, bi.subfield, bi.kl57_intervals) if sf == "all"}
    concepts = {}
    for u, g in ep.groupby("concept"):
        g = g.sort_values("start")
        row = cn[cn.concept == u].iloc[0]
        concepts[cid(u)] = {"name": name(u), "papers": int(row.papers), "takeoff": row.takeoff,
                            "overall": [[QI[s], QI[e], m, round(w2 + w5, 1)] for s, e, m, w2, w5 in zip(*[g[g.scope == "all"][k] for k in ("start", "end", "methods", "kl2_weight", "kl57_weight")])],
                            "kl57": kl57.get(u, []),
                            "subs": [[sc, QI[s], QI[e], m, int(p)] for sc, s, e, m, p in zip(*[g[g.scope != "all"][k] for k in ("scope", "start", "end", "methods", "papers")])]}

    order = pd.read_csv(R / "field_burst_order.csv", dtype={"Unnamed: 0": str}).rename(columns={"Unnamed: 0": "field"})
    order = order[order.concepts_bursting >= 10]
    fe = pd.read_csv(R / "field_burst_precedence.csv", dtype={"source": str, "target": str})
    fe = fe[fe.q_bh < 0.05]
    se = pd.read_csv(R / "subfield_burst_precedence.csv", dtype={"source": str, "target": str})
    se_sig = se[se.q_bh < 0.05]


    rob = pd.read_csv(ROOT / "results/robustness_burst/summary.csv")
    a = cn[cn.ai]
    data = {"quarters": QUARTERS,
            "subfields": {r.subfield: [r.name, r.field] for r in subs.itertuples()},
            "concepts": concepts,
            "fieldOrder": [[r.field, int(r.concepts_bursting), float(r.median_lag_from_takeoff), None if pd.isna(r.median_lag_from_cs_burst) else float(r.median_lag_from_cs_burst), None if pd.isna(r.uptake_median_lag) else float(r.uptake_median_lag)] for r in order.itertuples()],
            "fieldEdges": [[r.source, r.target, int(r.net), round(r.z, 2)] for r in fe.itertuples()],
            "subEdges": [[r.source_name, r.target_name, int(r.net), round(r.q_bh, 4)] for r in se_sig.sort_values(["q_bh", "net"], ascending=[True, False]).head(40).itertuples()],
            "robustness": rob[["variant", "cascade", "cs_first", "cs_first_share", "field_sig", "order_vs_base", "order_vs_uptake", "before_same_after", "sub_sig", "earliest", "latest"]].fillna("").to_dict("records"),
            "summary": {"ai": int(len(a)), "aiBursty": int(a.bursty.sum()), "aiBurstySub": int((a.n_subfields_bursting > 0).sum()),
                        "medianSubs": float(a[a.n_subfields_bursting > 0].n_subfields_bursting.median()), "medianFields": float(a[a.n_fields_bursting > 0].n_fields_bursting.median()),
                        "episodes": int(len(pd.read_parquet(KG / "burst_episodes.parquet", columns=["scope"]))), "fieldSig": int(len(fe)), "subSig": int(len(se_sig)),
                        **summary}}
    p = ROOT / "webapp/bursts.json"
    p.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
    print("bytes", p.stat().st_size, "concepts", len(concepts), "summary", data["summary"])


if __name__ == "__main__":
    main()
