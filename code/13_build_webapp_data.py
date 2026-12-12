"""Export the prototype's data: focal concept series, field use, top neighbours and diffusion results."""
import json
import urllib.parse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
G = (ROOT / "data_processed/graph").as_posix()
R = ROOT / "results/rq2"
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
QI = {q: i for i, q in enumerate(QUARTERS)}
YEARS = [str(y) for y in range(2010, 2025)]
MIN_YEAR_PAPERS = 100
FIELDS = {"11": "Agricultural and Biological Sciences", "12": "Arts and Humanities", "13": "Biochemistry and Molecular Biology", "14": "Business and Management", "15": "Chemical Engineering", "16": "Chemistry", "17": "Computer Science", "18": "Decision Sciences", "19": "Earth and Planetary Sciences", "20": "Economics and Finance", "21": "Energy", "22": "Engineering", "23": "Environmental Science", "24": "Immunology and Microbiology", "25": "Materials Science", "26": "Mathematics", "27": "Medicine", "28": "Neuroscience", "29": "Nursing", "30": "Pharmacology", "31": "Physics and Astronomy", "32": "Psychology", "33": "Social Sciences", "34": "Veterinary", "35": "Dentistry", "36": "Health Professions"}
name = lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " ")
rnd = lambda x, d=3: None if x is None or not np.isfinite(x) else round(float(x), d)


def main():
    s = pd.read_csv(R / "focal_concepts_summary.csv", keep_default_na=False, na_values=[""])
    m = pd.read_parquet(R / "concept_quarter_metrics.parquet")
    ll = pd.read_csv(R / "lead_lag.csv").set_index("url")
    ent = pd.read_csv(R / "field_entries.csv", dtype={"field": str})
    con = duckdb.connect()
    con.execute("SET threads TO 24")
    con.register("f", s[["url"]].rename(columns={"url": "concept"}))
    fy = con.execute(f"""SELECT c.concept, c.field, substr(c.quarter,1,4) AS y, sum(c.n) AS n FROM '{G}/concept_subfield_quarter.parquet' c JOIN f USING (concept) GROUP BY 1,2,3""").fetchdf()
    pairs = con.execute(f"""WITH a AS (SELECT p.low AS c, p.high AS nb, substr(p.quarter,1,4) AS y, p.n FROM '{G}/concept_pair_quarter.parquet' p JOIN f ON p.low = f.concept
        UNION ALL SELECT p.high, p.low, substr(p.quarter,1,4), p.n FROM '{G}/concept_pair_quarter.parquet' p JOIN f ON p.high = f.concept) SELECT c, nb, y, sum(n) AS n FROM a GROUP BY 1,2,3""").fetchdf()
    tot = con.execute(f"SELECT concept, sum(n) AS n FROM '{G}/concept_quarter.parquet' GROUP BY 1").fetchdf()
    total_docs = con.execute(f"SELECT sum(n_docs) FROM '{G}/quarter_docs.parquet'").fetchone()[0]
    hubs = set(tot[tot.n >= 0.05 * total_docs].concept)
    pairs = pairs[~pairs.nb.isin(hubs)]
    out = []
    groups = dict(tuple(m.groupby("url")))
    for r in s.sort_values("df", ascending=False).itertuples():
        g = groups[r.url].sort_values("q")
        c = {"id": r.url.rsplit("/", 1)[-1], "name": r.name, "df": int(r.df), "takeoff": r.takeoff, "burst57": r.kl_s5_7_onset if isinstance(r.kl_s5_7_onset, str) else "", "burst2": r.kl_s2_0_onset if isinstance(r.kl_s2_0_onset, str) else "",
             "cluster": None if pd.isna(r.cluster) else int(r.cluster), "fieldsEntered": int(r.fields_entered),
             "endNonCs": rnd(r.end_noncs_share), "endRare": rnd(r.end_rare_fields, 2), "endMajority": rnd(r.end_majority_share),
             "n": [int(x) for x in g.n_q], "prev": [rnd(x * 1000) for x in g.prev], "noncs": [rnd(x) for x in g.noncs_share], "rare": [rnd(x, 2) for x in g.rare_fields], "maj": [rnd(x) for x in g.majority_share]}
        if r.url in ll.index:
            c["excess"] = int(ll.loc[r.url, "excess"])
        e = ent[ent.url == r.url]
        tq = QI[r.takeoff]
        c["entries"] = sorted([[f, QUARTERS[tq + int(l)]] for f, l in zip(e.field, e.lag)], key=lambda x: QI[x[1]])
        x = fy[fy.concept == r.url]
        c["fields"] = {f: {y: int(n) for y, n in zip(v.y, v.n)} for f, v in x.groupby("field")}
        p = pairs[pairs.c == r.url]
        c["neighbours"] = {}
        yearly = pd.Series(c["n"]).groupby(np.arange(60) // 4).sum()
        for i, y in enumerate(YEARS):
            # Only years with enough papers to interpret, as in the networks.
            if yearly[i] < MIN_YEAR_PAPERS:
                continue
            top = p[p.y == y].groupby("nb").n.sum().nlargest(10)
            c["neighbours"][y] = [[name(u), int(n)] for u, n in top.items()]
        out.append(c)
    edges = pd.read_csv(R / "field_precedence_edges.csv", dtype={"source": str, "target": str})
    edges = edges[edges.q_bh < 0.05]
    lag = ent.groupby("field").lag.agg(["size", "median"]).reset_index()
    lag = lag[lag["size"] >= 10].sort_values("median")
    ev = pd.read_parquet(R / "event_table.parquet")
    cols = ["rare_fields", "majority_share", "noncs_share", "rare_new"]
    evm = ev.groupby("rel")[cols + [c + "_ctrl" for c in cols]].mean()
    data = {"fieldNames": FIELDS, "quarters": QUARTERS, "concepts": out,
            "edges": [[e.source, e.target, int(e.net), round(e.z, 2)] for e in edges.itertuples()],
            "fieldLag": [[f, int(n), float(md)] for f, n, md in zip(lag.field, lag["size"], lag["median"])],
            "did": pd.read_csv(R / "did_results.csv").round(3).to_dict("records"),
            "event": {"rel": [int(x) for x in evm.index], **{c: [round(float(x), 3) for x in evm[c]] for c in evm.columns}},
            "leadLag": {"raw": [int((ll.dt_raw < -1).sum()), int(ll.dt_raw.between(-1, 1).sum()), int((ll.dt_raw > 1).sum())], "adjusted": [int((ll.excess < -1).sum()), int(ll.excess.between(-1, 1).sum()), int((ll.excess > 1).sum())]}}
    p = ROOT / "webapp/data.json"
    p.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
    print("concepts", len(out), "edges", len(data["edges"]), "bytes", p.stat().st_size, "leadlag", data["leadLag"])
    print("clusters", s.cluster.value_counts().to_dict(), "fieldLag", data["fieldLag"][:4])


if __name__ == "__main__":
    main()
