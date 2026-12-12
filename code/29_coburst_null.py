"""Co-burst null models: are concepts that burst in the same year more linked to each other than chance predicts?

The yearly AI concept network is rebuilt exactly as in 14_build_webapp_networks.py (non-legacy): for each year, links
between focal concepts with at least MIN_COUNT co-occurring papers, cosine weight n_ij / sqrt(n_i n_j), each
concept keeps its TOP_LINKS strongest links (ties by URL), and the year view (28_paper_figures.py) keeps concepts
with at least 100 papers in the year. A concept is "bursting" in a year if a Kleinberg burst interval of step 20 in
the whole corpus (scope all) overlaps the year, at s = 5.7 and at s = 2, each from its own intervals.

Statistic: the number of links that join two bursting concepts. It is compared with three null models:
  formula  |L| h(h-1) / (n(n-1)): the expectation if burst labels fell on nodes at random (the published baseline);
  labels   the same, by permutation: burst labels shuffled among the year's concepts (gives a p-value);
  size     burst labels shuffled within quintiles of the concepts' papers in that year, so that large concepts stay
           as likely to be "bursting" as observed (controls for "large concepts burst more");
  rewire   degree-preserving rewiring of the year's network (double-edge swaps, 10 per link), burst labels fixed
           (controls for "bursting concepts have more links"). rewire_short counts replicates whose swaps stopped
           before the target (max_tries reached); they are kept, with the swaps done so far.
Each null has B replicates; p = (b + 1) / (B + 1), one-sided (observed >= null). Ratio = observed / null mean.

Inputs (read only) under COBURST_ROOT (default: this repository): data_processed/graph/{concept_pair_quarter,
concept_quarter}.parquet, results/rq2/focal_concepts_summary.csv, results/rq1/burst_index_all_scopes.csv. Outputs in COBURST_OUT
(default results/rq2_burst): coburst_null.csv (one row per setting and year) and coburst_null_replicates.parquet (the
co-burst count of every replicate: setting, year, null, replicate, count; read by 28_paper_figures.py for the null ranges).
"""
import json
import os
from pathlib import Path

import duckdb
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("COBURST_ROOT") or Path(__file__).resolve().parent.parent)
OUT = Path(os.environ.get("COBURST_OUT") or ROOT / "results/rq2_burst")
G = (ROOT / "data_processed/graph").as_posix()
B = int(os.environ.get("COBURST_B", 1000))
TOP_LINKS, MIN_COUNT, MIN_YEAR_PAPERS = 4, 5, 100
YEARS = [str(y) for y in range(2011, 2025)]
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
QI = {q: i for i, q in enumerate(QUARTERS)}


def yearly_networks(con, focal):
    """{year: (active concepts, links among them)} as in steps 14 and 28."""
    con.register("f", pd.DataFrame({"c": sorted(focal)}))
    yc = con.execute(f"SELECT concept, substr(quarter, 1, 4) AS y, sum(n) AS n FROM '{G}/concept_quarter.parquet' c JOIN f ON c.concept = f.c GROUP BY 1, 2").fetchdf()
    ysize = {(r.concept, r.y): r.n for r in yc.itertuples()}
    ff = con.execute(f"""SELECT p.low, p.high, substr(p.quarter, 1, 4) AS y, sum(p.n) AS n FROM '{G}/concept_pair_quarter.parquet' p
        JOIN f a ON p.low = a.c JOIN f b ON p.high = b.c GROUP BY 1, 2, 3 HAVING sum(p.n) >= {MIN_COUNT}""").fetchdf()
    ff["w"] = [n / np.sqrt(ysize[(a, y)] * ysize[(b, y)]) for a, b, y, n in zip(ff.low, ff.high, ff.y, ff.n)]
    nets = {}
    for y in YEARS:
        g = ff[ff.y == y]
        rows = pd.concat([g.rename(columns={"low": "a", "high": "b"}), g.rename(columns={"high": "a", "low": "b"})])
        keep = rows.sort_values(["w", "a", "b"], ascending=[False, True, True], kind="mergesort").groupby("a").head(TOP_LINKS)
        pairs = sorted({tuple(sorted(x)) for x in zip(keep.a, keep.b)})
        act = sorted(u for u in focal if int(ysize.get((u, y), 0)) >= MIN_YEAR_PAPERS)
        ids = set(act)
        nets[y] = (act, [(a, b) for a, b in pairs if a in ids and b in ids], {u: int(ysize.get((u, y), 0)) for u in act})
    return nets


def burst_spans():
    """{key: {concept: [(start index, end index)]}}: the Kleinberg intervals of step 20 in the whole corpus (scope all),
    at s = 5.7 and at s = 2, each setting from its own intervals."""
    bi = pd.read_csv(ROOT / "results/rq1/burst_index_all_scopes.csv", usecols=["url", "subfield", "kl57_intervals", "kl2_intervals"],
                     dtype={"subfield": str}, keep_default_na=False)
    bi = bi[bi.subfield == "all"]
    return {key: {u: [(iv[0], iv[1]) for iv in json.loads(v)] for u, v in zip(bi.url, bi[f"{key}_intervals"])} for key in ("kl57", "kl2")}


def count_hot(edges, hot):
    return sum(1 for a, b in edges if a in hot and b in hot)


def main():
    con = duckdb.connect()
    con.execute("SET threads TO 8")
    focal = set(pd.read_csv(ROOT / "results/rq2/focal_concepts_summary.csv", usecols=["url"]).url)
    nets = yearly_networks(con, focal)
    spans = burst_spans()
    rows, reps = [], []
    for key in ("kl57", "kl2"):
        for y in YEARS:
            act, L, size = nets[y]
            lo, hi = (int(y) - 2010) * 4, (int(y) - 2010) * 4 + 3
            hot = {u for u in act if any(s <= hi and e >= lo for s, e in spans[key].get(u, []))}
            n, h, m = len(act), len(hot), len(L)
            obs = count_hot(L, hot)
            row = dict(setting=key, year=int(y), concepts=n, links=m, bursting=h, observed=obs,
                       formula=round(m * h * (h - 1) / (n * (n - 1)), 2) if n > 1 else np.nan)
            rng = np.random.default_rng(int(y) * 10 + (key == "kl2"))
            # labels: shuffle burst labels among the year's concepts
            nulls = {"labels": [], "size": [], "rewire": []}
            arr = np.array(act)
            for _ in range(B):
                nulls["labels"].append(count_hot(L, set(rng.choice(arr, h, replace=False)) if h else set()))
            # size: shuffle within quintiles of papers in the year
            q = pd.qcut(pd.Series([size[u] for u in act]).rank(method="first"), 5, labels=False) if n >= 5 else pd.Series([0] * n)
            strata = {}
            for u, s in zip(act, q):
                strata.setdefault(int(s), []).append(u)
            hot_per = {s: sum(u in hot for u in us) for s, us in strata.items()}
            for _ in range(B):
                lab = set()
                for s, us in strata.items():
                    if hot_per[s]:
                        lab.update(rng.choice(np.array(us), hot_per[s], replace=False))
                nulls["size"].append(count_hot(L, lab))
            # rewire: degree-preserving double-edge swaps, labels fixed
            H = nx.Graph()
            H.add_nodes_from(act)
            H.add_edges_from(L)
            can_swap = m >= 2 and sum(1 for _, d in H.degree() if d > 0) >= 4
            short = 0   # replicates whose swaps stopped before 10 per link (max_tries reached)
            for i in range(B):
                if not can_swap:
                    nulls["rewire"].append(obs)
                    continue
                R = H.copy()
                try:
                    nx.double_edge_swap(R, nswap=10 * m, max_tries=100 * m, seed=int(rng.integers(2**31)))
                except nx.NetworkXAlgorithmError:
                    short += 1
                nulls["rewire"].append(count_hot(R.edges(), hot))
            row["rewire_short"] = short if can_swap else np.nan
            for k, v in nulls.items():
                v = np.array(v)
                reps.append(pd.DataFrame({"setting": key, "year": int(y), "null": k, "replicate": np.arange(B), "count": v.astype(int)}))
                row[f"{k}_mean"] = round(float(v.mean()), 2)
                row[f"{k}_ratio"] = round(obs / v.mean(), 2) if v.mean() > 0 else np.nan
                row[f"{k}_p"] = round(float((np.sum(v >= obs) + 1) / (B + 1)), 4)
            rows.append(row)
            print(f"{key} {y}: n {n}, links {m}, bursting {h}, observed {obs}, formula {row['formula']}, "
                  f"labels {row['labels_mean']} (p {row['labels_p']}), size {row['size_mean']} (p {row['size_p']}), "
                  f"rewire {row['rewire_mean']} (p {row['rewire_p']})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "coburst_null.csv", index=False)
    pd.concat(reps, ignore_index=True).to_parquet(OUT / "coburst_null_replicates.parquet", index=False)
    print("written", OUT / "coburst_null.csv", "replicates", B)


if __name__ == "__main__":
    main()
