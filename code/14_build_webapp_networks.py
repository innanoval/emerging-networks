"""Export network views for the prototype: ego networks per concept and year, and the AI concept network per year.

Weights are cosine: co-occurrences / sqrt(n_i * n_j) within a period or year. Very common concepts are removed.
The AI concept network keeps each concept's strongest links per year; positions come from one layout over
all years, so a concept stays in place as the network changes.

Reproducibility: the published positions are frozen in code/frozen_layout.json (185 concepts, URL suffix -> [x, y]) and
emitted verbatim for every concept still in the focal set, with no re-ranking or rescaling. Concepts no longer focal are
dropped; concepts not in the frozen file (none expected) are placed among their linked neighbours with the frozen
concepts fixed, and their number is printed. Every truncation is tie-broken by (value, id) before it truncates, and
focal concepts are iterated and inserted in sorted order.
LEGACY_LAYOUT=1 restores the published computation (fresh spring layout, rank-scaled; ties broken by input row order).
"""
import json
import os
import urllib.parse
from pathlib import Path

import duckdb
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
G = (ROOT / "data_processed/graph").as_posix()
R = ROOT / "results/rq2"
YEARS = [str(y) for y in range(2010, 2025)]
MIN_EGO_PAPERS = 100
EGO_NODES, EGO_EDGES, TOP_LINKS, MIN_COUNT = 14, 28, 4, 5
LEGACY = os.environ.get("LEGACY_LAYOUT") == "1"
FROZEN = ROOT / "code/frozen_layout.json"
name = lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " ")


def main():
    s = pd.read_csv(R / "focal_concepts_summary.csv", keep_default_na=False, na_values=[""])
    res = pd.read_csv(ROOT / "results/rq1/concept_bursts_vetted.csv", usecols=["url", "ai_agreed"], keep_default_na=False)
    ai = set(res[res.ai_agreed.astype(str) == "True"].url)
    focal = set(s.url)
    con = duckdb.connect()
    con.execute("SET threads TO 10")
    con.execute(f"""CREATE TABLE per AS SELECT p.low, p.high, substr(quarter, 1, 4) AS per, sum(p.n) AS n
        FROM '{G}/concept_pair_quarter.parquet' p GROUP BY 1, 2, 3""")
    cn = con.execute(f"""SELECT concept, substr(quarter, 1, 4) AS per, sum(n) AS n FROM '{G}/concept_quarter.parquet' GROUP BY 1, 2""").fetchdf()
    size = {(r.concept, r.per): r.n for r in cn.itertuples()}
    totals = con.execute(f"""SELECT concept, sum(n) AS n, sum(CASE WHEN field <> '17' THEN n ELSE 0 END) * 1.0 / sum(n) AS noncs FROM '{G}/concept_subfield_quarter.parquet' GROUP BY 1""").fetchdf()
    docs = con.execute(f"SELECT sum(n_docs) FROM '{G}/quarter_docs.parquet'").fetchone()[0]
    hubs = set(totals[totals.n >= 0.05 * docs].concept)
    noncs = dict(zip(totals.concept, totals.noncs))
    group = lambda u: 0 if u in ai else (2 if noncs.get(u, 0) >= 0.5 else 1)
    con.register("f", pd.DataFrame({"c": sorted(focal)}))
    both = con.execute("""SELECT p.low AS c, p.high AS nb, p.per, p.n FROM per p JOIN f ON p.low = f.c
        UNION ALL SELECT p.high, p.low, p.per, p.n FROM per p JOIN f ON p.high = f.c""").fetchdf()
    both = both[~both.nb.isin(hubs)]
    ego, wanted = {}, []
    for (c, per), g in both.groupby(["c", "per"]):
        # Neighbours by co-occurrence, ties by neighbour URL, so the cut at EGO_NODES and the ring order are stable.
        top = g.nlargest(EGO_NODES, "n") if LEGACY else g.sort_values(["n", "nb"], ascending=[False, True], kind="mergesort").head(EGO_NODES)
        ego[(c, per)] = list(zip(top.nb, top.n))
        wanted.append(pd.DataFrame({"u": top.nb, "per": per}))
    want = pd.concat(wanted).drop_duplicates()
    con.register("want", want)
    among = con.execute("""SELECT p.low, p.high, p.per, p.n FROM per p JOIN want a ON p.low = a.u AND p.per = a.per JOIN want b ON p.high = b.u AND p.per = b.per""").fetchdf()
    lookup = {}
    for r in among.itertuples():
        lookup[(r.low, r.high, r.per)] = r.n
    out = {}
    for c in (focal if LEGACY else sorted(focal)):
        cid = c.rsplit("/", 1)[-1]
        out[cid] = {}
        for per in YEARS:
            label = per
            nodes = ego.get((c, per), [])
            # Years with too few papers to interpret are not exported (mostly linking and date errors).
            if not nodes or size.get((c, per), 0) < MIN_EGO_PAPERS:
                continue
            edges = []
            for i, (a, _) in enumerate(nodes):
                for j, (b, _) in enumerate(nodes[i + 1:], i + 1):
                    lo, hi = sorted((a, b))
                    n = lookup.get((lo, hi, per), 0)
                    if n >= MIN_COUNT:
                        edges.append((n / np.sqrt(size[(a, per)] * size[(b, per)]), i, j))
            # (weight, i, j) descending: ties fall to the neighbour ranks, which are already tie-broken by URL.
            edges = sorted(edges, reverse=True)[:EGO_EDGES]
            out[cid][label] = {"nodes": [[name(u), int(n), group(u), u.rsplit("/", 1)[-1] if u in focal else ""] for u, n in nodes], "edges": [[i, j, round(float(w), 3)] for w, i, j in edges]}

    yc = con.execute(f"SELECT concept, substr(quarter, 1, 4) AS y, sum(n) AS n FROM '{G}/concept_quarter.parquet' c JOIN f ON c.concept = f.c GROUP BY 1, 2").fetchdf()
    ysize = {(r.concept, r.y): r.n for r in yc.itertuples()}
    ff = con.execute(f"""SELECT p.low, p.high, substr(p.quarter, 1, 4) AS y, sum(p.n) AS n FROM '{G}/concept_pair_quarter.parquet' p
        JOIN f a ON p.low = a.c JOIN f b ON p.high = b.c GROUP BY 1, 2, 3 HAVING sum(p.n) >= {MIN_COUNT}""").fetchdf()
    ff["w"] = [n / np.sqrt(ysize[(a, y)] * ysize[(b, y)]) for a, b, y, n in zip(ff.low, ff.high, ff.y, ff.n)]
    links, H = {}, nx.Graph()
    H.add_nodes_from(focal if LEGACY else sorted(focal))
    for label in YEARS:
        g = ff[ff.y == label]
        rows = pd.concat([g.rename(columns={"low": "a", "high": "b"}), g.rename(columns={"high": "a", "low": "b"})])
        if LEGACY:
            keep = rows.sort_values("w", ascending=False).groupby("a").head(TOP_LINKS)
        else:
            # Strongest links per concept, ties by (concept, neighbour) URL; the link list keeps this order.
            keep = rows.sort_values(["w", "a", "b"], ascending=[False, True, True], kind="mergesort").groupby("a").head(TOP_LINKS)
        pairs = {tuple(sorted(x)): w for x, w in zip(zip(keep.a, keep.b), keep.w)}
        links[label] = [[a.rsplit("/", 1)[-1], b.rsplit("/", 1)[-1], round(float(w), 3)] for (a, b), w in pairs.items()]
        for (a, b), w in pairs.items():
            H.add_edge(a, b, weight=max(H.get_edge_data(a, b, {}).get("weight", 0), float(w)))
    layout = legacy_layout(H) if LEGACY else frozen_layout(H, focal)
    ysizes = {u.rsplit("/", 1)[-1]: [int(ysize.get((u, y), 0)) for y in YEARS] for u in (focal if LEGACY else sorted(focal))}
    d = {"ego": out, "years": YEARS, "links": links, "layout": layout, "ysizes": ysizes}
    path = ROOT / "webapp/networks.json"
    path.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
    print("bytes", path.stat().st_size, "links", {k: len(v) for k, v in links.items()}, "components", nx.number_connected_components(H), "largest", len(max(nx.connected_components(H), key=len)))
    cid = "ChatGPT"
    print(json.dumps(out[cid].get("2021-2024", {}), ensure_ascii=False)[:500])


def legacy_layout(H):
    """Published computation: a fresh spring layout, rank-scaled on each axis. Not reproducible across library versions."""
    pos = nx.spring_layout(H, weight="weight", seed=7, iterations=300, k=0.22)
    # Rank-scale each axis so a few peripheral concepts do not squeeze the rest into the centre.
    us = list(pos)
    arr = np.array([pos[u] for u in us])
    ranks = arr.argsort(axis=0).argsort(axis=0) / (len(us) - 1)
    return {u.rsplit("/", 1)[-1]: [round(float(ranks[i, 0]), 4), round(float(ranks[i, 1]), 4)] for i, u in enumerate(us)}


def frozen_layout(H, focal):
    """Frozen published positions, verbatim for retained concepts; new concepts placed around the fixed frozen ones."""
    frozen = json.loads(FROZEN.read_text(encoding="utf8"))
    url = {u.rsplit("/", 1)[-1]: u for u in sorted(focal)}
    if len(url) != len(focal):
        raise ValueError("focal concepts share a URL suffix; layout keys would collide")
    kept = [c for c in sorted(url) if c in frozen]
    new = [c for c in sorted(url) if c not in frozen]
    removed = sorted(set(frozen) - set(url))
    layout = {c: list(frozen[c]) for c in kept}
    if new:
        # Each new concept goes to the link-weighted mean position of its neighbours, the frozen ones held fixed
        # (iterated, so new concepts linked to each other settle together). A spring layout with fixed nodes is not
        # used: in the rank-scaled frame its repulsion pushes new nodes outside [0, 1].
        pos = {url[c]: np.array(frozen[c], float) for c in kept}
        pos.update({url[c]: np.array([.5, .5]) for c in new})
        for _ in range(100):
            for c in new:
                nb = sorted(H[url[c]])
                if nb:
                    w = np.array([H[url[c]][v].get("weight", 1.0) for v in nb])
                    pos[url[c]] = (w[:, None] * np.array([pos[v] for v in nb])).sum(0) / w.sum()
        for c in new:
            if not H.degree(url[c]):
                print("new concept without links, placed at the centre:", c)
            x, y = np.clip(pos[url[c]], 0, 1)
            layout[c] = [round(float(x), 4), round(float(y), 4)]
    if any(layout[c] != frozen[c] for c in kept):
        raise ValueError("a frozen position changed")
    print(f"layout: {len(kept)} frozen positions kept verbatim, {len(removed)} removed {removed}, {len(new)} new placed with the frozen ones fixed {new}")
    return {c: layout[c] for c in sorted(layout)}


if __name__ == "__main__":
    main()
