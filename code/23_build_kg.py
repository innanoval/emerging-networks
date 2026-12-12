"""Assemble the temporal knowledge graph: the co-occurrence graph from 08 extended with the burst layer from 21.

Everything in data_processed/graph is carried over unchanged, with burst flags added:
  nodes_concepts        one row per concept: labels, RQ1 burst summaries, RQ2 diffusion results (focal concepts)
  nodes_subfields       subfields with their field
  nodes_burst_episodes  burst events from 21 (concept, scope, interval, settings, weights, papers)
  edges_paper_concept   paper-concept links (links.parquet)
  edges_concept_pair_quarter      co-occurrence per quarter, with low_bursting / high_bursting / coburst flags
  edges_concept_subfield_quarter  papers per concept, subfield and quarter, with a subfield burst flag
  denominators          quarter_docs and subfield_quarter_docs
A flag is true when the concept has an overall (or, for subfields, subfield) burst episode covering that quarter.

SUBFIELD_MODE (as in 20 and 21) sets the subfield definition of the burst layer:
  all            edges_concept_subfield_quarter and denominator_subfield_quarter_docs count a paper in every
                 subfield of any of its topics (08's _all tables), with the subfield burst flags; the primary
                 definition is exported alongside as edges_concept_primary_subfield_quarter and
                 denominator_primary_subfield_quarter_docs (no burst flags: bursts use the all-topic series).
  primary        (default) the layout of the article: edges_concept_subfield_quarter and its denominator use primary subfields.
Every table is checked against its source with a keyed comparison and the run stops on any failure; schema.json
records the mode, row counts, columns and a description of each table.
"""
import json
import os
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
G = (ROOT / "data_processed/graph").as_posix()
KG = ROOT / "data_processed/kg"
K = KG.as_posix()
BU = ROOT / "data_processed/burst"
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
SUBFIELD_MODE = os.environ.get("SUBFIELD_MODE", "primary")
if SUBFIELD_MODE not in ("all", "primary"):
    raise SystemExit(f"SUBFIELD_MODE must be 'all' or 'primary', not {SUBFIELD_MODE!r}")
ALL_TOPICS = "a paper counts once in every subfield of any of its OpenAlex topics (plus its primary subfield)"
PRIMARY = "a paper counts once, in its primary subfield"
TRAJECTORY = {"close": "stays close to CS", "spread": "spreads beyond CS"}


class CheckFailed(AssertionError):
    pass


def gate(con, name, sql, expect=0):
    v = con.execute(sql).fetchone()[0]
    print("CHECK", name, v, "OK" if v == expect else f"FAILED (expected {expect})", flush=True)
    if v != expect:
        raise CheckFailed(f"{name}: {v}, expected {expect}")


def same_rows(con, name, src, dst, cols, key=None):
    """dst holds exactly the rows of src on cols: equal row counts and an order-free checksum of whole rows (so
    values cannot move between rows unnoticed); with key, also unique non-null keys and a keyed full-outer diff."""
    row = "hash(" + ", ".join(cols) + ")::HUGEINT"
    gate(con, f"{name}: row count and row checksum differ from source", f"""SELECT (SELECT count(*) FROM {src}) - (SELECT count(*) FROM {dst})
        + CASE WHEN (SELECT sum({row}) FROM {src}) IS NOT DISTINCT FROM (SELECT sum({row}) FROM {dst}) THEN 0 ELSE 1 END""")
    if key:
        nn = " OR ".join(f"{k} IS NULL" for k in key)
        gate(con, f"{name}: null or duplicate keys", f"SELECT count(*) - count(DISTINCT ({', '.join(key)})) + count(*) FILTER (WHERE {nn}) FROM {dst}")
        on = " AND ".join(f"s.{k} = d.{k}" for k in key)
        diff = " OR ".join(f"s.{c} IS DISTINCT FROM d.{c}" for c in cols if c not in key)
        gate(con, f"{name}: keyed full-outer diff against source", f"SELECT count(*) FROM {src} s FULL OUTER JOIN {dst} d ON {on} WHERE s.{key[0]} IS NULL OR d.{key[0]} IS NULL OR {diff}")


def main():
    KG.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads TO 24")
    con.execute("SET preserve_insertion_order = false")
    ep = pd.read_parquet(BU / "burst_episodes.parquet")
    qi = {q: i for i, q in enumerate(QUARTERS)}
    span = pd.DataFrame([(c, s, QUARTERS[i]) for c, s, a, b in zip(ep.concept, ep.scope, ep.start, ep.end) for i in range(qi[a], qi[b] + 1)], columns=["concept", "scope", "quarter"])
    con.register("span", span)
    con.execute("CREATE TABLE ov AS SELECT DISTINCT concept, quarter FROM span WHERE scope = 'all'")
    con.execute("CREATE TABLE sv AS SELECT DISTINCT concept, scope AS subfield, quarter FROM span WHERE scope <> 'all'")
    burst_summary = json.loads((ROOT / "results/rq2_burst/summary.json").read_text())
    if burst_summary.get("subfield_mode", "primary") != SUBFIELD_MODE:
        raise SystemExit(f"burst layer (results/rq2_burst/summary.json) was built with subfield mode {burst_summary.get('subfield_mode', 'primary')}, this run uses {SUBFIELD_MODE}")

    # Concept nodes: burst summaries from 21, labels, and RQ2 results for focal concepts.
    cn = pd.read_parquet(BU / "concepts.parquet")
    lab = pd.read_csv(ROOT / "results/rq1/concept_bursts_vetted.csv", usecols=["url", "ai_agreed", "ai_union"], keep_default_na=False).rename(columns={"url": "concept"})
    for c in ("ai_agreed", "ai_union"):
        lab[c] = lab[c].astype(str) == "True"
    # Burst scores come only from the burst index (20), the same source as the episodes.
    bi = pd.read_csv(ROOT / "results/rq1/burst_index_all_scopes.csv", usecols=["url", "subfield", "macd_paper", "macd_repo", "kl57", "kl2"], dtype={"subfield": str}, keep_default_na=False)
    bi = bi[bi.subfield == "all"].drop(columns="subfield").rename(columns={"url": "concept", "macd_paper": "macd_score", "macd_repo": "macd_6_16_7_score", "kl57": "kl57_score", "kl2": "kl2_score"})
    lab = lab.merge(bi, on="concept", how="left")
    fs = pd.read_csv(ROOT / "results/rq2/focal_concepts_summary.csv", keep_default_na=False, na_values=[""])
    fs = fs.drop(columns=["name", "df", "takeoff", "kl_s5_7_onset", "kl_s2_0_onset"]).rename(columns={"url": "concept"})
    fs = fs.rename(columns={c: "rq2_" + c for c in fs.columns if c != "concept"})
    fs["rq2_focal"] = True
    nodes = cn.drop(columns=["ai"]).merge(lab, on="concept", how="left").merge(fs, on="concept", how="left")
    nodes["rq2_focal"] = nodes.rq2_focal.fillna(False).astype(bool)
    if "rq2_trajectory_type" in nodes.columns:  # semantic labels from 12
        nodes["rq2_type"] = ["" if not f else TRAJECTORY.get(t, "too recent to classify") for f, t in zip(nodes.rq2_focal, nodes.rq2_trajectory_type)]
    else:
        spread = fs.groupby("rq2_cluster").rq2_end_noncs_share.mean().idxmax()
        nodes["rq2_type"] = ["" if not f else "too recent to classify" if pd.isna(c) else "spreads beyond CS" if c == spread else "stays close to CS" for f, c in zip(nodes.rq2_focal, nodes.rq2_cluster)]
    con.register("nodes", nodes)
    con.execute(f"COPY nodes TO '{K}/nodes_concepts.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * FROM '{BU.as_posix()}/subfields.parquet') TO '{K}/nodes_subfields.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * FROM '{BU.as_posix()}/burst_episodes.parquet') TO '{K}/nodes_burst_episodes.parquet' (FORMAT parquet)")

    # Edges from the earlier graph, carried over with burst flags.
    sub_src, den_src = ("concept_subfield_quarter_all", "subfield_quarter_docs_all") if SUBFIELD_MODE == "all" else ("concept_subfield_quarter", "subfield_quarter_docs")
    con.execute(f"COPY (SELECT * FROM '{G}/links.parquet') TO '{K}/edges_paper_concept.parquet' (FORMAT parquet)")
    con.execute(f"""COPY (SELECT p.*, a.concept IS NOT NULL AS low_bursting, b.concept IS NOT NULL AS high_bursting,
            a.concept IS NOT NULL AND b.concept IS NOT NULL AS coburst
        FROM '{G}/concept_pair_quarter.parquet' p
        LEFT JOIN ov a ON p.low = a.concept AND p.quarter = a.quarter
        LEFT JOIN ov b ON p.high = b.concept AND p.quarter = b.quarter) TO '{K}/edges_concept_pair_quarter.parquet' (FORMAT parquet)""")
    con.execute(f"""COPY (SELECT c.*, s.concept IS NOT NULL AS subfield_bursting
        FROM '{G}/{sub_src}.parquet' c LEFT JOIN sv s ON c.concept = s.concept AND c.subfield = s.subfield AND c.quarter = s.quarter)
        TO '{K}/edges_concept_subfield_quarter.parquet' (FORMAT parquet)""")
    con.execute(f"COPY (SELECT * FROM '{G}/quarter_docs.parquet') TO '{K}/denominator_quarter_docs.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * FROM '{G}/{den_src}.parquet') TO '{K}/denominator_subfield_quarter_docs.parquet' (FORMAT parquet)")
    primary_files = ["edges_concept_primary_subfield_quarter.parquet", "denominator_primary_subfield_quarter_docs.parquet"]
    if SUBFIELD_MODE == "all":
        con.execute(f"COPY (SELECT * FROM '{G}/concept_subfield_quarter.parquet') TO '{K}/edges_concept_primary_subfield_quarter.parquet' (FORMAT parquet)")
        con.execute(f"COPY (SELECT * FROM '{G}/subfield_quarter_docs.parquet') TO '{K}/denominator_primary_subfield_quarter_docs.parquet' (FORMAT parquet)")
    else:  # no stale tables from an earlier run in the other mode
        for f in primary_files:
            (KG / f).unlink(missing_ok=True)

    # Checks: nothing lost, duplicated or moved between rows against the source tables (all raise).
    src = lambda t: f"'{G}/{t}.parquet'"
    dst = lambda t: f"'{K}/{t}.parquet'"
    same_rows(con, "edges_paper_concept", src("links"), dst("edges_paper_concept"), ["doc", "concept", "quarter", "observed", "subfield", "field"])
    gate(con, "edges_paper_concept: null or duplicate (doc, concept)", f"SELECT count(*) - count(DISTINCT (doc, concept)) + count(*) FILTER (WHERE doc IS NULL OR concept IS NULL) FROM {dst('edges_paper_concept')}")
    same_rows(con, "edges_concept_pair_quarter", src("concept_pair_quarter"), f"(SELECT low, high, quarter, n, n_observed FROM {dst('edges_concept_pair_quarter')})", ["low", "high", "quarter", "n", "n_observed"])
    gate(con, "edges_concept_pair_quarter: null or duplicate keys", f"SELECT count(*) - count(DISTINCT (low, high, quarter)) + count(*) FILTER (WHERE low IS NULL OR high IS NULL OR quarter IS NULL) FROM {dst('edges_concept_pair_quarter')}")
    gate(con, "edges_concept_pair_quarter: burst flags differ from overall episodes", f"""SELECT count(*) FROM {dst('edges_concept_pair_quarter')} p
        LEFT JOIN ov a ON p.low = a.concept AND p.quarter = a.quarter LEFT JOIN ov b ON p.high = b.concept AND p.quarter = b.quarter
        WHERE p.low_bursting IS DISTINCT FROM (a.concept IS NOT NULL) OR p.high_bursting IS DISTINCT FROM (b.concept IS NOT NULL)
           OR p.coburst IS DISTINCT FROM (p.low_bursting AND p.high_bursting)""")
    sub_cols = ["concept", "subfield", "field", "quarter", "n", "n_observed"]
    sub_key = ["concept", "subfield", "quarter"]
    den_cols = ["subfield", "field", "quarter", "n_docs", "n_observed"]
    same_rows(con, f"edges_concept_subfield_quarter ({sub_src})", src(sub_src), f"(SELECT {', '.join(sub_cols)} FROM {dst('edges_concept_subfield_quarter')})", sub_cols, sub_key)
    gate(con, "edges_concept_subfield_quarter: burst flags differ from subfield episodes", f"""SELECT count(*) FROM {dst('edges_concept_subfield_quarter')} c
        LEFT JOIN sv s ON c.concept = s.concept AND c.subfield = s.subfield AND c.quarter = s.quarter
        WHERE c.subfield_bursting IS DISTINCT FROM (s.concept IS NOT NULL)""")
    same_rows(con, "denominator_quarter_docs", src("quarter_docs"), dst("denominator_quarter_docs"), ["quarter", "n_docs", "n_observed"], ["quarter"])
    same_rows(con, f"denominator_subfield_quarter_docs ({den_src})", src(den_src), dst("denominator_subfield_quarter_docs"), den_cols, ["subfield", "quarter"])
    if SUBFIELD_MODE == "all":
        same_rows(con, "edges_concept_primary_subfield_quarter", src("concept_subfield_quarter"), dst("edges_concept_primary_subfield_quarter"), sub_cols, sub_key)
        same_rows(con, "denominator_primary_subfield_quarter_docs", src("subfield_quarter_docs"), dst("denominator_primary_subfield_quarter_docs"), den_cols, ["subfield", "quarter"])
    # Every subfield-quarter with concept counts has a denominator in the same definition.
    gate(con, "subfield-quarters of edges_concept_subfield_quarter without a denominator row", f"""SELECT count(*) FROM (SELECT DISTINCT subfield, quarter FROM {dst('edges_concept_subfield_quarter')}) e
        LEFT JOIN {dst('denominator_subfield_quarter_docs')} d USING (subfield, quarter) WHERE d.n_docs IS NULL""")
    gate(con, "concepts of the graph without a concept node", f"SELECT count(*) FROM (SELECT DISTINCT concept FROM '{G}/concept_quarter.parquet') c LEFT JOIN nodes n USING (concept) WHERE n.concept IS NULL")
    gate(con, "duplicate concept nodes", "SELECT count(*) - count(DISTINCT concept) FROM nodes")
    con.register("ep", ep)
    gate(con, "episodes without a concept node", "SELECT count(*) FROM ep LEFT JOIN nodes n USING (concept) WHERE n.concept IS NULL")
    gate(con, "episode subfields missing from nodes_subfields", f"SELECT count(*) FROM (SELECT DISTINCT scope FROM ep WHERE scope <> 'all') e LEFT JOIN {dst('nodes_subfields')} s ON e.scope = s.subfield WHERE s.subfield IS NULL")
    gate(con, "nodes_subfields missing from the pinned hierarchy", f"""SELECT count(*) FROM {dst('nodes_subfields')} s LEFT JOIN read_csv('{(ROOT / 'code/openalex_hierarchy.csv').as_posix()}', all_varchar=true) h
        ON s.subfield = h.subfield AND s.field = h.field WHERE h.subfield IS NULL""")

    desc = {
        "nodes_concepts.parquet": "one row per concept: labels, RQ1 burst summaries, RQ2 diffusion results (focal concepts)",
        "nodes_subfields.parquet": "subfields scored in the burst index, with their field (code/openalex_hierarchy.csv)",
        "nodes_burst_episodes.parquet": f"burst episodes from 21 (subfield scopes: {ALL_TOPICS if SUBFIELD_MODE == 'all' else PRIMARY})",
        "edges_paper_concept.parquet": "paper-concept links; subfield and field are the paper's primary subfield and field",
        "edges_concept_pair_quarter.parquet": "papers mentioning both concepts, per quarter, with overall burst flags",
        "edges_concept_subfield_quarter.parquet": f"papers per concept, subfield and quarter ({ALL_TOPICS if SUBFIELD_MODE == 'all' else PRIMARY}), with the subfield burst flag",
        "denominator_quarter_docs.parquet": "papers per quarter",
        "denominator_subfield_quarter_docs.parquet": f"papers per subfield and quarter ({ALL_TOPICS if SUBFIELD_MODE == 'all' else PRIMARY}); denominator of edges_concept_subfield_quarter",
        "edges_concept_primary_subfield_quarter.parquet": f"papers per concept, primary subfield and quarter ({PRIMARY}); no burst flags",
        "denominator_primary_subfield_quarter_docs.parquet": f"papers per primary subfield and quarter ({PRIMARY}); denominator of edges_concept_primary_subfield_quarter",
    }
    files = sorted(p for p in KG.glob("*.parquet") if p.name.startswith(("nodes_", "edges_", "denominator_")))
    schema = {p.name: {"rows": con.execute(f"SELECT count(*) FROM '{p.as_posix()}'").fetchone()[0],
                       "columns": [r[0] + " " + r[1] for r in con.execute(f"DESCRIBE SELECT * FROM '{p.as_posix()}'").fetchall()],
                       "description": desc.get(p.name, "")} for p in files}
    (KG / "schema.json").write_text(json.dumps({"subfield_mode": SUBFIELD_MODE, **schema}, indent=1))
    print("subfield mode", SUBFIELD_MODE)
    for k, v in schema.items():
        print(f"{k:50s} {v['rows']:>12,d}")
    print("coburst quarter-edges", con.execute(f"SELECT count(*), sum(n) FROM '{K}/edges_concept_pair_quarter.parquet' WHERE coburst").fetchone())


if __name__ == "__main__":
    main()
