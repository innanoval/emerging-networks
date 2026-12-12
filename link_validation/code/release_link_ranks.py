"""Rank of every paper-concept link of the released graph, for the knowledge-graph release (Zenodo).

    python release_link_ranks.py

The rank definition is the one of rank_analysis/rank_analysis.py, whose precision-by-rank table is released as
aikg_link_precision_by_rank.csv:
  rank            position of the concept among the paper's kept Wikifier annotations (the 80% squared-PageRank rule),
                  by PageRank, 1 = highest (ties: pr_rank, then concept); the LIME spellings are merged as in step 08;
                  links created by the mislink remap take the rank of the source annotation they replace
  rank_among_links  the same order restricted to the paper's links in the graph (1 = the paper's first link)
  pagerank, kept_concepts_in_paper, links_in_paper
Inputs (read only): the Wikifier annotations of the original project (data_processed/evidence/annotations), the
released link table (emerging-networks/kg_release/tabular/edges_paper_concept.parquet), frames/remap_surviving.parquet.
Output: emerging-networks/kg_release/tabular/edges_paper_concept_rank.parquet. Every link gets exactly one row;
the run stops if any count does not match.
"""
from pathlib import Path

import duckdb
import pandas as pd

LV = Path(__file__).resolve().parent.parent
ANN = "d:/Users/Inna/Desktop/Emerging Networks/data_processed/evidence/annotations/*.parquet"
REL = LV.parent / "emerging-networks" / "kg_release" / "tabular"
EDGES = (REL / "edges_paper_concept.parquet").as_posix()
OUT = REL / "edges_paper_concept_rank.parquet"
LIME = "http://en.wikipedia.org/wiki/Local_Interpretable_Model-agnostic_Explanations"
LIME_LOW = "http://en.wikipedia.org/wiki/Local_interpretable_model-agnostic_explanations"
N_EDGES, N_REMAP_CREATED = 39_191_609, 12_309


def must(cond, msg):
    if not cond:
        raise SystemExit("CHECK FAILED: " + msg)
    print("CHECK", msg, "OK", flush=True)


def main():
    con = duckdb.connect()
    con.execute("SET threads TO 16")
    q = lambda s: con.execute(s).fetchone()  # noqa: E731
    con.execute(f"""CREATE TABLE kd AS SELECT doc, concept, max(pagerank) pr, min(pr_rank) rk0
                    FROM '{ANN}' WHERE kept_sq08 GROUP BY 1, 2""")
    con.execute("""CREATE TABLE kr AS SELECT *, row_number() OVER (PARTITION BY doc ORDER BY pr DESC, rk0, concept) rk_kept,
                   count(*) OVER (PARTITION BY doc) n_kept_doc FROM kd""")
    must(q("SELECT sum((rk_kept <> rk0 + 1)::INT) FROM kr")[0] == 0, "rank among kept equals pr_rank + 1")
    con.execute(f"""CREATE TABLE krc AS SELECT doc, CASE WHEN concept = '{LIME_LOW}' THEN '{LIME}' ELSE concept END concept,
                    min(rk_kept) rk_kept, max(pr) pr, max(n_kept_doc) n_kept_doc FROM kr GROUP BY 1, 2""")
    r = q(f"SELECT count(*), count(DISTINCT (doc, concept)) FROM '{EDGES}'")
    must(r[0] == N_EDGES and r[1] == N_EDGES, f"released link table has {N_EDGES:,} distinct links")
    con.execute(f"""CREATE TABLE er AS SELECT e.doc, e.concept, k.rk_kept, k.pr, k.n_kept_doc, (k.doc IS NULL) AS no_annotation
                    FROM (SELECT doc, concept FROM '{EDGES}') e LEFT JOIN krc k USING (doc, concept)""")
    sp = pd.read_parquet(LV / "frames/remap_surviving.parquet")
    cr = sp[sp.created_by_remap]
    must(len(cr) == N_REMAP_CREATED, f"{N_REMAP_CREATED:,} remap-created links")
    con.register("cr_src", cr[["doc", "concept", "source_urls"]].explode("source_urls").rename(columns={"source_urls": "source"}))
    con.register("cr", cr[["doc", "concept"]])
    r = q("""SELECT (SELECT count(*) FROM er WHERE no_annotation), (SELECT count(*) FROM er JOIN cr USING (doc, concept) WHERE er.no_annotation)""")
    must(r[0] == r[1] == N_REMAP_CREATED, "links without their own annotation are exactly the remap-created links")
    con.execute("""CREATE TABLE rs AS SELECT c.doc, c.concept, min(k.rk_kept) rk_kept, max(k.pr) pr, max(k.n_kept_doc) n_kept_doc
                   FROM cr_src c LEFT JOIN kr k ON k.doc = c.doc AND k.concept = c.source GROUP BY 1, 2""")
    con.execute("""UPDATE er SET rk_kept = rs.rk_kept, pr = rs.pr, n_kept_doc = rs.n_kept_doc
                   FROM rs WHERE er.doc = rs.doc AND er.concept = rs.concept AND er.no_annotation""")
    no_rank = q("SELECT sum((rk_kept IS NULL)::INT) FROM er")[0]
    print("links without a rank (remap-created, source annotation not kept):", no_rank, flush=True)
    con.execute(f"""COPY (SELECT doc, concept, rk_kept::SMALLINT AS rank,
                         row_number() OVER (PARTITION BY doc ORDER BY pr DESC NULLS LAST, rk_kept NULLS LAST, concept)::SMALLINT AS rank_among_links,
                         pr::FLOAT AS pagerank, n_kept_doc::SMALLINT AS kept_concepts_in_paper,
                         (count(*) OVER (PARTITION BY doc))::SMALLINT AS links_in_paper
                  FROM er ORDER BY doc, rank_among_links)
                  TO '{OUT.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    r = q(f"SELECT count(*), count(DISTINCT (doc, concept)), sum((rank IS NULL)::INT), min(rank_among_links), max(rank_among_links) FROM '{OUT.as_posix()}'")
    must(r[0] == N_EDGES and r[1] == N_EDGES, "one row per link")
    must(r[2] == no_rank, "missing ranks only where reported")
    must(q(f"""SELECT count(*) FROM '{OUT.as_posix()}' o ANTI JOIN '{EDGES}' e USING (doc, concept)""")[0] == 0, "every row is a released link")
    groups = con.execute(f"""SELECT CASE WHEN rank = 1 THEN '1' WHEN rank <= 3 THEN '2-3' WHEN rank <= 5 THEN '4-5'
                                 WHEN rank <= 10 THEN '6-10' ELSE '11+' END g, count(*) n FROM '{OUT.as_posix()}' WHERE rank IS NOT NULL
                             GROUP BY 1 ORDER BY 1""").df()
    rt = pd.read_csv(LV / "rank_analysis/rank_analysis_tables.csv")
    ref = rt[(rt.table == "R1_by_rank_group") & (rt.rank_def == "rk_kept")].set_index("group").population_links
    for g, n in zip(groups.g, groups.n):
        must(int(ref[g]) == int(n), f"rank group {g}: {n:,} links as in the precision table")
    print("written", OUT, f"{OUT.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
