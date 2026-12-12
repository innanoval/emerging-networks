"""frames.py — sampling frames (populations) for validating paper–concept links.

Builds, from read-only project inputs, the frames the link-validation study draws from:

  remap_rows_fates.parquet  every one of the 67,175 remap input rows with exactly one fate
  remap_surviving.parquet   remapped (doc, target concept) pairs present in the final graph,
                            with source provenance and created_by_remap
  ai_frame.parquet          the 317 ai_agreed concepts with link counts and QIDs
  concept_flags.parquet     every concept node with n_links, is_ai, qid, h2_short, h3_disambig
  catchments.md             catchment sizes and pairwise overlaps of strata H1-H4, lists for review
  frames_report.md          every count and reconciliation

The remap targets are resolved by replaying code/08_build_graph_tables.py exactly (URL constructed from
the target name, LIME_LOW canonicalized to LIME, the same paper and pair filters), never 07's lookup.
Every step prints counts and raises on any unexplained gap.

Run:  python frames.py   (from this directory; about a minute)
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

T0 = time.time()

# ---------------------------------------------------------------- paths (inputs are read-only)
PROJ = Path("d:/Users/Inna/Desktop/Emerging Networks")
DP = PROJ / "data_processed"
EDGES = (DP / "kg/edges_paper_concept.parquet").as_posix()
NODES = DP / "kg/nodes_concepts.parquet"
CONCEPT_WIKIDATA = DP / "kg/concept_wikidata.csv"
REMAP = DP / "mislink_remap_docs.parquet"
EVIDENCE = PROJ / "results/vetting/mislink_evidence.csv"
VETTED = PROJ / "results/rq1/concept_bursts_vetted.csv"
ANN = (DP / "evidence/annotations/*.parquet").as_posix()
DOCS = (DP / "evidence/docs/*.parquet").as_posix()
DQ = (DP / "doc_quarters.parquet").as_posix()
DOC_EXCLUDE = (DP / "audit/doc_exclude.parquet").as_posix()
PAIR_EXCLUDE = DP / "concept_doc_exclusions.parquet"

OUT = Path(__file__).resolve().parent.parent / "frames"
assert OUT.as_posix().lower().endswith("link_validation/frames"), OUT

# Copied verbatim from code/08_build_graph_tables.py (lines 25-26).
WIKI = "http://en.wikipedia.org/wiki/"
LIME = "http://en.wikipedia.org/wiki/Local_Interpretable_Model-agnostic_Explanations"
LIME_LOW = "http://en.wikipedia.org/wiki/Local_interpretable_model-agnostic_explanations"

# Input sizes the study design relies on: a change means the inputs changed, so stop.
EXPECTED_INPUT = {"edges rows": 39_191_609, "edges distinct docs": 3_874_171, "remap rows": 67_175,
                  "remap sources": 45, "remap target names": 42, "ai_agreed concepts": 317}
# Reviewer's figures: verified and reported (match or discrepancy), not assumed.
REVIEWER = {"distinct (doc, target) pairs after canonicalization": 66_470,
            "pairs in final edges": 54_244, "pairs not in final edges": 12_226,
            "pairs lost: excluded papers": 9_001, "pairs lost: papers dated after 2024": 3_225,
            "surviving pairs with kept Wikifier annotation of target": 41_935,
            "surviving pairs created by the remap": 54_244 - 41_935,
            "ai_agreed concepts with edges": 316, "ai_agreed concepts without QID": 5,
            "A1 links (min(30, n) over AI concepts)": 9_480}

LOG: list[str] = []          # every printed line, reused in frames_report.md
REVIEW_ROWS: list[tuple] = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


class GapError(RuntimeError):
    pass


def must(cond, msg):
    if not cond:
        raise GapError("RECONCILIATION FAILED: " + msg)


def expect_input(name, got):
    must(got == EXPECTED_INPUT[name], f"{name}: expected {EXPECTED_INPUT[name]:,}, got {got:,}")
    say(f"  OK input {name} = {got:,}")


def vs_reviewer(name, got):
    exp = REVIEWER[name]
    status = "match" if got == exp else f"DIFFERS by {got - exp:+,}"
    REVIEW_ROWS.append((name, exp, got, status))
    say(f"  reviewer check: {name}: reviewer {exp:,}, found {got:,} -> {status}")


def q1(con, sql):
    return con.execute(sql).fetchone()


# ======================================================================= step 0: inputs
def load_inputs(con):
    say("== Step 0: inputs")
    rows, docs, pairs, nulls = q1(con, f"""SELECT count(*), count(DISTINCT doc), count(DISTINCT (doc, concept)),
        count(*) - count(doc) + count(*) - count(concept) FROM '{EDGES}'""")
    expect_input("edges rows", rows)
    expect_input("edges distinct docs", docs)
    must(pairs == rows, f"edges have {rows - pairs:,} duplicate (doc, concept) rows")
    must(nulls == 0, f"edges have {nulls} null doc/concept values")
    say(f"  edges: {rows:,} rows, {docs:,} docs, no duplicate pairs, no nulls")

    n_links = con.execute(f"SELECT concept, count(*) AS n_links FROM '{EDGES}' GROUP BY 1").fetchdf()
    must(int(n_links.n_links.sum()) == rows, "per-concept link counts do not sum to edge rows")

    nodes = pd.read_parquet(NODES, columns=["concept", "name", "ai_agreed"])
    must(nodes.concept.is_unique and nodes.concept.notna().all(), "node concept ids not unique / null")
    must(nodes.name.notna().all() and (nodes.name.str.len() > 0).all(), "node with empty name")
    must(nodes.ai_agreed.notna().all(), "ai_agreed has nulls")
    orphan = set(n_links.concept) - set(nodes.concept)
    must(not orphan, f"{len(orphan)} edge concepts have no node, e.g. {sorted(orphan)[:3]}")
    say(f"  nodes: {len(nodes):,} concepts; {len(n_links):,} have edges; every edge concept has a node")

    cw = pd.read_csv(CONCEPT_WIKIDATA, dtype=str, keep_default_na=False, encoding="utf-8")
    must(cw.concept.is_unique, "concept_wikidata.csv has duplicate concepts")
    must(set(cw.concept) == set(nodes.concept),
         f"concept_wikidata.csv concepts differ from nodes: {len(set(cw.concept) ^ set(nodes.concept))} differ")
    bad = cw[(cw.wikidata != "") & ~cw.wikidata.str.fullmatch(r"Q\d+")]
    must(bad.empty, f"{len(bad)} malformed QIDs, e.g. {bad.wikidata.head(3).tolist()}")
    say(f"  concept_wikidata.csv: {len(cw):,} rows (= nodes), {int((cw.wikidata != '').sum()):,} with QID, "
        f"{int((cw.wikidata == '').sum())} without")

    con.register("n_links_df", n_links)
    return n_links, nodes, cw.rename(columns={"wikidata": "qid"})[["concept", "qid"]]


# ======================================================================= step 1: remap frame
def remap_frame(con):
    say("== Step 1: remap frame (replaying code/08_build_graph_tables.py lines 31-55)")
    rm = pd.read_parquet(REMAP)
    must(list(rm.columns) == ["doc", "source", "target"], f"unexpected remap columns {list(rm.columns)}")
    must(int(rm.isna().sum().sum()) == 0, "remap has nulls")
    expect_input("remap rows", len(rm))
    expect_input("remap sources", rm.source.nunique())
    expect_input("remap target names", rm.target.nunique())
    must(not rm.duplicated().any(), "remap has fully duplicated rows")
    rm = rm.reset_index(drop=True)
    rm["row_id"] = np.arange(len(rm))
    say(f"  remap: {len(rm):,} rows, {rm.doc.nunique():,} docs; {int(rm.duplicated(['doc', 'target']).sum())} rows "
        f"repeat a (doc, target name) from another source")

    # 08 line 33-35: keep only accepted (source, target) pairs, construct the URL from the name.
    ev = pd.read_csv(EVIDENCE, keep_default_na=False)
    accepted = ev[ev.accepted.astype(str) == "True"][["source", "target"]]
    must(not accepted.duplicated().any(), "duplicate accepted mapping pairs")
    m = rm.merge(accepted.assign(accepted_pair=True), on=["source", "target"], how="left")
    must(len(m) == len(rm), "merge with accepted mappings changed the row count")
    m["accepted_pair"] = m.accepted_pair.fillna(False).astype(bool)
    say(f"  accepted mappings in evidence: {len(accepted)}; remap rows in an accepted mapping: "
        f"{int(m.accepted_pair.sum()):,}; not accepted (08 drops them): {int((~m.accepted_pair).sum()):,}")
    m["concept_built"] = WIKI + m.target.str.replace(" ", "_")
    m["concept"] = np.where(m.concept_built == LIME_LOW, LIME, m.concept_built)
    say(f"  constructed target URLs: {m.concept_built.nunique()} -> after LIME canonicalization "
        f"{m.concept.nunique()}; rows with LIME_LOW target: {int((m.concept_built == LIME_LOW).sum())}")

    # Paper / pair filters of 08 (meta: docs JOIN doc_quarters, year <= 2024, doc not in doc_exclude;
    # pair: (doc, pre-canonical concept) not in concept_doc_exclusions).
    con.register("rm_rows", m[["row_id", "doc", "concept_built", "concept", "accepted_pair"]])
    con.register("pair_ex", pd.read_parquet(PAIR_EXCLUDE))
    f = con.execute(f"""
        SELECT r.row_id,
               d.doc IS NOT NULL AS in_docs_index,
               q.doc IS NOT NULL AS in_doc_quarters,
               q.year,
               x.doc IS NOT NULL AS doc_excluded,
               p.doc IS NOT NULL AS pair_excluded,
               e.doc IS NOT NULL AS in_final_edges
        FROM rm_rows r
        LEFT JOIN (SELECT DISTINCT doc FROM '{DOCS}') d ON d.doc = r.doc
        LEFT JOIN '{DQ}' q ON q.doc = r.doc
        LEFT JOIN (SELECT DISTINCT doc FROM '{DOC_EXCLUDE}') x ON x.doc = r.doc
        LEFT JOIN pair_ex p ON p.doc = r.doc AND p.concept = r.concept_built
        LEFT JOIN (SELECT doc, concept FROM '{EDGES}' WHERE doc IN (SELECT doc FROM rm_rows)) e
               ON e.doc = r.doc AND e.concept = r.concept""").fetchdf()
    must(len(f) == len(m) and f.row_id.is_unique, "row-level filter join changed the row count")
    m = m.merge(f, on="row_id", how="inner", validate="1:1")
    must(len(m) == len(rm), "lost rows joining filter flags")

    # Exactly one fate per row, in this precedence order.
    conds = [
        (~m.accepted_pair, "other: mapping not accepted in evidence"),
        (~m.in_docs_index | ~m.in_doc_quarters, "other: doc missing from docs index / doc_quarters"),
        (m.doc_excluded, "excluded paper"),
        (m.year > 2024, "post-2024"),
        (m.pair_excluded, "other: (doc, concept) in concept_doc_exclusions"),
    ]
    m["fate"] = np.select([c for c, _ in conds], [n for _, n in conds], default="survives")
    # Replay vs reality: a row survives the replay exactly when its pair is in the final edges.
    pred, obs = m.fate == "survives", m.in_final_edges
    must((pred == obs).all(),
         f"replay disagrees with final edges for {int((pred != obs).sum())} rows "
         f"(predicted survive, absent: {int((pred & ~obs).sum())}; predicted lost, present: {int((~pred & obs).sum())})")
    say("  replay agrees with final edges for every row (fate 'survives' <=> pair present in edges)")

    say("  Overlap of the two paper-level losses (rows / distinct docs):")
    xt = pd.crosstab(m.doc_excluded, m.year > 2024, rownames=["doc_excluded"], colnames=["year>2024"])
    for line in xt.to_string().splitlines():
        say("    " + line)

    row_fates = m.fate.value_counts()
    say("  Row fates (67,175 input rows):")
    for k, v in row_fates.items():
        say(f"    {k:<50} {v:>7,}")
    must(int(row_fates.sum()) == len(rm), "row fates do not sum to input rows")
    say(f"    {'TOTAL':<50} {int(row_fates.sum()):>7,}  (= input rows)")

    # Pair level (distinct (doc, canonical target)).
    pf = m.groupby(["doc", "concept"]).fate.agg(["nunique", "first"])
    must((pf["nunique"] == 1).all(), f"{int((pf['nunique'] > 1).sum())} pairs carry more than one fate")
    pair_fates = pf["first"].value_counts()
    n_pairs = len(pf)
    n_pairs_noncanon = m[["doc", "concept_built"]].drop_duplicates().shape[0]
    say(f"  distinct (doc, target name/URL) pairs before canonicalization: {n_pairs_noncanon:,}; "
        f"after LIME canonicalization: {n_pairs:,} (LIME collapse {n_pairs_noncanon - n_pairs:,})")
    say("  Pair fates:")
    for k, v in pair_fates.items():
        say(f"    {k:<50} {v:>7,}")
    must(int(pair_fates.sum()) == n_pairs, "pair fates do not sum")
    say(f"    {'TOTAL':<50} {n_pairs:>7,}")
    vs_reviewer("distinct (doc, target) pairs after canonicalization", n_pairs)
    vs_reviewer("pairs in final edges", int(pair_fates.get("survives", 0)))
    vs_reviewer("pairs not in final edges", n_pairs - int(pair_fates.get("survives", 0)))
    vs_reviewer("pairs lost: excluded papers", int(pair_fates.get("excluded paper", 0)))
    vs_reviewer("pairs lost: papers dated after 2024", int(pair_fates.get("post-2024", 0)))
    other = {k: int(v) for k, v in pair_fates.items() if k.startswith("other")}
    say(f"  'other' fates: {other if other else 'none'}")

    # ---- created_by_remap: would the pair exist through the annotation path of 08 alone?
    say("  Annotation path for remap docs (08 line 53: kept_sq08 AND concept in universe, then LIME canon, pair filter)")
    vetted = pd.read_csv(VETTED, usecols=["url"], keep_default_na=False)
    universe = pd.DataFrame({"concept": sorted(set(vetted.url) | set(m.concept_built))})
    con.register("u", universe)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE ann_r AS
        SELECT a.doc, a.concept, a.kept_sq08 FROM '{ANN}' a WHERE a.doc IN (SELECT DISTINCT doc FROM rm_rows)""")
    n_ann = q1(con, "SELECT count(*), count(DISTINCT doc) FROM ann_r")
    say(f"    annotations of remap docs: {n_ann[0]:,} rows over {n_ann[1]:,} docs")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE meta_r AS
        SELECT d.doc FROM '{DOCS}' d JOIN '{DQ}' q USING (doc)
        WHERE q.year <= 2024 AND d.doc NOT IN (SELECT doc FROM '{DOC_EXCLUDE}')
          AND d.doc IN (SELECT DISTINCT doc FROM rm_rows)""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE annpath AS
        SELECT DISTINCT doc, CASE WHEN concept = '{LIME_LOW}' THEN '{LIME}' ELSE concept END AS concept FROM (
            SELECT a.doc, a.concept FROM ann_r a JOIN u USING (concept) WHERE a.kept_sq08)
        WHERE doc IN (SELECT doc FROM meta_r) AND (doc, concept) NOT IN (SELECT doc, concept FROM pair_ex)""")
    # Full replay of 08's links for these docs, compared with the final edges: must be identical.
    con.execute(f"""CREATE OR REPLACE TEMP TABLE replay AS
        SELECT DISTINCT doc, CASE WHEN concept = '{LIME_LOW}' THEN '{LIME}' ELSE concept END AS concept FROM (
            SELECT a.doc, a.concept FROM ann_r a JOIN u USING (concept) WHERE a.kept_sq08
            UNION ALL SELECT doc, concept_built FROM rm_rows WHERE accepted_pair)
        WHERE doc IN (SELECT doc FROM meta_r) AND (doc, concept) NOT IN (SELECT doc, concept FROM pair_ex)""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE edges_r AS
        SELECT doc, concept FROM '{EDGES}' WHERE doc IN (SELECT DISTINCT doc FROM rm_rows)""")
    a_only = q1(con, "SELECT count(*) FROM (SELECT * FROM replay EXCEPT SELECT * FROM edges_r)")[0]
    b_only = q1(con, "SELECT count(*) FROM (SELECT * FROM edges_r EXCEPT SELECT * FROM replay)")[0]
    n_rep, n_er = q1(con, "SELECT count(*) FROM replay")[0], q1(con, "SELECT count(*) FROM edges_r")[0]
    say(f"    full 08 replay for the {n_ann[1]:,} remap docs: {n_rep:,} links; final edges for those docs: {n_er:,}; "
        f"replay-only {a_only}, edges-only {b_only}")
    must(a_only == 0 and b_only == 0, "08 replay for remap docs does not reproduce the final edges")

    surv = m[m.fate == "survives"]
    sp = (surv.sort_values(["doc", "concept", "source"])
          .groupby(["doc", "concept"], sort=True)
          .agg(source_urls=("source", lambda s: sorted(set(s))), target_names=("target", lambda s: sorted(set(s))),
               n_rows=("row_id", "size"))
          .reset_index())
    sp["n_sources"] = sp.source_urls.map(len)
    con.register("sp_df", sp[["doc", "concept"]])
    flags = con.execute("""SELECT s.doc, s.concept,
            EXISTS (SELECT 1 FROM ann_r a WHERE a.doc = s.doc AND a.concept = s.concept AND a.kept_sq08) AS kept_ann_target,
            EXISTS (SELECT 1 FROM annpath p WHERE p.doc = s.doc AND p.concept = s.concept) AS via_annotation_path
        FROM sp_df s""").fetchdf()
    must(len(flags) == len(sp), "annotation flags changed row count")
    sp = sp.merge(flags, on=["doc", "concept"], how="inner", validate="1:1")
    sp["created_by_remap"] = ~sp.via_annotation_path
    must(len(sp) == int(pair_fates.get("survives", 0)), "surviving pair table size mismatch")
    n_kept, n_path = int(sp.kept_ann_target.sum()), int(sp.via_annotation_path.sum())
    n_created = int(sp.created_by_remap.sum())
    must(n_path + n_created == len(sp), "created_by_remap + annotation-path != surviving")
    diff = sp[sp.kept_ann_target != sp.via_annotation_path]
    say(f"    surviving pairs: {len(sp):,}; with kept_sq08 annotation of the target URL itself: {n_kept:,}; "
        f"present through 08's annotation path (incl. LIME_LOW annotations, universe, pair filter): {n_path:,}")
    say(f"    pairs where the two definitions differ: {len(diff)}"
        + (f" (concepts: {diff.concept.value_counts().to_dict()})" if len(diff) else ""))
    say(f"    created_by_remap (link exists only because of the remap): {n_created:,}")
    vs_reviewer("surviving pairs with kept Wikifier annotation of target", n_kept)
    vs_reviewer("surviving pairs created by the remap", n_created)

    # Per-target summary.
    per_t = (sp.groupby("concept").agg(surviving=("doc", "size"), created_by_remap=("created_by_remap", "sum"))
             .join(m.groupby("concept").agg(input_rows=("row_id", "size")))
             .reset_index().sort_values("surviving", ascending=False))
    must(int(per_t.surviving.sum()) == len(sp), "per-target surviving does not sum")

    m_out = m[["row_id", "doc", "source", "target", "concept_built", "concept", "fate", "accepted_pair",
               "in_docs_index", "in_doc_quarters", "year", "doc_excluded", "pair_excluded", "in_final_edges"]]
    sp_out = sp[["doc", "concept", "source_urls", "n_sources", "target_names", "n_rows", "kept_ann_target",
                 "via_annotation_path", "created_by_remap"]]
    return m_out, sp_out, row_fates, pair_fates, xt, per_t


# ======================================================================= step 2: AI frame
def ai_frame(nodes, n_links, cw):
    say("== Step 2: AI frame")
    ai = nodes[nodes.ai_agreed][["concept", "name"]].merge(n_links, on="concept", how="left").merge(cw, on="concept", how="left")
    expect_input("ai_agreed concepts", len(ai))
    must(ai.qid.notna().all(), "AI concept missing from concept_wikidata.csv")
    ai["n_links"] = ai.n_links.fillna(0).astype("int64")
    ai["qid"] = ai.qid.where(ai.qid != "", None)
    zero = ai[ai.n_links == 0]
    noqid = ai[ai.qid.isna()]
    say(f"  AI concepts: {len(ai)}; with edges: {int((ai.n_links > 0).sum())}; zero edges: {len(zero)} "
        f"{zero[['name', 'concept']].values.tolist()}")
    say(f"  AI concepts without QID: {len(noqid)}: {noqid[['name', 'n_links']].values.tolist()}")
    a1 = int(np.minimum(ai.n_links, 30).sum())
    say(f"  AI links: {int(ai.n_links.sum()):,}; A1 size with 30 per concept (all if fewer): {a1:,}; "
        f"concepts with < 30 links: {int(((ai.n_links > 0) & (ai.n_links < 30)).sum())}")
    vs_reviewer("ai_agreed concepts with edges", int((ai.n_links > 0).sum()))
    vs_reviewer("ai_agreed concepts without QID", len(noqid))
    vs_reviewer("A1 links (min(30, n) over AI concepts)", a1)
    return ai.sort_values("n_links", ascending=False)[["concept", "name", "n_links", "qid"]].reset_index(drop=True), zero, noqid


# ======================================================================= step 3: concept flags
PAREN = re.compile(r"^(.*\S)\s+\([^()]+\)$")   # "Attention (machine learning)" -> "Attention"


def base_name(name: str) -> str:
    mm = PAREN.match(name)
    return mm.group(1) if mm else name


def h2_reason(base: str) -> str:
    """'' if not H2, else the rule(s) that fired."""
    r = []
    if len(base) <= 5:
        r.append("short<=5")
    n_up = sum(c.isupper() for c in base)
    n_low = sum(c.islower() for c in base)
    if n_up >= 1 and n_low == 0:
        r.append("all_caps")
    elif (" " not in base and any(c.isdigit() for c in base) and n_up >= 2 and n_up >= n_low):
        r.append("acronym+digit")
    return "+".join(r)


def concept_flags(nodes, n_links, cw):
    say("== Step 3: concept flags")
    cf = nodes.merge(n_links, on="concept", how="left").merge(cw, on="concept", how="left")
    must(len(cf) == len(nodes), "flag merge changed rows")
    cf["n_links"] = cf.n_links.fillna(0).astype("int64")
    must(int(cf.n_links.sum()) == EXPECTED_INPUT["edges rows"], "n_links over nodes != edge rows")
    cf["is_ai"] = cf.ai_agreed.astype(bool)
    cf["qid"] = cf.qid.where(cf.qid != "", None)
    cf["base_name"] = cf.name.map(base_name)
    cf["h3_disambig"] = cf.name.map(lambda s: PAREN.match(s) is not None)
    cf["h2_reason"] = cf.base_name.map(h2_reason)
    cf["h2_short"] = cf.h2_reason != ""
    naive = cf[(cf.base_name.str.len() <= 6) & (cf.base_name == cf.base_name.str.upper())
               & cf.base_name.str.contains(r"[A-Z]")]
    named = {k: k in set(cf.base_name) for k in ["CNN", "LIME", "GRU"]}
    say(f"  naive H2 rule (base <= 6 chars, all upper case): {len(naive)} concepts, {int(naive.n_links.sum()):,} links; "
        f"examples present as concept names: {named}")
    say(f"  H2 rule: {int(cf.h2_short.sum())} concepts ({int(cf[cf.h2_short].n_links.sum()):,} links); "
        f"reasons {cf[cf.h2_short].h2_reason.value_counts().to_dict()}")
    say(f"  H3 rule: {int(cf.h3_disambig.sum())} concepts ({int(cf[cf.h3_disambig].n_links.sum()):,} links)")
    out = cf[["concept", "name", "n_links", "is_ai", "qid", "h2_short", "h3_disambig", "h2_reason", "base_name"]]
    return out.sort_values("n_links", ascending=False).reset_index(drop=True), naive


# ======================================================================= step 4: catchments
def catchments(cf, sp):
    say("== Step 4: catchments (eligible links per stratum)")
    created = sp[sp.created_by_remap][["doc", "concept"]].merge(cf, on="concept", how="left")
    must(created.name.notna().all(), "remap-created link with a concept missing from nodes")
    has_qid = cf.qid.notna()
    concept_sets = {"H2": cf.h2_short, "H3": cf.h3_disambig, "H4": cf.is_ai & has_qid}
    link_sets_h1 = {"H2": created.h2_short, "H3": created.h3_disambig, "H4": created.is_ai & created.qid.notna()}
    sizes = {"H1": (created.concept.nunique(), len(created))}
    for k, mask in concept_sets.items():
        sizes[k] = (int(mask.sum()), int(cf.loc[mask, "n_links"].sum()))
    sizes["H4 (any concept with QID)"] = (int(has_qid.sum()), int(cf.loc[has_qid, "n_links"].sum()))
    sizes["R0 (all links)"] = (int((cf.n_links > 0).sum()), int(cf.n_links.sum()))
    for k, (c, l) in sizes.items():
        say(f"  {k:<28} concepts {c:>6,}  links {l:>12,}")
    ov = pd.DataFrame(0, index=["H1", "H2", "H3", "H4"], columns=["H1", "H2", "H3", "H4"], dtype="int64")
    for k in ov.index:
        ov.loc[k, k] = sizes[k][1]
    for k in ["H2", "H3", "H4"]:
        ov.loc["H1", k] = ov.loc[k, "H1"] = int(link_sets_h1[k].sum())
    for a, b in [("H2", "H3"), ("H2", "H4"), ("H3", "H4")]:
        ov.loc[a, b] = ov.loc[b, a] = int(cf.loc[concept_sets[a] & concept_sets[b], "n_links"].sum())
    say("  pairwise overlaps (links):")
    for line in ov.to_string().splitlines():
        say("    " + line)
    # Concentration: link-level random draws from H2/H3 are dominated by a few concepts.
    conc = {}
    for k in ["H2", "H3"]:
        s = cf.loc[concept_sets[k]].sort_values("n_links", ascending=False)
        conc[k] = (float(s.n_links.head(10).sum() / s.n_links.sum()), s.name.head(3).tolist())
        say(f"  {k}: top-10 concepts hold {conc[k][0]:.1%} of eligible links (top 3: {conc[k][1]})")
    return sizes, ov, conc, created


# ======================================================================= reports
def md_table(df, cols=None):
    df = df if cols is None else df[cols]
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(df[c]) else "---" for c in df.columns) + "|"
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else ""
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return "" if v is None else str(v).replace("|", "\\|")
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def write_catchments(cf, sizes, ov, conc, naive):
    top_h2 = cf[cf.h2_short].head(40).reset_index(drop=True)
    top_h3 = cf[cf.h3_disambig].head(40).reset_index(drop=True)
    ai_h2 = cf[cf.h2_short & cf.is_ai]
    acr = cf[cf.h2_reason.str.contains("all_caps|acronym")]
    top_acr = acr.head(40).reset_index(drop=True)
    size_df = pd.DataFrame([(k, c, l) for k, (c, l) in sizes.items()], columns=["stratum", "concepts", "eligible links"])
    ovd = ov.reset_index().rename(columns={"index": "stratum"})
    txt = f"""# Catchments for the S0 selection-set strata

Generated by `code/frames.py`. Catchment = number of graph links (rows of `edges_paper_concept.parquet`)
eligible for a stratum. Nothing is drawn here.

## Rules

- **H1, remap-created**: surviving remapped pairs whose link exists only because of the remap, i.e. the pair is not
  produced by 08's annotation path (`kept_sq08`, concept in the universe, LIME canonicalized, pair filter).
  Source: `remap_surviving.parquet`, `created_by_remap = True`.
- **H2, short or acronym names** (`h2_short`). Let *base* be the Wikipedia title without a trailing parenthetical
  disambiguator. H2 if any of:
  1. `short<=5`: *base* has at most 5 characters (Data, Set, Law, BP, 5G, X, single Thai letters);
  2. `all_caps`: *base* has at least one upper-case letter and no lower-case letter (API, BERT, MATLAB, GPT-4,
     CIFAR-10, PASCAL VOC, COVID-19, HIV/AIDS);
  3. `acronym+digit`: *base* is one token containing a digit, with at least two upper-case letters and no more
     lower-case than upper-case letters (GPT-4o, SARS-CoV-2).
  The naive rule of SPEC v0.1 (*base* ≤ 6 characters and all upper case) matches {len(naive)} concepts
  ({int(naive.n_links.sum()):,} links), but none of its named examples: CNN, LIME and GRU are not concept names
  in the graph (their mislinked sources were removed and their links remapped to the full names).
- **H3, disambiguated names** (`h3_disambig`): the title ends in a parenthetical, `^(.*\\S)\\s+\\([^()]+\\)$`
  ("Attention (machine learning)"; "GF(2)" does not match).
- **H4, OpenAlex disagreement**: prerequisite only. The link's concept must be an AI concept (pool of SPEC §5.1)
  with a Wikidata QID. Whether the QID is absent from the paper's OpenAlex concepts is resolved later from the
  paper record (`textsource.fetch_papers`), so the final H4 catchment is a subset of the count below.
  The count for any concept with a QID is also given.

## Catchment sizes

{md_table(size_df)}

## Pairwise overlaps (links eligible for both strata; diagonal = catchment)

{md_table(ovd)}

H4 here is the prerequisite set (AI concept with QID); its final overlap will be smaller.

## Concentration warning

Link-level random draws are dominated by the largest concepts:
- H2: the top 10 concepts hold {conc['H2'][0]:.1%} of eligible links (top 3: {', '.join(conc['H2'][1])}).
- H3: the top 10 concepts hold {conc['H3'][0]:.1%} of eligible links (top 3: {', '.join(conc['H3'][1])}).
Consider drawing concepts first (or capping links per concept) when S0 is sampled.

## H2: top 40 concepts by link count

{md_table(top_h2.assign(rank=range(1, len(top_h2) + 1)), ['rank', 'name', 'n_links', 'h2_reason', 'is_ai', 'qid'])}

The length clause dominates: {int((cf.h2_reason == 'short<=5').sum()):,} of {int(cf.h2_short.sum()):,} H2 concepts
match only because they are ≤ 5 characters, mostly common English words (Data, Time, Law, Lead, Ore). The acronym
clauses alone (`all_caps` or `acronym+digit`) match {len(acr):,} concepts ({int(acr.n_links.sum()):,} links); if H2
should target acronyms only, restrict to `h2_reason` containing `all_caps` or `acronym`.

### H2 acronym clauses only: top 40 by link count

{md_table(top_acr.assign(rank=range(1, len(top_acr) + 1)), ['rank', 'name', 'n_links', 'h2_reason', 'is_ai', 'qid'])}

AI concepts matching H2: {len(ai_h2)} ({int(ai_h2.n_links.sum()):,} links): {', '.join(ai_h2.name.head(30))}{' …' if len(ai_h2) > 30 else ''}

## H3: top 40 concepts by link count

{md_table(top_h3.assign(rank=range(1, len(top_h3) + 1)), ['rank', 'name', 'n_links', 'is_ai', 'qid'])}
"""
    (OUT / "catchments.md").write_text(txt, encoding="utf-8")


def write_report(row_fates, pair_fates, xt, per_t, zero, noqid, runtime):
    rv = pd.DataFrame(REVIEW_ROWS, columns=["figure", "reviewer", "found", "status"])
    rf = row_fates.rename_axis("fate").reset_index(name="rows")
    pf = pair_fates.rename_axis("fate").reset_index(name="pairs")
    txt = f"""# Sampling frames: counts and reconciliation

Generated by `code/frames.py` in {runtime:.0f} s. Inputs are read-only files of the project
(`Emerging Networks/data_processed`, `results/vetting/mislink_evidence.csv`, `results/rq1/concept_bursts_vetted.csv`).
Every reconciliation below is asserted in the script; it stops on any gap.

## Reviewer figures

{md_table(rv)}

## Remap frame

Targets are resolved as in `code/08_build_graph_tables.py`: URL = `http://en.wikipedia.org/wiki/` + name with
spaces → underscores; the lower-case LIME URL is canonicalized to the upper-case one; papers must be in the docs
index and `doc_quarters` with year ≤ 2024 and not in `audit/doc_exclude.parquet`; pairs in
`concept_doc_exclusions.parquet` are removed. Fate precedence: mapping not accepted → doc missing → excluded paper →
post-2024 → pair exclusion → survives. The replay agrees with the final edges for every row, and a full replay of
08 for all remap docs reproduces their final edges exactly.

### Row fates (every input row exactly once)

{md_table(rf)}
| **total** | **{int(row_fates.sum()):,}** |

### Pair fates (distinct (doc, canonical target))

{md_table(pf)}
| **total** | **{int(pair_fates.sum()):,}** |

Overlap of paper-level losses at row level (doc_excluded × year > 2024); excluded papers take precedence:

```
{xt.to_string()}
```

### Per target concept

{md_table(per_t.rename(columns={'concept': 'target concept'}))}

## AI frame

`ai_frame.parquet`: {EXPECTED_INPUT['ai_agreed concepts']} `ai_agreed` concepts.
Zero-edge AI concepts: {', '.join(f"{a} ({b})" for a, b in zero[['name', 'concept']].values) or 'none'}.
AI concepts without QID: {', '.join(f"{a} ({b:,} links)" for a, b in noqid[['name', 'n_links']].values) or 'none'}.

## Log

```
{chr(10).join(LOG)}
```
"""
    (OUT / "frames_report.md").write_text(txt, encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads TO 32")
    n_links, nodes, cw = load_inputs(con)
    m, sp, row_fates, pair_fates, xt, per_t = remap_frame(con)
    ai, zero, noqid = ai_frame(nodes, n_links, cw)
    cf, naive = concept_flags(nodes, n_links, cw)
    sizes, ov, conc, created = catchments(cf, sp)

    say("== Writing outputs to " + OUT.as_posix())
    for name, df in [("remap_rows_fates", m), ("remap_surviving", sp), ("ai_frame", ai),
                     ("concept_flags", cf)]:
        p = OUT / f"{name}.parquet"
        df.to_parquet(p, index=False)
        back = pd.read_parquet(p)
        must(len(back) == len(df) and list(back.columns) == list(df.columns), f"{name}: re-read mismatch")
        say(f"  {name}.parquet: {len(back):,} rows (re-read OK)")
    write_catchments(cf, sizes, ov, conc, naive)
    runtime = time.time() - T0
    say(f"== Done in {runtime:.1f} s")
    write_report(row_fates, pair_fates, xt, per_t, zero, noqid, runtime)
    say("  catchments.md, frames_report.md written")


if __name__ == "__main__":
    try:
        main()
    except GapError as e:
        print("\n" + "!" * 80 + "\n" + str(e) + "\n" + "!" * 80, file=sys.stderr, flush=True)
        sys.exit(2)
