"""Quarterly observation tables for the temporal concept graph, following the specification's records.

Writes ConceptQuarter, ConceptPairQuarter and ConceptSubfieldQuarter equivalents plus denominators, for
2010-2024, using vetted concepts. Quarters of 1 January papers come from the hash assignment in 03; n_observed
counts only papers with a real date, for lead-lag robustness. Counts are kept unfiltered; thresholds apply
when projecting networks.

Two subfield definitions are written:
  concept_subfield_quarter, subfield_quarter_docs          each paper's primary subfield (RQ2, 13, 14, 27)
  concept_subfield_quarter_all, subfield_quarter_docs_all  every subfield of any of the paper's OpenAlex topics,
                                                           plus its primary subfield (subfield bursts, 20/21/23)
doc_subfields holds the per-paper memberships (1 to 4 per paper) behind the _all tables. Subfields and fields
come from the pinned hierarchy code/openalex_hierarchy.csv.

Concept exclusion (EXCLUDE_CONCEPTS, see concept_filter.py) is applied to the final canonical concept of every
link, in both the annotation and the remap branch. Every check raises on failure.
"""
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concept_filter import excluded_concepts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EV = (ROOT / "data_processed/evidence").as_posix()
DQ = (ROOT / "data_processed/doc_quarters.parquet").as_posix()
V = ROOT / "results/vetting"
HIERARCHY = ROOT / "code/openalex_hierarchy.csv"
# Corpus variant: "" is the main cleaned corpus; others are sensitivity runs with their own output folders.
CORPUS = os.environ.get("CORPUS", "")
SUFFIX = "_" + CORPUS if CORPUS else ""
AUDIT = ROOT / "data_processed/audit"
DOC_EXCLUDE = (AUDIT / ("doc_exclude_" + CORPUS + ".parquet" if CORPUS in ("no_abstract", "late_records") else "doc_exclude.parquet")).as_posix()
KEPT = "kept_lin09" if CORPUS == "lin09" else "kept_sq08"
RQ1 = ROOT / ("results/rq1" + SUFFIX)
REMAP = ROOT / "data_processed/mislink_remap_docs.parquet"
CONCEPT_DOC_EX = ROOT / "data_processed/concept_doc_exclusions.parquet"
OUT = ROOT / ("data_processed/graph" + SUFFIX)
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
LIME = "http://en.wikipedia.org/wiki/Local_Interpretable_Model-agnostic_Explanations"
LIME_LOW = "http://en.wikipedia.org/wiki/Local_interpretable_model-agnostic_explanations"


class CheckFailed(AssertionError):
    pass


def gate(con, name, sql, expect=0):
    """Run a check query returning one value; print it and raise unless it equals expect."""
    v = con.execute(sql).fetchone()[0]
    ok = v == expect
    print("CHECK", name, v, "OK" if ok else f"FAILED (expected {expect})", flush=True)
    if not ok:
        raise CheckFailed(f"{name}: {v}, expected {expect}")
    return v


def load_hierarchy():
    h = pd.read_csv(HIERARCHY, dtype=str, keep_default_na=False)
    if not (h.subfield.is_unique and (h.subfield != "").all() and (h.field != "").all()):
        raise CheckFailed(f"{HIERARCHY}: subfield ids must be unique and every subfield needs a field")
    return h[["subfield", "field"]]


def build_doc_subfields(con):
    """doc_subfields(doc, subfield, field, is_primary): distinct subfields of the paper's topics plus its primary
    subfield, for every eligible paper (meta left-joined to topics). Fields come from the pinned hierarchy."""
    con.register("hier", load_hierarchy())
    con.execute(f"""CREATE OR REPLACE TABLE doc_topic_subfields AS
        SELECT DISTINCT m.doc, t.subfield FROM meta m JOIN '{EV}/topics/*.parquet' t USING (doc) WHERE t.subfield IS NOT NULL""")
    con.execute("""CREATE OR REPLACE TABLE doc_subfields AS
        WITH u AS (SELECT doc, subfield FROM doc_topic_subfields
                   UNION SELECT doc, subfield FROM meta WHERE subfield IS NOT NULL)
        SELECT u.doc, u.subfield, h.field, u.subfield = m.subfield AS is_primary
        FROM meta m JOIN u ON u.doc = m.doc LEFT JOIN hier h ON h.subfield = u.subfield""")
    n_docs, no_topics, added = con.execute("""SELECT count(*),
            count(*) FILTER (WHERE doc NOT IN (SELECT doc FROM doc_topic_subfields)),
            count(*) FILTER (WHERE subfield IS NOT NULL AND doc IN (SELECT doc FROM doc_topic_subfields)
                             AND (doc, subfield) NOT IN (SELECT doc, subfield FROM doc_topic_subfields))
        FROM meta""").fetchone()
    print(f"doc_subfields: {con.execute('SELECT count(*) FROM doc_subfields').fetchone()[0]} memberships of {n_docs} papers; "
          f"fallback rows (papers without topics, primary only) {no_topics}; added-primary rows (primary not among topic subfields) {added}", flush=True)
    dist = con.execute("SELECT k, count(*) FROM (SELECT m.doc, count(s.subfield) AS k FROM meta m LEFT JOIN doc_subfields s USING (doc) GROUP BY 1) GROUP BY 1 ORDER BY 1").fetchall()
    print("papers by number of subfield memberships", dist, flush=True)


def check_subfield_tables(con, csq, sqd, csq_all, sqd_all):
    """Section 2.6 checks of the spec: recounts, per-document primary equality, bounds, keys, quarter coverage."""
    gate(con, "membership subfield missing from hierarchy", "SELECT count(*) FROM doc_subfields WHERE field IS NULL")
    gate(con, "null or duplicate doc_subfields keys", "SELECT count(*) - count(DISTINCT (doc, subfield)) + count(*) FILTER (WHERE doc IS NULL OR subfield IS NULL) FROM doc_subfields")
    gate(con, "papers with 0 or more than 4 memberships", """SELECT count(*) FROM (SELECT m.doc, count(s.subfield) AS k FROM meta m
        LEFT JOIN doc_subfields s USING (doc) GROUP BY 1) WHERE k NOT BETWEEN 1 AND 4""")
    gate(con, "papers without exactly one primary membership", """SELECT count(*) FROM (SELECT m.doc, count(*) FILTER (WHERE s.is_primary) AS k
        FROM meta m LEFT JOIN doc_subfields s USING (doc) GROUP BY 1) WHERE k <> 1""")
    gate(con, "primary membership field differs from the paper's primary field", """SELECT count(*) FROM doc_subfields s JOIN meta m USING (doc)
        WHERE s.is_primary AND (s.subfield IS DISTINCT FROM m.subfield OR s.field IS DISTINCT FROM m.field)""")

    # Independent recount: one (link, membership) pair per row of links joined to doc_subfields.
    pairs, pairs_obs = con.execute("""SELECT count(*), sum(m.observed::INT) FROM links l JOIN doc_subfields s USING (doc) JOIN meta m USING (doc)""").fetchone()
    tot, tot_obs = con.execute(f"SELECT sum(n), sum(n_observed) FROM '{csq_all}'").fetchone()
    gate(con, "sum(n) of concept_subfield_quarter_all minus (link, membership) pairs", f"SELECT {tot} - {pairs}")
    gate(con, "sum(n_observed) of concept_subfield_quarter_all minus observed (link, membership) pairs", f"SELECT {tot_obs} - {pairs_obs}")
    gate(con, "subfield_quarter_docs_all n_docs differs from doc_subfields count (by quarter)", f"""SELECT count(*) FROM
        (SELECT quarter, sum(n_docs) AS a, sum(n_observed) AS ao FROM '{sqd_all}' GROUP BY 1) x
        FULL OUTER JOIN (SELECT m.quarter, count(*) AS b, sum(m.observed::INT) AS bo FROM doc_subfields s JOIN meta m USING (doc) GROUP BY 1) y USING (quarter)
        WHERE x.a IS DISTINCT FROM y.b OR x.ao IS DISTINCT FROM y.bo""")

    # Primary equality: each paper's primary membership selected before aggregation, keyed full-outer diff.
    for name, a, b, key, cols in (
            ("concept_subfield_quarter", f"""SELECT l.concept, s.subfield, s.field, m.quarter, count(*) AS n, sum(m.observed::INT) AS n_observed
                FROM links l JOIN doc_subfields s USING (doc) JOIN meta m USING (doc) WHERE s.is_primary GROUP BY 1, 2, 3, 4""", csq,
             ("concept", "subfield", "quarter"), ("field", "n", "n_observed")),
            ("subfield_quarter_docs", """SELECT s.subfield, s.field, m.quarter, count(*) AS n_docs, sum(m.observed::INT) AS n_observed
                FROM doc_subfields s JOIN meta m USING (doc) WHERE s.is_primary GROUP BY 1, 2, 3""", sqd, ("subfield", "quarter"), ("field", "n_docs", "n_observed"))):
        on = " AND ".join(f"x.{k} IS NOT DISTINCT FROM y.{k}" for k in key)
        diff = " OR ".join(f"x.{c} IS DISTINCT FROM y.{c}" for c in cols)
        gate(con, f"primary selection from doc_subfields vs {name} (keyed full-outer diff)",
             f"SELECT count(*) FROM ({a}) x FULL OUTER JOIN '{b}' y ON {on} WHERE x.{key[0]} IS NULL OR y.{key[0]} IS NULL OR {diff}")

    # Bounds: per (concept, quarter), n <= sum over subfields of n_all <= 4 n, with the global table as reference (keyed).
    gate(con, "concept-quarters outside n <= sum(n_all) <= 4n (keyed full-outer)", f"""SELECT count(*) FROM
        (SELECT concept, quarter, sum(n) AS s FROM '{csq_all}' GROUP BY 1, 2) x FULL OUTER JOIN concept_quarter_src c USING (concept, quarter)
        WHERE x.s IS NULL OR c.n IS NULL OR x.s < c.n OR x.s > 4 * c.n""")

    # Keys and quarter coverage.
    for t, key in ((csq_all, "concept, subfield, quarter"), (sqd_all, "subfield, quarter"), (csq, "concept, subfield, quarter"), (sqd, "subfield, quarter")):
        nn = " OR ".join(f"{k.strip()} IS NULL" for k in key.split(",")) + " OR field IS NULL"
        gate(con, f"null or duplicate keys in {Path(t).stem}", f"SELECT count(*) - count(DISTINCT ({key})) + count(*) FILTER (WHERE {nn}) FROM '{t}'")
        gate(con, f"quarters of {Path(t).stem} outside 2010Q1-2024Q4", f"SELECT count(*) FROM '{t}' WHERE quarter NOT IN (SELECT q FROM quarters)")
        gate(con, f"quarters 2010Q1-2024Q4 missing from {Path(t).stem}", f"SELECT count(*) FROM quarters WHERE q NOT IN (SELECT DISTINCT quarter FROM '{t}')")
    gate(con, "subfield of concept_subfield_quarter_all missing from subfield_quarter_docs_all", f"""SELECT count(*) FROM
        (SELECT DISTINCT subfield, quarter FROM '{csq_all}') WHERE (subfield, quarter) NOT IN (SELECT subfield, quarter FROM '{sqd_all}')""")

    n_pairs, n_keep = con.execute(f"SELECT count(*), count(*) FILTER (WHERE t >= 10) FROM (SELECT concept, subfield, sum(n) AS t FROM '{csq_all}' GROUP BY 1, 2)").fetchone()
    p_pairs, p_keep = con.execute(f"SELECT count(*), count(*) FILTER (WHERE t >= 10) FROM (SELECT concept, subfield, sum(n) AS t FROM '{csq}' GROUP BY 1, 2)").fetchone()
    print(f"REPORT concept-subfield pairs with 10+ papers: all-topic {n_keep} of {n_pairs}; primary {p_keep} of {p_pairs}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(RQ1 / "concept_bursts_vetted.csv", usecols=["url"], keep_default_na=False)
    remap = pd.read_parquet(REMAP)
    evidence = pd.read_csv(V / "mislink_evidence.csv", keep_default_na=False)
    accepted = evidence[evidence.accepted.astype(str) == "True"][["source", "target"]]
    remap = remap.merge(accepted, on=["source", "target"])
    remap["concept"] = "http://en.wikipedia.org/wiki/" + remap.target.str.replace(" ", "_")
    universe = pd.DataFrame({"concept": sorted(set(res.url) | set(remap.concept))})
    excluded = sorted(excluded_concepts())
    print("excluded concepts", len(excluded), flush=True)

    con = duckdb.connect((OUT / "_work.duckdb").as_posix())
    con.execute("SET threads TO 32; SET preserve_insertion_order = false")
    con.register("u", universe)
    con.register("rm", remap[["doc", "concept"]])
    con.register("xc", pd.DataFrame({"concept": pd.Series(excluded, dtype=str)}))
    con.register("quarters", pd.DataFrame({"q": QUARTERS}))
    ex = pd.read_parquet(CONCEPT_DOC_EX)
    if CORPUS == "share02":
        ex = pd.concat([ex, pd.read_parquet(AUDIT / "links_share02.parquet")])
    con.register("ex", ex)
    con.execute(f"""CREATE OR REPLACE TABLE meta AS
        SELECT d.doc, q.quarter, q.quarter_observed AS observed, d.primary_subfield AS subfield, d.primary_field AS field,
               d.has_abstract
        FROM '{EV}/docs/*.parquet' d JOIN '{DQ}' q USING (doc) WHERE q.year <= 2024 AND d.doc NOT IN (SELECT doc FROM '{DOC_EXCLUDE}')""")
    # Links before concept exclusion: both branches, LIME canonicalized, then the exclusion applied to the final concept.
    con.execute(f"""CREATE OR REPLACE TABLE links_canonical AS
        SELECT DISTINCT doc, CASE WHEN concept = '{LIME_LOW}' THEN '{LIME}' ELSE concept END AS concept FROM (
            SELECT a.doc, a.concept FROM '{EV}/annotations/*.parquet' a JOIN u USING (concept) WHERE a.{KEPT}
            UNION ALL SELECT doc, concept FROM rm)
        WHERE doc IN (SELECT doc FROM meta) AND (doc, concept) NOT IN (SELECT doc, concept FROM ex)""")
    if excluded:
        con.execute("CREATE OR REPLACE TABLE links AS SELECT * FROM links_canonical WHERE concept NOT IN (SELECT concept FROM xc)")
        # C5: the exclusion removes exactly the (doc, concept) keys of the listed concepts, and nothing else.
        gate(con, "links not in the unfiltered canonical links", "SELECT count(*) FROM (SELECT doc, concept FROM links EXCEPT SELECT doc, concept FROM links_canonical)")
        gate(con, "removed links that are not of a listed concept", """SELECT count(*) FROM (SELECT doc, concept FROM links_canonical EXCEPT SELECT doc, concept FROM links)
            WHERE concept NOT IN (SELECT concept FROM xc)""")
        gate(con, "links of listed concepts kept", "SELECT count(*) FROM links WHERE concept IN (SELECT concept FROM xc)")
        print("links removed by the exclusion", con.execute("SELECT count(*) FROM links_canonical WHERE concept IN (SELECT concept FROM xc)").fetchone()[0], flush=True)
    else:
        con.execute("DROP TABLE IF EXISTS links; ALTER TABLE links_canonical RENAME TO links")
    con.execute("DROP TABLE IF EXISTS links_canonical")
    print("links", con.execute("SELECT count(*), count(DISTINCT concept), count(DISTINCT doc) FROM links").fetchone(), flush=True)
    build_doc_subfields(con)

    def export(name, sql):
        path = (OUT / f"{name}.parquet").as_posix()
        con.execute(f"COPY ({sql}) TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        print(name, con.execute(f"SELECT count(*) FROM '{path}'").fetchone()[0], flush=True)
        return path

    lp = export("links", "SELECT l.doc, l.concept, m.quarter, m.observed, m.subfield, m.field FROM links l JOIN meta m USING (doc)")
    cq = export("concept_quarter", """SELECT l.concept, m.quarter, count(*) AS n, sum(m.observed::INT) AS n_observed
        FROM links l JOIN meta m USING (doc) GROUP BY 1, 2""")
    csq = export("concept_subfield_quarter", """SELECT l.concept, m.subfield, m.field, m.quarter, count(*) AS n, sum(m.observed::INT) AS n_observed
        FROM links l JOIN meta m USING (doc) GROUP BY 1, 2, 3, 4""")
    sqd = export("subfield_quarter_docs", "SELECT subfield, field, quarter, count(*) AS n_docs, sum(observed::INT) AS n_observed FROM meta GROUP BY 1, 2, 3")
    csq_all = export("concept_subfield_quarter_all", """SELECT l.concept, s.subfield, s.field, m.quarter, count(*) AS n, sum(m.observed::INT) AS n_observed
        FROM links l JOIN doc_subfields s USING (doc) JOIN meta m USING (doc) GROUP BY 1, 2, 3, 4""")
    sqd_all = export("subfield_quarter_docs_all", """SELECT s.subfield, s.field, m.quarter, count(*) AS n_docs, sum(m.observed::INT) AS n_observed
        FROM doc_subfields s JOIN meta m USING (doc) GROUP BY 1, 2, 3""")
    export("doc_subfields", "SELECT doc, subfield, field, is_primary FROM doc_subfields")
    qd = export("quarter_docs", "SELECT quarter, count(*) AS n_docs, sum(observed::INT) AS n_observed FROM meta GROUP BY 1")
    cpq = export("concept_pair_quarter", """SELECT a.concept AS low, b.concept AS high, m.quarter, count(*) AS n, sum(m.observed::INT) AS n_observed
        FROM links a JOIN links b ON a.doc = b.doc AND a.concept < b.concept JOIN meta m ON a.doc = m.doc GROUP BY 1, 2, 3""")

    # Independent reference for the global counts, straight from links and meta (not from the exported files).
    con.execute("""CREATE OR REPLACE TABLE concept_quarter_src AS SELECT l.concept, m.quarter, count(*) AS n, sum(m.observed::INT) AS n_observed
        FROM links l JOIN meta m USING (doc) GROUP BY 1, 2""")
    gate(con, "exported links differ from the links table", f"SELECT (SELECT count(*) FROM (SELECT doc, concept FROM '{lp}' EXCEPT SELECT doc, concept FROM links)) "
         f"+ (SELECT count(*) FROM links) - (SELECT count(*) FROM '{lp}')")
    gate(con, "concept_quarter vs independent recount (keyed full-outer diff)", f"""SELECT count(*) FROM '{cq}' x FULL OUTER JOIN concept_quarter_src y USING (concept, quarter)
        WHERE x.n IS DISTINCT FROM y.n OR x.n_observed IS DISTINCT FROM y.n_observed""")
    gate(con, "self or reversed pairs", f"SELECT count(*) FROM '{cpq}' WHERE low >= high")
    gate(con, "null or duplicate pair keys", f"SELECT count(*) - count(DISTINCT (low, high, quarter)) + count(*) FILTER (WHERE low IS NULL OR high IS NULL OR quarter IS NULL) FROM '{cpq}'")
    gate(con, "pair endpoints without a concept-quarter row", f"""SELECT count(*) FROM '{cpq}' p LEFT JOIN '{cq}' a ON p.low = a.concept AND p.quarter = a.quarter
        LEFT JOIN '{cq}' b ON p.high = b.concept AND p.quarter = b.quarter WHERE a.n IS NULL OR b.n IS NULL""")
    gate(con, "pair count above low endpoint", f"SELECT count(*) FROM '{cpq}' p JOIN '{cq}' c ON p.low = c.concept AND p.quarter = c.quarter WHERE p.n > c.n")
    gate(con, "pair count above high endpoint", f"SELECT count(*) FROM '{cpq}' p JOIN '{cq}' c ON p.high = c.concept AND p.quarter = c.quarter WHERE p.n > c.n")
    gate(con, "primary subfield counts differ from global (keyed full-outer diff)", f"""SELECT count(*) FROM (SELECT concept, quarter, sum(n) AS s, sum(n_observed) AS so FROM '{csq}' GROUP BY 1, 2) x
        FULL OUTER JOIN '{cq}' c USING (concept, quarter) WHERE x.s IS DISTINCT FROM c.n OR x.so IS DISTINCT FROM c.n_observed""")
    # Document denominators come from meta only, so the concept exclusion cannot change them.
    gate(con, "quarter_docs total differs from eligible papers", f"SELECT (SELECT sum(n_docs) FROM '{qd}') - (SELECT count(*) FROM meta)")
    gate(con, "subfield_quarter_docs differs from quarter_docs (keyed full-outer diff)", f"""SELECT count(*) FROM (SELECT quarter, sum(n_docs) AS a, sum(n_observed) AS ao FROM '{sqd}' GROUP BY 1) x
        FULL OUTER JOIN '{qd}' q USING (quarter) WHERE x.a IS DISTINCT FROM q.n_docs OR x.ao IS DISTINCT FROM q.n_observed""")
    if excluded:
        for t, cols in ((lp, ["concept"]), (cq, ["concept"]), (csq, ["concept"]), (csq_all, ["concept"]), (cpq, ["low", "high"])):
            for c in cols:
                gate(con, f"listed concepts in {Path(t).stem}.{c}", f"SELECT count(*) FROM '{t}' WHERE {c} IN (SELECT concept FROM xc)")
    check_subfield_tables(con, csq, sqd, csq_all, sqd_all)
    print("pairs per year", con.execute(f"SELECT substr(quarter,1,4), count(*) FROM '{cpq}' GROUP BY 1 ORDER BY 1").fetchall(), flush=True)


if __name__ == "__main__":
    main()
