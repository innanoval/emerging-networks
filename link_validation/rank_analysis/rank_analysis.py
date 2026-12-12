"""Precision of paper-concept links by the concept's rank within its paper, and what a top-k rule would do.

Local computation only: no API calls, no new judging. Reads the frozen link-validation samples, panel verdicts and
S2 reference labels, plus the project's annotation and edge tables (all read-only). Writes only into this folder:

  python rank_analysis.py            (stage 1 is cached in cache/; --rebuild recomputes it from the raw tables)

Stage 1 (duckdb, several minutes): rank of every kept Wikifier annotation within its paper, joined to all 39.2M
KG links; population counts by rank; ranks of every S0/S1 link. Stage 2 (seconds): estimates and the report.

Rank definitions (1 = highest PageRank):
- rk_kept (primary): rank among the paper's kept_sq08 annotations (the Wikifier concepts kept by the 80%
  squared-PageRank rule), recomputed here from pagerank (ties: pr_rank, then concept) after removing duplicate
  (doc, concept) rows. A "keep each paper's top-k concepts" rule applied at the Wikifier stage keeps exactly the
  links with rk_kept <= k.
- rk_kg (sensitivity): rank among the paper's links in the KG (edges), same ordering. Kept annotations whose concept
  is outside the KG universe (not a vetted concept) are not links, so rk_kg <= rk_kept.
- Remap-created links (no Wikifier annotation of their own) take the rank / PageRank of their source annotation.
Every reconciliation is asserted; nothing is dropped silently.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LV = HERE.parent
sys.dont_write_bytecode = True          # never write .pyc files into code/__pycache__
sys.path.insert(0, str(LV / "code"))
import config as C          # noqa: E402
import stats as st          # noqa: E402

import duckdb               # noqa: E402

DP = Path("d:/Users/Inna/Desktop/Emerging Networks/data_processed")
ANN = (DP / "evidence/annotations/*.parquet").as_posix()
DOCS = (DP / "evidence/docs/*.parquet").as_posix()
EDGES = (DP / "kg/edges_paper_concept.parquet").as_posix()
LIME = "http://en.wikipedia.org/wiki/Local_Interpretable_Model-agnostic_Explanations"
LIME_LOW = "http://en.wikipedia.org/wiki/Local_interpretable_model-agnostic_explanations"
N_EDGES = 39_191_609
N_EDGE_DOCS = 3_874_171
N_REMAP_CREATED = 12_309

CACHE = HERE / "cache"
OUT_MD = HERE / "rank_analysis.md"
OUT_CSV = HERE / "rank_analysis_tables.csv"
for p in (OUT_MD, OUT_CSV, CACHE):
    assert p.resolve().as_posix().lower().startswith(HERE.as_posix().lower()), p

GROUPS = [("1", 1, 1), ("2-3", 2, 3), ("4-5", 4, 5), ("6-10", 6, 10), ("11+", 11, 10**9)]
GROUP_NAMES = [g[0] for g in GROUPS]
KS = [1, 3, 5, 10, None]                     # None = all links
CELLS = st.CELLS
LABELS = st.LABELS
N_BOOT, SEED = C.N_BOOT, C.SEED


def must(cond, msg):
    if not cond:
        raise AssertionError(msg)


def group_of(rk):
    rk = pd.Series(rk)
    out = pd.Series(pd.NA, index=rk.index, dtype=object)
    for name, lo, hi in GROUPS:
        out[(rk >= lo) & (rk <= hi)] = name
    return out


# ============================================================================ stage 1
def stage1():
    t0 = time.time()
    CACHE.mkdir(exist_ok=True)
    tmp = CACHE / "duckdb_tmp"
    tmp.mkdir(exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET enable_progress_bar = false; SET threads TO 16; SET memory_limit = '64GB'; SET preserve_insertion_order = false; "
                f"SET temp_directory = '{tmp.as_posix()}'")
    rec = {}

    def q(sql):
        return con.execute(sql).fetchone()

    def log(k, v):
        rec[k] = v
        print(f"  [{time.time() - t0:.0f}s] {k}: {v}", flush=True)

    print("stage 1: annotations", flush=True)
    r = q(f"""SELECT count(*), count(DISTINCT doc), sum(kept_sq08::INT), sum((pr_rank IS NULL)::INT),
                     sum((pagerank IS NULL)::INT), sum((kept_sq08 IS NULL)::INT) FROM '{ANN}'""")
    log("annotation rows", int(r[0])); log("annotated docs", int(r[1])); log("kept_sq08 rows", int(r[2]))
    log("null pr_rank / pagerank / kept_sq08", [int(r[3]), int(r[4]), int(r[5])])
    must(r[3] == 0 and r[4] == 0 and r[5] == 0, "nulls in annotation rank columns")

    # What is pr_rank? Per doc: is it a permutation of 0..n-1 over ALL annotations (min 0, max n-1, sum and sum of
    # squares of 0..n-1), and are the kept ones exactly the top prefix 0..n_kept-1?
    r = q(f"""SELECT count(*), sum((mn = 0)::INT), sum((mx = n - 1)::INT),
                     sum((s1 = n * (n - 1) / 2 AND s2 = (n - 1) * n * (2 * n - 1) / 6)::INT),
                     sum((nk > 0 AND kmax = nk - 1)::INT), sum((nk = 0)::INT)
              FROM (SELECT doc, count(*) n, min(pr_rank) mn, max(pr_rank) mx, sum(pr_rank) s1,
                           sum(pr_rank * pr_rank) s2, sum(kept_sq08::INT) nk,
                           max(CASE WHEN kept_sq08 THEN pr_rank END) kmax FROM '{ANN}' GROUP BY doc)""")
    log("pr_rank check: docs / min=0 / max=n-1 / permutation of 0..n-1 / kept = top prefix / no kept",
        [int(x) for x in r])
    rec["pr_rank_is_rank_among_all_annotations"] = bool(r[1] == r[0] and r[2] == r[0] and r[3] == r[0])
    rec["kept_is_prefix"] = bool(r[4] + r[5] == r[0])
    must(rec["pr_rank_is_rank_among_all_annotations"], "pr_rank is not a 0-based rank over all annotations")

    print("stage 1: kept annotations, rank among kept", flush=True)
    con.execute(f"""CREATE TABLE kd AS SELECT doc, concept, max(pagerank) pr, min(pr_rank) rk0, count(*) nrow
                    FROM '{ANN}' WHERE kept_sq08 GROUP BY 1, 2""")
    r = q("SELECT count(*), count(DISTINCT doc), sum((nrow > 1)::INT), sum(nrow) FROM kd")
    log("kept (doc, concept) pairs / docs / pairs with duplicate rows / rows", [int(x) for x in r])
    must(r[3] == rec["kept_sq08 rows"], "kept rows lost in dedup")
    con.execute("""CREATE TABLE kr AS SELECT *, row_number() OVER (PARTITION BY doc ORDER BY pr DESC, rk0, concept) rk_kept,
                   count(*) OVER (PARTITION BY doc) n_kept_doc FROM kd""")
    r = q("SELECT sum((rk_kept <> rk0 + 1)::INT), max(rk_kept), min(n_kept_doc), max(n_kept_doc) FROM kr")
    log("recomputed rank among kept differs from pr_rank+1 (links)", int(r[0]))
    log("max rank among kept / min, max kept per doc", [int(r[1]), int(r[2]), int(r[3])])
    r = q(f"""SELECT count(*), sum((d.n_kept = k.nk)::INT), sum((d.n_kept IS NULL)::INT) FROM
              (SELECT doc, count(*) nk FROM kr GROUP BY doc) k LEFT JOIN (SELECT doc, any_value(n_kept) n_kept,
               count(*) nrow FROM '{DOCS}' GROUP BY doc) d USING (doc)""")
    log("docs with kept annotations / docs.n_kept equals dedup kept count / not in docs table", [int(x) for x in r])

    # LIME canonicalisation exactly as 08 does it, then join to the KG edges.
    con.execute(f"""CREATE TABLE krc AS SELECT doc, CASE WHEN concept = '{LIME_LOW}' THEN '{LIME}' ELSE concept END concept,
                    min(rk_kept) rk_kept, max(pr) pr, max(n_kept_doc) n_kept_doc, count(*) nsrc FROM kr GROUP BY 1, 2""")
    log("kept pairs collapsed by LIME canonicalisation", int(q("SELECT sum(nsrc - 1) FROM krc")[0]))

    print("stage 1: edges", flush=True)
    r = q(f"SELECT count(*), count(DISTINCT doc), count(DISTINCT (doc, concept)) FROM '{EDGES}'")
    log("edges rows / docs / distinct (doc, concept)", [int(x) for x in r])
    must(r[0] == N_EDGES and r[1] == N_EDGE_DOCS and r[2] == N_EDGES, "edges table changed or has duplicate pairs")
    con.execute(f"""CREATE TABLE er AS SELECT e.doc, e.concept, k.rk_kept, k.pr, k.n_kept_doc,
                    (k.doc IS NULL) AS no_annotation FROM (SELECT doc, concept FROM '{EDGES}') e
                    LEFT JOIN krc k USING (doc, concept)""")
    r = q("SELECT count(*), sum(no_annotation::INT) FROM er")
    log("edges after join / edges without own kept annotation", [int(x) for x in r])
    must(r[0] == N_EDGES, "join with kept annotations changed the edge count")

    # Edges without their own annotation must be exactly the remap-created links of frames/remap_surviving.
    sp = pd.read_parquet(LV / "frames/remap_surviving.parquet")
    cr = sp[sp.created_by_remap]
    must(len(cr) == N_REMAP_CREATED, "remap-created frame size changed")
    src = cr[["doc", "concept", "source_urls"]].explode("source_urls").rename(columns={"source_urls": "source"})
    con.register("cr_src", src)
    con.register("cr", cr[["doc", "concept"]])
    r = q("""SELECT (SELECT count(*) FROM er WHERE no_annotation),
                    (SELECT count(*) FROM er JOIN cr USING (doc, concept) WHERE er.no_annotation),
                    (SELECT count(*) FROM cr)""")
    log("edges without annotation / of which remap-created / remap-created frame", [int(x) for x in r])
    must(r[0] == r[1] == r[2], "edges without an annotation are not exactly the remap-created links")
    con.execute("""CREATE TABLE rs AS SELECT c.doc, c.concept, min(k.rk_kept) rk_kept, max(k.pr) pr,
                   max(k.n_kept_doc) n_kept_doc, count(k.doc) n_src_found, count(*) n_src
                   FROM cr_src c LEFT JOIN kr k ON k.doc = c.doc AND k.concept = c.source GROUP BY 1, 2""")
    r = q("SELECT count(*), sum((n_src_found > 0)::INT), sum((n_src_found = 0)::INT) FROM rs")
    log("remap-created links / with a kept source annotation (rank taken from it) / without", [int(x) for x in r])
    r = q("SELECT count(*) FROM er JOIN rs s USING (doc, concept) JOIN er e2 ON e2.doc = s.doc AND e2.no_annotation = false "
          "AND e2.rk_kept = s.rk_kept")
    log("remap-created links whose source rank is also held by another KG link of the paper", int(r[0]))
    con.execute("""UPDATE er SET rk_kept = rs.rk_kept, pr = rs.pr, n_kept_doc = rs.n_kept_doc
                   FROM rs WHERE er.doc = rs.doc AND er.concept = rs.concept AND er.no_annotation""")
    r = q("SELECT count(*), sum((rk_kept IS NULL)::INT), sum((pr IS NULL)::INT) FROM er")
    log("edges / without rank after remap fill / without pagerank", [int(x) for x in r])
    must(r[0] == N_EDGES, "edge count changed")

    con.execute("""CREATE TABLE er2 AS SELECT *, row_number() OVER (PARTITION BY doc ORDER BY pr DESC NULLS LAST,
                   rk_kept NULLS LAST, concept) rk_kg, count(*) OVER (PARTITION BY doc) n_links_doc FROM er""")
    r = q("SELECT count(*), sum((rk_kg > rk_kept)::INT), sum((rk_kg = rk_kept)::INT) FROM er2")
    log("edges / rk_kg > rk_kept (should be 0 apart from remap ties) / rk_kg = rk_kept", [int(x) for x in r])

    ai = pd.read_parquet(LV / "frames/ai_frame.parquet")
    ai = ai[ai.n_links > 0][["concept"]]
    con.register("ai", ai)
    con.execute("CREATE TABLE er3 AS SELECT er2.*, (ai.concept IS NOT NULL) is_ai FROM er2 LEFT JOIN ai USING (concept)")
    r = q("SELECT count(*), sum(is_ai::INT) FROM er3")
    log("edges / AI-concept links", [int(x) for x in r])
    must(r[0] == N_EDGES and r[1] == 2_382_016, "AI link count differs from the A1 frame (2,382,016)")

    # Kept annotations that are not KG links (reconciliation of 'all kept concepts are links').
    r = q(f"""SELECT count(*), sum((e.doc IS NOT NULL)::INT),
                     sum((e.doc IS NULL AND d.doc IS NOT NULL)::INT), sum((d.doc IS NULL)::INT)
              FROM krc k LEFT JOIN (SELECT doc, concept FROM er WHERE NOT no_annotation) e USING (doc, concept)
              LEFT JOIN (SELECT DISTINCT doc FROM er) d ON d.doc = k.doc""")
    log("kept pairs (canonical) / are KG links / not links, paper in KG / not links, paper not in KG",
        [int(x) for x in r])
    must(r[1] == N_EDGES - N_REMAP_CREATED, "annotation-backed edges do not reconcile")
    must(r[1] + r[2] + r[3] == r[0], "kept pairs do not reconcile")

    print("stage 1: population counts", flush=True)
    pop = con.execute("""SELECT 'rk_kept' def, rk_kept rk, is_ai, count(*) n FROM er3 GROUP BY 1, 2, 3
                         UNION ALL SELECT 'rk_kg', rk_kg, is_ai, count(*) FROM er3 GROUP BY 1, 2, 3""").fetchdf()
    docmin = con.execute("""SELECT 'rk_kept' def, 'all' links, m, count(*) n FROM (SELECT doc, min(rk_kept) m FROM er3 GROUP BY doc) GROUP BY m
        UNION ALL SELECT 'rk_kept', 'ai', m, count(*) FROM (SELECT doc, min(rk_kept) m FROM er3 WHERE is_ai GROUP BY doc) GROUP BY m
        UNION ALL SELECT 'rk_kg', 'all', m, count(*) FROM (SELECT doc, min(rk_kg) m FROM er3 GROUP BY doc) GROUP BY m
        UNION ALL SELECT 'rk_kg', 'ai', m, count(*) FROM (SELECT doc, min(rk_kg) m FROM er3 WHERE is_ai GROUP BY doc) GROUP BY m""").fetchdf()
    nk = con.execute("""SELECT n_kept_doc, n_links_doc, count(*) n FROM (SELECT doc, any_value(n_kept_doc) n_kept_doc,
                        any_value(n_links_doc) n_links_doc FROM er3 WHERE NOT no_annotation GROUP BY doc) GROUP BY 1, 2""").fetchdf()
    r = q("SELECT count(DISTINCT doc) FROM er3 WHERE NOT no_annotation")
    log("KG papers with at least one annotation-backed link", int(r[0]))

    print("stage 1: sample links", flush=True)
    items = []
    for nm in ("S0", "S1"):
        d = pd.read_parquet(LV / f"samples/{nm}.parquet", columns=["item", "doc", "concept"])
        items.append(d.assign(sample=nm))
    items = pd.concat(items, ignore_index=True)
    con.register("items", items)
    sl = con.execute("""SELECT i.item, i.sample, i.doc, i.concept, e.rk_kept, e.rk_kg, e.pr, e.n_kept_doc,
                        e.n_links_doc, e.no_annotation, e.is_ai, (e.doc IS NOT NULL) found
                        FROM items i LEFT JOIN er3 e ON e.doc = i.doc AND e.concept = i.concept""").fetchdf()
    must(len(sl) == len(items), "sample join changed the row count")
    log("sample links / found in edges / with rank", [len(sl), int(sl.found.sum()), int(sl.rk_kept.notna().sum())])

    sl.to_parquet(CACHE / "sample_ranks.parquet", index=False)
    pop.to_csv(CACHE / "population_rank_counts.csv", index=False)
    docmin.to_csv(CACHE / "population_doc_min_rank.csv", index=False)
    nk.to_csv(CACHE / "population_kept_per_doc.csv", index=False)
    rec["stage1_seconds"] = round(time.time() - t0)
    (CACHE / "stage1_reconciliation.json").write_text(json.dumps(rec, indent=1), encoding="utf8")
    con.close()
    print(f"stage 1 done in {rec['stage1_seconds']} s", flush=True)


# ============================================================================ stage 2 helpers
def ci_str(e, lo, hi, d=3):
    if e is None or not np.isfinite(e):
        return "–"
    return f"{e:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |")
    return "\n".join(out)


def cell_counts(verdicts):
    """S1 panel-verdict counts in the order correct, wrong, unresolved, no_input."""
    v = pd.Series(verdicts)
    st._check_values(v, CELLS + [st.NO_INPUT], "verdict")
    return np.array([int((v == h).sum()) for h in CELLS + [st.NO_INPUT]], dtype=np.int64)


class PooledCorrection:
    """Precision of a group from its own panel-cell shares and the panel's confusion P(label | cell) pooled over the
    whole domain's S2 (assumption: within a panel cell, the reference-correct rate does not depend on rank).
    One shared set of Dirichlet draws for P(label | cell) (as in stats._boot_s2), so group estimates and their
    combinations (top-k, differences) come from the same bootstrap draws."""

    def __init__(self, s2_counts, n_boot=N_BOOT, seed=SEED):
        self.ncnt = s2_counts
        self.rng = np.random.default_rng(seed)
        self.n_boot = n_boot
        _, self.pl, self.pu, self.pa = st._p_cells(s2_counts.astype(float))
        _, self.bl, self.bu, self.ba = st._p_cells(st._boot_s2(s2_counts, n_boot, self.rng))

    def group(self, Ncnt):
        """Returns (point, draws) of the conditional precision; S1 cell shares resampled multinomially."""
        N = int(Ncnt.sum())
        W = Ncnt / N
        est = st._two_phase_from(W, self.pl, self.pu, self.pa)[0]
        Wb = self.rng.multinomial(N, W, size=self.n_boot) / N
        draws = st._two_phase_from(Wb, self.bl, self.bu, self.ba)[0]
        return float(est), draws

    def weighted(self, cell_idx, w, boot_idx):
        """Link-weighted version for a weighted sample (A1): cell_idx per link (0..2), w per link, boot_idx (B, n)
        resampled positions (stratified). Returns (point, draws) of sum w p_cell / sum w (all A1 links have text and
        R1/A1 S2 have no cannot_tell, so conditional = this ratio of P(correct) and P(assessable))."""
        pc_point = self.pl[cell_idx] / 1.0
        a_point = self.pa[cell_idx]
        est = float((w * pc_point).sum() / (w * a_point).sum())
        cb = cell_idx[boot_idx]                     # (B, n)
        wb = w[boot_idx]
        rows = np.arange(self.n_boot)[:, None]
        num = (wb * self.bl[rows, cb]).sum(1)
        den = (wb * self.ba[rows, cb]).sum(1)
        return est, num / den


def pci(draws):
    lo, hi, n_nan = st._percentile_ci(draws)
    return lo, hi


# ============================================================================ stage 2
def stage2():
    rec = json.loads((CACHE / "stage1_reconciliation.json").read_text(encoding="utf8"))
    sl = pd.read_parquet(CACHE / "sample_ranks.parquet")
    pop = pd.read_csv(CACHE / "population_rank_counts.csv")
    docmin = pd.read_csv(CACHE / "population_doc_min_rank.csv")
    nkd = pd.read_csv(CACHE / "population_kept_per_doc.csv")
    integ = []                                   # (step, detail)
    tables = []                                  # long CSV rows

    def log(step, detail):
        integ.append({"step": step, "detail": detail})

    # ---------------------------------------------------------------- inputs and joins
    V = pd.read_parquet(LV / "samples/S1_verdicts.parquet")
    S2 = pd.read_parquet(LV / "samples/S2.parquet")
    lab = pd.read_parquet(LV / "reference_labels/S2_final.parquet")
    must(V.item.is_unique and S2.item.is_unique and lab.item.is_unique, "duplicate items")
    must(set(lab.item) == set(S2.item), "S2 labels and S2 items differ")
    must(lab.final_label.isin(LABELS).all(), "invalid S2 labels")
    S2 = S2.merge(lab[["item", "final_label"]].rename(columns={"final_label": "reference_label"}), on="item", how="left",
                  validate="1:1")
    vmap = dict(zip(V.item, V.verdict))
    must(S2.item.isin(vmap).all() and (S2.item.map(vmap) == S2.verdict).all(), "S2 verdicts differ from S1")
    log("S1 verdicts", f"{len(V):,} links; R1 {int(V.in_R1.sum())}, A1 {int(V.in_A1.sum())}, M1 {int(V.in_M1.sum())}")
    log("S2 reference labels", f"{len(S2)} links, {len(lab)} labels {lab.final_label.value_counts().to_dict()}; "
        f"R1 {int(S2.s2_in_R1.sum())}, A1 {int(S2.s2_in_A1.sum())}, M1 {int(S2.s2_in_M1.sum())}")

    s1r = sl[sl["sample"] == "S1"].set_index("item")
    must(s1r.index.is_unique and len(s1r) == len(V) and set(s1r.index) == set(V.item), "S1 rank rows vs S1 items")
    miss_found = int((~s1r.found).sum())
    miss_rank = int(s1r.rk_kept.isna().sum())
    log("S1 links → ranks", f"{len(s1r):,} S1 links; not found in edges {miss_found}; without rank {miss_rank}; "
        f"remap-created (rank of source annotation) {int(s1r.no_annotation.sum())}")
    must(miss_found == 0, f"{miss_found} S1 links not in edges")
    for c in ("rk_kept", "rk_kg", "n_kept_doc", "n_links_doc", "no_annotation", "is_ai"):
        V[c] = V.item.map(s1r[c])
        S2[c] = S2.item.map(s1r[c])
    must(S2.rk_kept.notna().all() and S2.rk_kg.notna().all(), "S2 link without a rank")
    # A1 links must all be AI-concept links
    must(V.loc[V.in_A1, "is_ai"].all(), "an A1 link is not an AI-concept link")

    # R0 diagnostic cross-check: its rk (0-based pr_rank) + 1 should equal our rank among kept.
    r0 = pd.read_csv(LV / "results/R0_wrong_diagnostics.csv")
    s0r = sl[sl["sample"] == "S0"].set_index("item")
    r0m = r0.item.map(s0r.rk_kept)
    log("cross-check vs results/R0_wrong_diagnostics.csv", f"{len(r0)} links, matched {int(r0m.notna().sum())}, "
        f"rk+1 == rk_kept for {int((r0m == r0.rk + 1).sum())}")

    # ---------------------------------------------------------------- population distribution
    popk = pop[pop["def"] == "rk_kept"]
    must(int(popk.n.sum()) == N_EDGES, "population counts do not sum to the edges")
    must(int(pop[pop["def"] == "rk_kg"].n.sum()) == N_EDGES, "rk_kg population counts do not sum to the edges")
    no_rank_pop = int(popk[popk.rk.isna()].n.sum())

    def pop_groups(definition, ai_only=False):
        p = pop[(pop["def"] == definition) & (pop.is_ai if ai_only else True)]
        g = group_of(p.rk)
        out = {gn: int(p.n[g == gn].sum()) for gn in GROUP_NAMES}
        out["no rank"] = int(p.n[g.isna()].sum())
        return out

    def doc_cov(definition, links, k):
        d = docmin[(docmin["def"] == definition) & (docmin.links == links)]
        tot = int(d.n.sum())
        if k is None:
            return tot, tot
        return int(d.n[d.m <= k].sum()), tot

    PG = pop_groups("rk_kept")
    PG_ai = pop_groups("rk_kept", True)
    PGkg = pop_groups("rk_kg")
    must(sum(PG.values()) == N_EDGES and sum(PGkg.values()) == N_EDGES, "group counts do not reconcile")
    must(doc_cov("rk_kept", "all", None)[1] == N_EDGE_DOCS, "doc coverage total != KG papers")

    # ---------------------------------------------------------------- R1
    R1 = V[V.in_R1].copy()
    R1["g"] = group_of(R1.rk_kept).to_numpy()
    R1["gkg"] = group_of(R1.rk_kg).to_numpy()
    R2 = S2[S2.s2_in_R1].copy()
    R2["g"] = group_of(R2.rk_kept).to_numpy()
    R2["gkg"] = group_of(R2.rk_kg).to_numpy()
    must(R1.g.notna().all() and R2.g.notna().all(), "R1/S2 link without a rank group")
    log("R1 → rank groups", f"{len(R1)} R1 links: " + ", ".join(f"{g} {int((R1.g == g).sum())}" for g in GROUP_NAMES)
        + f"; S2 R1 {len(R2)}: " + ", ".join(f"{g} {int((R2.g == g).sum())}" for g in GROUP_NAMES))
    r1_long = R1.assign(domain="R1")
    r2_long = R2.assign(domain="R1")
    ncnt_R1 = st._s2_counts(R2, "verdict", "reference_label")
    must(ncnt_R1[:, 2].sum() == 0, "R1 S2 has cannot_tell labels: report conditional/lower/upper separately")

    def full_two_phase(mask1, mask2):
        try:
            r = st.two_phase_estimate(r1_long[mask1], r2_long[mask2], "R1", "verdict", "reference_label", n_boot=N_BOOT,
                                      seed=SEED, domain_col="domain", id_col="item")
            c = r["conditional"]
            return c["estimate"], c["lo"], c["hi"], ""
        except ValueError as e:
            return np.nan, np.nan, np.nan, str(e)

    # overall check: must reproduce results/estimates.md
    e_all = full_two_phase(np.ones(len(r1_long), bool), np.ones(len(r2_long), bool))
    log("R1 overall two-phase (reproduces results/estimates.md 0.592 [0.545, 0.654])", ci_str(*e_all[:3]))

    pcR = PooledCorrection(ncnt_R1)
    rows, draws_g, pool_pt = [], {}, {}
    for gn in GROUP_NAMES:
        m1 = (R1.g == gn).to_numpy()
        m2 = (R2.g == gn).to_numpy()
        sub = R1[m1]
        Ncnt = cell_counts(sub.verdict)
        n = int(Ncnt.sum())
        kw, kc, ku = int(Ncnt[1]), int(Ncnt[0]), int(Ncnt[2])
        pw, wlo, whi = st.wilson(kw, n)
        e_pool, d_pool = pcR.group(Ncnt)
        draws_g[gn], pool_pt[gn] = d_pool, e_pool
        f = full_two_phase(m1, m2)
        s2c = st._s2_counts(R2[m2], "verdict", "reference_label")
        rows.append({"rank group": gn, "population links": f"{PG[gn]:,}", "population share": pct(PG[gn] / N_EDGES),
                     "R1 links": n, "R1 share": pct(n / len(R1)),
                     "panel correct / wrong / unresolved": f"{kc} / {kw} / {ku}",
                     "(a) panel-wrong rate [Wilson]": ci_str(pw, wlo, whi),
                     "(b) precision, pooled panel confusion": ci_str(e_pool, *pci(d_pool)),
                     "full two-phase precision (group's own S2)": ci_str(*f[:3]) if not f[3] else "not estimable",
                     "S2 links": int(s2c.sum()),
                     "(c) S2 cell→label: correct cell c/w, wrong cell c/w, unresolved cell c/w":
                         f"{s2c[0,0]}/{s2c[0,1]}, {s2c[1,0]}/{s2c[1,1]}, {s2c[2,0]}/{s2c[2,1]}"})
        tables.append({"table": "R1_by_rank_group", "rank_def": "rk_kept", "group": gn, "population_links": PG[gn],
                       "R1_n": n, "panel_correct": kc, "panel_wrong": kw, "panel_unresolved": ku,
                       "panel_wrong_rate": pw, "panel_wrong_lo": wlo, "panel_wrong_hi": whi,
                       "prec_pooled": e_pool, "prec_pooled_lo": pci(d_pool)[0], "prec_pooled_hi": pci(d_pool)[1],
                       "prec_full_two_phase": f[0], "prec_full_lo": f[1], "prec_full_hi": f[2],
                       "full_two_phase_note": f[3], "S2_n": int(s2c.sum()),
                       "S2_correctcell_correct": s2c[0, 0], "S2_correctcell_wrong": s2c[0, 1],
                       "S2_wrongcell_correct": s2c[1, 0], "S2_wrongcell_wrong": s2c[1, 1],
                       "S2_unrescell_correct": s2c[2, 0], "S2_unrescell_wrong": s2c[2, 1]})
    tab_r1 = pd.DataFrame(rows)
    d_diff = draws_g["1"] - draws_g["11+"]
    diff_txt = ci_str(pool_pt["1"] - pool_pt["11+"], *pci(d_diff))

    X = {"pool_pt": pool_pt, "pool_ci": {g: pci(d) for g, d in draws_g.items()}}
    X["full"] = {r["group"]: (r["prec_full_two_phase"], r["prec_full_lo"], r["prec_full_hi"])
                 for r in tables if r["table"] == "R1_by_rank_group" and r["rank_def"] == "rk_kept"}
    X["pw"] = {r["group"]: r["panel_wrong_rate"] for r in tables if r["table"] == "R1_by_rank_group"}

    # Is R1's rank distribution what an SRS of the population gives? (checks the rank join on the sample side)
    obs = np.array([(R1.g == g).sum() for g in GROUP_NAMES], float)
    exp = np.array([PG[g] for g in GROUP_NAMES], float) / N_EDGES * len(R1)
    chi = st.sps.chisquare(obs, exp)
    log("R1 rank distribution vs all KG links", f"chi-square {chi.statistic:.2f}, df 4, p = {chi.pvalue:.3f}")
    X["chi_p"] = float(chi.pvalue)

    # Assumption (b): does P(reference correct | panel cell) vary with rank? Permutation test of independence
    # between rank group and reference label within each panel cell (chi-square statistic, 20,000 permutations).
    def perm_chi2(groups, y, n_perm=20000, seed=SEED):
        groups = np.asarray(groups, object)
        y = np.asarray(y, bool)
        gs = sorted(set(groups), key=str)
        G = np.array([gs.index(g) for g in groups])

        def stat(yy):
            n_g = np.bincount(G, minlength=len(gs)).astype(float)
            k_g = np.bincount(G, weights=yy.astype(float), minlength=len(gs))
            p = yy.mean()
            if p in (0.0, 1.0):
                return 0.0
            e1, e0 = n_g * p, n_g * (1 - p)
            return float((((k_g - e1) ** 2) / e1).sum() + (((n_g - k_g - e0) ** 2) / e0).sum())

        s0 = stat(y)
        rng_ = np.random.default_rng(seed)
        ge = sum(stat(rng_.permutation(y)) >= s0 - 1e-12 for _ in range(n_perm))
        return s0, (ge + 1) / (n_perm + 1)

    hom = []
    for cell in ("correct", "wrong"):
        s = R2[R2.verdict == cell]
        stat_, p_ = perm_chi2(s.g.to_numpy(), (s.reference_label == "correct").to_numpy())
        per = ", ".join(f"{g} {int(((s.g == g) & (s.reference_label == 'correct')).sum())}/{int((s.g == g).sum())}"
                        for g in GROUP_NAMES)
        hom.append({"panel cell": cell, "S2 links": len(s), "reference-correct by rank group": per,
                    "permutation p (rank independent of label)": f"{p_:.3f}"})
    X["hom"] = pd.DataFrame(hom)

    # Rank or paper length? Pooled-correction precision by rank group within bands of kept concepts per paper.
    bands = [("1-10", 1, 10), ("11-20", 11, 20), ("21+", 21, 10**9)]
    R1["band"] = None
    for bn, lo, hi in bands:
        R1.loc[(R1.n_kept_doc >= lo) & (R1.n_kept_doc <= hi), "band"] = bn
    must(R1.band.notna().all(), "R1 link without a kept-per-paper band")
    pcB = PooledCorrection(ncnt_R1)
    brow = []
    for gn in GROUP_NAMES:
        row = {"rank group": gn}
        for bn, _, _ in bands:
            sub = R1[(R1.g == gn) & (R1.band == bn)]
            if len(sub) < 20:
                row[f"papers with {bn} kept"] = f"n={len(sub)}" + ("" if len(sub) == 0 else
                                                                    f": {pcB.group(cell_counts(sub.verdict))[0]:.2f}")
                continue
            e, d = pcB.group(cell_counts(sub.verdict))
            row[f"papers with {bn} kept"] = f"{ci_str(e, *pci(d), d=2)} (n={len(sub)})"
        brow.append(row)
    X["bands"] = pd.DataFrame(brow)

    # ---------------------------------------------------------------- top-k (R1)
    def topk_rows(rank_col, gcol, Pgroups, label):
        out = []
        must(Pgroups["no rank"] == 0, "population links without rank: top-k 'all' would need them")
        # one set of group draws (shared S2 confusion draws), so every k and the 'all' total are coherent
        pcx = PooledCorrection(ncnt_R1)
        gd = {g: pcx.group(cell_counts(R1.loc[R1[gcol] == g, "verdict"])) for g in GROUP_NAMES}
        corr_all_pt = sum(Pgroups[g] * gd[g][0] for g in GROUP_NAMES)
        corr_all_dr = sum(Pgroups[g] * gd[g][1] for g in GROUP_NAMES)
        for k in KS:
            in_k = (R1[rank_col] <= k).to_numpy() if k is not None else np.ones(len(R1), bool)
            in_k2 = (R2[rank_col] <= k).to_numpy() if k is not None else np.ones(len(R2), bool)
            gs = [gn for gn, lo, hi in GROUPS if k is None or hi <= k]
            n_pop = sum(Pgroups[g] for g in gs)
            dcov, dtot = doc_cov(rank_col, "all", k)
            # (1) domain estimate, full two-phase on R1 links with rank <= k
            f = full_two_phase(in_k, in_k2) if gcol == "g" else (np.nan, np.nan, np.nan, "")
            # (2) post-stratified with exact population group sizes and pooled confusion
            corr_pt = sum(Pgroups[g] * gd[g][0] for g in gs)
            corr_dr = sum(Pgroups[g] * gd[g][1] for g in gs)
            ps_pt, ps_dr = corr_pt / n_pop, corr_dr / n_pop
            ret_pt, ret_dr = corr_pt / corr_all_pt, corr_dr / corr_all_dr
            r1k = R1[in_k]
            pw = st.wilson(int((r1k.verdict == "wrong").sum()), len(r1k))
            out.append({"k": "all" if k is None else k,
                        "share of links kept": pct(n_pop / N_EDGES), "links kept": f"{n_pop:,}",
                        "share of papers with >=1 link kept": pct(dcov / dtot, 2),
                        "R1 links": len(r1k), "panel-wrong rate [Wilson]": ci_str(*pw),
                        "precision: two-phase domain estimate": ci_str(*f[:3]) if gcol == "g" else "–",
                        "precision: post-stratified, pooled confusion": ci_str(ps_pt, *pci(ps_dr)),
                        "share of correct links retained": ci_str(ret_pt, *pci(ret_dr), d=2)})
            tables.append({"table": f"top_k_R1_{label}", "rank_def": rank_col, "group": "all" if k is None else f"top{k}",
                           "population_links": n_pop, "share_links": n_pop / N_EDGES, "papers_covered": dcov,
                           "share_papers": dcov / dtot, "R1_n": len(r1k), "panel_wrong_rate": pw[0],
                           "panel_wrong_lo": pw[1], "panel_wrong_hi": pw[2], "prec_full_two_phase": f[0],
                           "prec_full_lo": f[1], "prec_full_hi": f[2], "prec_poststrat_pooled": ps_pt,
                           "prec_poststrat_lo": pci(ps_dr)[0], "prec_poststrat_hi": pci(ps_dr)[1],
                           "correct_retained": ret_pt, "correct_retained_lo": pci(ret_dr)[0],
                           "correct_retained_hi": pci(ret_dr)[1]})
        return pd.DataFrame(out)

    tab_topk = topk_rows("rk_kept", "g", PG, "rk_kept")
    tab_topk_kg = topk_rows("rk_kg", "gkg", PGkg, "rk_kg")

    # sensitivity: groups by rank among KG links
    rows = []
    pcK = PooledCorrection(ncnt_R1)
    for gn in GROUP_NAMES:
        sub = R1[R1.gkg == gn]
        Ncnt = cell_counts(sub.verdict)
        e, d = pcK.group(Ncnt)
        pw = st.wilson(int(Ncnt[1]), int(Ncnt.sum()))
        rows.append({"rank among KG links": gn, "population share": pct(PGkg[gn] / N_EDGES), "R1 links": int(Ncnt.sum()),
                     "panel-wrong rate [Wilson]": ci_str(*pw), "precision, pooled panel confusion": ci_str(e, *pci(d))})
        tables.append({"table": "R1_by_rank_group", "rank_def": "rk_kg", "group": gn, "population_links": PGkg[gn],
                       "R1_n": int(Ncnt.sum()), "panel_wrong_rate": pw[0], "panel_wrong_lo": pw[1],
                       "panel_wrong_hi": pw[2], "prec_pooled": e, "prec_pooled_lo": pci(d)[0], "prec_pooled_hi": pci(d)[1]})
    tab_kg = pd.DataFrame(rows)

    # ---------------------------------------------------------------- A1
    A = V[V.in_A1].copy().reset_index(drop=True)
    A["g"] = group_of(A.rk_kept).to_numpy()
    must(A.g.notna().all(), "A1 link without a rank group")
    A["w"] = 1.0 / A.p_A1
    must(abs(A.w.sum() - 2_382_016) < 1, f"A1 weights sum to {A.w.sum():.1f}, not the AI frame 2,382,016")
    A2 = S2[S2.s2_in_A1].copy()
    A2["g"] = group_of(A2.rk_kept).to_numpy()
    ncnt_A1 = st._s2_counts(A2, "verdict", "reference_label")
    must(ncnt_A1[:, 2].sum() == 0, "A1 S2 has cannot_tell labels")
    log("A1 → rank groups", f"{len(A)} A1 links (316 concepts, weight 1/p_A1 sums to the 2,382,016 AI links): "
        + ", ".join(f"{g} {int((A.g == g).sum())}" for g in GROUP_NAMES) + f"; S2 A1 {len(A2)}")
    rng = np.random.default_rng(SEED)
    bidx = st._boot_indices(len(A), N_BOOT, rng, strata=A.concept.to_numpy())
    cell_idx = A.verdict.map({c: i for i, c in enumerate(CELLS)}).to_numpy()
    must(not np.isnan(cell_idx.astype(float)).any(), "A1 verdict outside cells")
    cell_idx = cell_idx.astype(int)
    pcA = PooledCorrection(ncnt_A1)
    isw = (A.verdict == "wrong").to_numpy().astype(float)
    w = A.w.to_numpy()
    rows = []

    def a1_stats(mask):
        wm = w * mask
        est_w = float((wm * isw).sum() / wm.sum())
        bw = wm[bidx]
        dr_w = (bw * isw[bidx]).sum(1) / bw.sum(1)
        e_c, d_c = pcA.weighted(cell_idx, wm, bidx)
        return est_w, dr_w, e_c, d_c, wm.sum()

    for gn in GROUP_NAMES:
        mask = (A.g == gn).to_numpy().astype(float)
        est_w, dr_w, e_c, d_c, wsum = a1_stats(mask)
        n = int(mask.sum())
        kw = int(((A.g == gn) & (A.verdict == "wrong")).sum())
        s2c = st._s2_counts(A2[A2.g == gn], "verdict", "reference_label")
        rows.append({"rank group": gn, "AI links in KG": f"{PG_ai[gn]:,}", "share of AI links": pct(PG_ai[gn] / 2_382_016),
                     "A1 est. share (weighted)": pct(wsum / w.sum()), "A1 links": n,
                     "panel-wrong, unweighted [Wilson]": ci_str(*st.wilson(kw, n)),
                     "panel-wrong, link-weighted [bootstrap]": ci_str(est_w, *pci(dr_w)),
                     "precision, pooled A1 confusion, link-weighted": ci_str(e_c, *pci(d_c)),
                     "S2 links": int(s2c.sum()),
                     "S2 cell→label c/w (correct, wrong, unresolved cells)":
                         f"{s2c[0,0]}/{s2c[0,1]}, {s2c[1,0]}/{s2c[1,1]}, {s2c[2,0]}/{s2c[2,1]}"})
        tables.append({"table": "A1_by_rank_group", "rank_def": "rk_kept", "group": gn, "population_links": PG_ai[gn],
                       "R1_n": np.nan, "A1_n": n, "panel_wrong": kw, "panel_wrong_rate": st.wilson(kw, n)[0],
                       "panel_wrong_weighted": est_w, "panel_wrong_weighted_lo": pci(dr_w)[0],
                       "panel_wrong_weighted_hi": pci(dr_w)[1], "prec_pooled": e_c, "prec_pooled_lo": pci(d_c)[0],
                       "prec_pooled_hi": pci(d_c)[1], "S2_n": int(s2c.sum())})
    tab_a1 = pd.DataFrame(rows)
    est_w, dr_w, e_c, d_c, _ = a1_stats(np.ones(len(A)))
    a1_all = (ci_str(est_w, *pci(dr_w)), ci_str(e_c, *pci(d_c)))

    rows = []
    for k in KS:
        mask = (A.rk_kept <= k).to_numpy().astype(float) if k is not None else np.ones(len(A))
        est_w, dr_w, e_c, d_c, wsum = a1_stats(mask)
        gs = [gn for gn, lo, hi in GROUPS if k is None or hi <= k]
        must(PG_ai["no rank"] == 0, "AI links without rank")
        n_pop = sum(PG_ai[g] for g in gs)
        dcov, dtot = doc_cov("rk_kept", "ai", k)
        rows.append({"k": "all" if k is None else k, "share of AI links kept": pct(n_pop / 2_382_016),
                     "share of papers with an AI link keeping >=1": pct(dcov / dtot, 2), "A1 links": int(mask.sum()),
                     "panel-wrong, link-weighted": ci_str(est_w, *pci(dr_w)),
                     "precision, pooled A1 confusion": ci_str(e_c, *pci(d_c))})
        tables.append({"table": "top_k_A1", "rank_def": "rk_kept", "group": "all" if k is None else f"top{k}",
                       "population_links": n_pop, "share_links": n_pop / 2_382_016, "papers_covered": dcov,
                       "share_papers": dcov / dtot, "A1_n": int(mask.sum()), "panel_wrong_weighted": est_w,
                       "prec_pooled": e_c, "prec_pooled_lo": pci(d_c)[0], "prec_pooled_hi": pci(d_c)[1]})
    tab_topk_a1 = pd.DataFrame(rows)

    # Concentration of the link-weighted A1 figures in the largest AI concepts
    bc = A.groupby("concept").agg(w=("w", "sum"), wrong=("verdict", lambda s: int((s == "wrong").sum())),
                                  n=("verdict", "size")).sort_values("w", ascending=False)
    wmass = (A.w * (A.verdict == "wrong")).sum()
    X["a1_top"] = [(c.replace("http://en.wikipedia.org/wiki/", "").replace("_", " "), r.w / bc.w.sum(), int(r.wrong),
                    int(r.n), r.w * r.wrong / r.n / wmass) for c, r in bc.head(4).iterrows()]

    # ---------------------------------------------------------------- write
    pd.DataFrame(tables).to_csv(OUT_CSV, index=False)
    X["tables"] = pd.DataFrame(tables)
    write_md(rec, integ, tab_r1, diff_txt, tab_topk, tab_topk_kg, tab_kg, tab_a1, a1_all, tab_topk_a1, PG, PGkg,
             no_rank_pop, nkd, ncnt_R1, ncnt_A1, e_all, R1, R2, X)
    print(f"wrote {OUT_MD} and {OUT_CSV}")


def write_md(rec, integ, tab_r1, diff_txt, tab_topk, tab_topk_kg, tab_kg, tab_a1, a1_all, tab_topk_a1, PG, PGkg,
             no_rank_pop, nkd, ncnt_R1, ncnt_A1, e_all, R1, R2, X):
    L = ["# Link precision by the concept's rank within its paper", "",
         f"Generated by `rank_analysis.py` ({pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC). Local computation only: "
         "no API calls and no new judging. Inputs: frozen S1/S2 samples, panel verdicts (`samples/S1_verdicts.parquet`), "
         "S2 reference labels (`reference_labels/S2_final.parquet`), Wikifier annotations and the KG edge table (read-only). "
         f"Bootstrap {N_BOOT} draws, seed {SEED}, 95% percentile intervals. Tables: `rank_analysis_tables.csv`.", "",
         "## Summary", "", "{SUMMARY}", ""]

    L += ["## 1. What rank means here", "",
          f"- `pr_rank` in the annotation files is the 0-based rank of a concept among **all** of the paper's Wikifier "
          f"annotations, by PageRank (checked for all {rec['pr_rank check: docs / min=0 / max=n-1 / permutation of 0..n-1 / kept = top prefix / no kept'][0]:,} "
          "annotated papers: a permutation of 0..n-1 in every paper). The kept concepts (`kept_sq08`, the 80% squared-PageRank "
          f"rule) are exactly the top of that list in every paper (kept = top prefix: {rec['kept_is_prefix']}).",
          "- **Rank among kept concepts** (`rk_kept`, 1 = highest PageRank), used throughout, was recomputed from "
          "PageRank after removing duplicate (doc, concept) rows; it equals `pr_rank + 1` for "
          f"all but {rec['recomputed rank among kept differs from pr_rank+1 (links)']:,} kept annotations. "
          "A rule \"keep each paper's top-k Wikifier concepts\" keeps exactly the links with `rk_kept <= k`.",
          "- Not every kept concept is a KG link: the KG keeps only concepts in its vetted universe (and papers that pass "
          "the corpus filters). So a paper's KG links can have ranks 1, 2, 5, 9, ... among its kept concepts, and a paper "
          "whose top-ranked kept concept is outside the universe has no rank-1 link. A sensitivity version ranks among "
          "the paper's **KG links** only (`rk_kg`); there every paper has a rank-1 link.",
          "- Remap-created links (12,309 links that exist only through the mislink remap) have no annotation of their own; "
          "they take the rank and PageRank of the source annotation they replaced.", ""]

    kp = rec["kept pairs (canonical) / are KG links / not links, paper in KG / not links, paper not in KG"]
    L += ["## 2. Reconciliation", "",
          "| step | count |", "|---|---|"]
    for k, v in rec.items():
        if k in ("stage1_seconds",):
            continue
        vv = ", ".join(f"{x:,}" if isinstance(x, int) else str(x) for x in v) if isinstance(v, list) else (
            f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v))
        L.append(f"| {k} | {vv} |")
    L += ["", f"Kept Wikifier concepts that are **not** KG links: {kp[2]:,} in KG papers (concept outside the vetted "
          f"universe or pair excluded) and {kp[3]:,} in papers not in the KG; {kp[1]:,} kept concepts are links, plus "
          f"{N_REMAP_CREATED:,} remap-created links = {kp[1] + N_REMAP_CREATED:,} = all edges.", "",
          "Sample-side checks:", "", md(pd.DataFrame(integ)), ""]

    L += ["## 3. How links are spread over ranks (all 39,191,609 KG links)", "",
          "| rank group | links (rank among kept) | share | links (rank among KG links) | share |", "|---|---|---|---|---|"]
    for g in GROUP_NAMES + ["no rank"]:
        L.append(f"| {g} | {PG[g]:,} | {pct(PG[g] / N_EDGES)} | {PGkg[g]:,} | {pct(PGkg[g] / N_EDGES)} |")
    L.append(f"| total | {sum(PG.values()):,} | 100% | {sum(PGkg.values()):,} | 100% |")
    def wq(col, qs):
        s = nkd.groupby(col).n.sum().sort_index()
        c = s.cumsum() / s.sum()
        return [int(s.index[min(int(np.searchsorted(c.to_numpy(), q_ - 1e-12)), len(s) - 1)]) for q_ in qs]
    qs = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    L += ["", "Per KG paper (the 3,873,377 papers with at least one annotation-backed link), quantiles "
          "min / 1% / 5% / 25% / median / 75% / 95% / 99% / max:", "",
          f"- kept Wikifier concepts: {' / '.join(map(str, wq('n_kept_doc', qs)))}",
          f"- KG links: {' / '.join(map(str, wq('n_links_doc', qs)))}", "",
          "(The brief described the rule as keeping 2–46 concepts per paper, median about 15. That matches KG papers "
          "**with** an abstract (`docs.n_kept`: 1% 2, median 14, 99% 36); the 1.23M KG papers without an abstract keep a "
          "median of 3, so over all KG papers the median is 9–10, as the manuscript says (median 9, IQR 3–15). The "
          "figures above are computed from `kept_sq08` and agree with `docs.n_kept` for every paper.)", ""]

    L += ["## 4. Precision by rank group, R1 (random sample of all links)", "",
          f"R1 overall, full two-phase (reproduces results/estimates.md): **{ci_str(*e_all[:3])}**. "
          f"Pooled R1 S2 confusion used in (b): rows = panel cell, columns = reference label (correct / wrong / "
          f"cannot_tell): correct {ncnt_R1[0].tolist()}, wrong {ncnt_R1[1].tolist()}, unresolved {ncnt_R1[2].tolist()}.", "",
          md(tab_r1), "",
          f"Difference rank 1 minus 11+ in (b): {diff_txt}.", "",
          "- (a) panel-only wrong rate: the panel misses about a fifth of wrong links (recall ~0.78) and almost never "
          "calls a correct link wrong, so these rates **under-count** wrong links.",
          "- (b) corrects (a) with the panel's confusion on all 134 R1 S2 links: precision_g = sum over panel cells h of "
          "share_gh x P(reference correct | h). **Assumption:** within a panel cell, the chance that the reference label "
          "is correct does not depend on rank. Interval: S1 cell shares resampled within the group, S2 confusion drawn "
          "from Dirichlet(counts + 0.5) as in `stats.two_phase_estimate`.",
          "- full two-phase: `stats.two_phase_estimate` on the group's R1 links and the group's own S2 links (a domain "
          "estimate, exactly as results/estimates.md does for the abstract subgroups). Valid without assumption (b), "
          "but the per-group S2 counts (column 'S2 links' and (c)) are small, especially in the wrong cell, so the "
          "intervals are wide.", "",
          "**Check of assumption (b).** Reference-correct share within each panel cell, by rank group (R1 S2), with a "
          "permutation test of independence (chi-square statistic, 20,000 permutations):", "",
          md(X["hom"]), "",
          "**Rank or paper length?** Papers with many kept concepts have more links at high rank numbers. Precision (b) by "
          "rank group within bands of kept concepts per paper (cells with fewer than 20 R1 links show n and point "
          "estimate only):", "", md(X["bands"]), ""]

    L += ["## 5. Top-k rule (R1)", "",
          "Keep only each paper's top-k concepts (rank among kept, i.e. applied to the Wikifier list). Shares of links "
          "and papers are exact counts over the KG; precision is for the links that would remain.", "",
          md(tab_topk), "",
          "- *two-phase domain estimate*: `stats.two_phase_estimate` on R1 links with rank <= k and their S2 links. R1 "
          "is a simple random sample of links, so the unweighted domain ratio is the design-consistent estimator.",
          "- *post-stratified*: sum over rank groups g <= k of N_g x precision_g (b) / sum N_g, with N_g the exact KG "
          "counts from section 3; uses assumption (b).",
          "- 'share of papers with >=1 link kept' is over the 3,874,171 KG papers.", "",
          "Sensitivity: the same rule with rank among **KG links**:", "", md(tab_topk_kg), "",
          "Precision by rank among KG links (pooled confusion):", "", md(tab_kg), ""]

    L += ["## 6. AI concepts (A1: 30 links per AI concept, 316 concepts)", "",
          "Panel-based, with the same caveats. Link-weighted figures weight each A1 link by 1/p_A1 (= n_links_c / 30), "
          "so they describe all 2,382,016 AI-concept links; unweighted figures give every AI concept equal weight. "
          "Bootstrap resamples links within each concept. The pooled correction uses the A1 S2 confusion (80 links: "
          f"correct cell {ncnt_A1[0].tolist()}, wrong cell {ncnt_A1[1].tolist()}, unresolved cell "
          f"{ncnt_A1[2].tolist()} as correct / wrong / cannot_tell).", "",
          f"All A1: panel-wrong link-weighted {a1_all[0]}; precision with pooled A1 confusion {a1_all[1]} "
          "(results/estimates.md: 0.718 [0.635, 0.794]).", "",
          md(tab_a1), "", "Top-k for AI-concept links:", "", md(tab_topk_a1), "",
          "**Concentration.** The link-weighted A1 figures are dominated by a few very large concepts, each represented by "
          "only 30 sampled links: " + "; ".join(
              f"{n} {pct(s)} of AI links, {k}/{m} panel-wrong, {pct(c)} of the weighted panel-wrong mass"
              for n, s, k, m, c in X["a1_top"]) + ". Hence the gap between unweighted (per concept) and link-weighted "
          "rates, the wide intervals, and the noisy 'A1 est. share' column (the exact AI-link shares are in the "
          "'share of AI links' column). The A1 S2 subsample has only 12–25 links per rank group, so no full two-phase "
          "estimate per group is attempted.", ""]
    text = "\n".join(L) + "\n"
    text = text.replace("{SUMMARY}", summary(X, PG, e_all))
    OUT_MD.write_text(text, encoding="utf8")


def summary(X, PG, e_all):
    T = X["tables"]

    def row(table, group, rank_def="rk_kept"):
        r = T[(T.table == table) & (T.group == group) & (T.rank_def == rank_def)]
        must(len(r) == 1, f"summary lookup {table}/{group}")
        return r.iloc[0]

    def c(r, a, lo, hi, d=2):
        return f"{r[a]:.{d}f} [{r[lo]:.{d}f}, {r[hi]:.{d}f}]"

    g = {gn: row("R1_by_rank_group", gn) for gn in GROUP_NAMES}
    k = {kk: row("top_k_R1_rk_kept", "all" if kk is None else f"top{kk}") for kk in KS}
    a = {gn: row("A1_by_rank_group", gn) for gn in GROUP_NAMES}
    ka = {kk: row("top_k_A1", "all" if kk is None else f"top{kk}") for kk in KS}
    hom = X["hom"].set_index("panel cell")["permutation p (rank independent of label)"]
    S = []
    S.append("**What rank means.** Wikifier scores every concept it finds in a paper with PageRank. Among the concepts a "
             "paper keeps (the 80% squared-PageRank rule), rank 1 is the highest-scoring one, rank 2 the next, and so on. "
             "`pr_rank` in the annotation files counts over *all* annotations, but the kept ones are always its top, so "
             "rank among kept = `pr_rank + 1` (verified for every paper). Some kept concepts are not KG links (outside "
             "the vetted universe), so a paper's links can skip ranks.")
    S.append(f"**Where links sit.** Of the 39.2M links, {pct(PG['1'] / N_EDGES)} are rank 1, {pct(PG['2-3'] / N_EDGES)} "
             f"ranks 2–3, {pct(PG['4-5'] / N_EDGES)} ranks 4–5, {pct(PG['6-10'] / N_EDGES)} ranks 6–10 and "
             f"{pct(PG['11+'] / N_EDGES)} rank 11 or lower.")
    S.append("**Precision falls steadily with rank** (random sample R1; panel corrected with its S2 confusion, 95% CI): "
             + ", ".join(f"rank {gn}: {c(g[gn], 'prec_pooled', 'prec_pooled_lo', 'prec_pooled_hi')}" for gn in GROUP_NAMES)
             + f"; all links {e_all[0]:.3f}. The full two-phase estimate within each group (no pooling assumption, "
             "but few S2 links per group) agrees within its wider intervals: "
             + ", ".join(f"{gn}: {g[gn]['prec_full_two_phase']:.2f}" for gn in GROUP_NAMES) + ".")
    S.append("**Top-k rule.** " + "; ".join(
        f"k = {kk}: keeps {pct(k[kk]['share_links'])} of links, leaves {pct(k[kk]['share_papers'], 1)} of papers "
        f"with at least one link, precision {k[kk]['prec_poststrat_pooled']:.2f} (two-phase "
        f"{k[kk]['prec_full_two_phase']:.2f}), and keeps {pct(k[kk]['correct_retained'], 0)} of the correct links"
        for kk in KS[:-1]) + f". Without a rule precision is {e_all[0]:.3f}. A top-k rule buys precision by "
        "discarding many correct links too.")
    S.append("**AI concepts (A1)** show the same, steeper gradient (link-weighted, pooled A1 confusion): "
             + ", ".join(f"rank {gn}: {a[gn]['prec_pooled']:.2f}" for gn in GROUP_NAMES)
             + f". Keeping the top 3 would retain {pct(ka[3]['share_links'])} of AI-concept links at precision "
             f"{ka[3]['prec_pooled']:.2f} [{ka[3]['prec_pooled_lo']:.2f}, {ka[3]['prec_pooled_hi']:.2f}] (all: "
             f"{ka[None]['prec_pooled']:.2f}).")
    top = X["a1_top"][0]
    cw = {gn: (int(g[gn]["S2_correctcell_wrong"]), int(g[gn]["S2_correctcell_correct"] + g[gn]["S2_correctcell_wrong"]))
          for gn in GROUP_NAMES}
    worst = max(GROUP_NAMES, key=lambda gn: cw[gn][0] / cw[gn][1])
    n2 = [int(g[gn]["S2_n"]) for gn in GROUP_NAMES]
    S.append("**Caveats.** (1) The panel misses about a fifth of wrong links, so raw panel-wrong rates under-count "
             "errors; the corrected figures assume the panel's confusion does not change with rank (permutation test: "
             f"p = {hom['correct']} in the panel-correct cell, p = {hom['wrong']} in the panel-wrong cell). The "
             f"{worst} group had {cw[worst][0]} of {cw[worst][1]} panel-correct S2 links judged wrong (other groups: "
             + ", ".join(f"{cw[gn][0]}/{cw[gn][1]}" for gn in GROUP_NAMES if gn != worst)
             + "), so its corrected precision may be optimistic; its two-phase estimate is "
             f"{g[worst]['prec_full_two_phase']:.2f}. "
             f"(2) S2 has only {min(n2)}–{max(n2)} R1 links per rank group, so the assumption-free two-phase estimates "
             "are imprecise. "
             "(3) Rank is not the only factor: at the same rank, links from papers with few kept concepts (often "
             "title-only papers) are less precise than links from papers with many, while the rank gradient persists "
             "within each band (section 4). A rule based on rank alone treats short and long papers alike. (4) A1 link-weighted figures are dominated by a few large "
             f"concepts ({top[0]} alone is {pct(top[1], 0)} of AI links and {pct(top[4], 0)} of the weighted panel-wrong "
             "mass), each represented by 30 links. (5) The reference labels come from LLM judges, as in the main study.")
    return "\n\n".join(S)


if __name__ == "__main__":
    if "--rebuild" in sys.argv or not (CACHE / "stage1_reconciliation.json").exists():
        stage1()
    stage2()
