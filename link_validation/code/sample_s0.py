"""Draw the selection set S0 and the pilot set P (SPEC v0.2 §5.1, §6.2). No network calls except Wikidata
descriptions (cached). Output: samples/S0.parquet, samples/P.parquet, samples/S0_design.md.

Sampling is reproducible: a link's random key is a SHA-256 hash of (seed, stratum, doc, concept), so the same
seed always gives the same sample, independent of DuckDB threading.
Run:  python sample_s0.py
"""
import hashlib
import json
from datetime import date

import duckdb
import pandas as pd

import config as C
import textsource as T

DIAGNOSTIC = [("W4402385942", "Large_language_model"), ("W2071158909", "Markov_chain"),
              ("W1935984657", "Markov_chain"), ("W2689886837", "Markov_chain"), ("W4312896039", "Self-driving_car")]
WIKI = "http://en.wikipedia.org/wiki/"


def rkey(stratum, doc, concept):
    return hashlib.sha256(f"{C.SEED}|{stratum}|{doc}|{concept}".encode()).hexdigest()


def item_id(doc, concept):
    return f"{doc}|{concept}"


def draw_links(df, stratum, n, taken):
    """Simple random sample (hash order) of n links from df not already taken."""
    d = df[~(df["doc"] + "|" + df["concept"]).isin(taken)].copy()
    d["k"] = [rkey(stratum, a, b) for a, b in zip(d["doc"], d["concept"])]
    out = d.sort_values("k").head(n)
    return out, len(d)


def draw_concept_first(con, concepts, stratum, n, taken):
    """Two-stage: n concepts uniformly (hash order), then one link of each. Returns links and probabilities."""
    cs = concepts.copy()
    cs["k"] = [rkey(stratum + "-c", c, "") for c in cs["concept"]]
    cs = cs.sort_values("k")
    rows, n_concepts = [], len(cs)
    for c, n_links in zip(cs["concept"], cs["n_links"]):
        if len(rows) == n:
            break
        links = con.execute(f"SELECT doc, concept FROM '{C.EDGES}' WHERE concept = ?", [c]).df()
        links = links[~(links["doc"] + "|" + links["concept"]).isin(taken)]
        if links.empty:
            continue
        links["k"] = [rkey(stratum, a, b) for a, b in zip(links["doc"], links["concept"])]
        pick = links.sort_values("k").iloc[0]
        rows.append({"doc": pick["doc"], "concept": c,
                     "incl_prob": (n / n_concepts) * (1.0 / n_links)})
    if len(rows) < n:
        raise RuntimeError(f"{stratum}: only {len(rows)} of {n} links could be drawn")
    return pd.DataFrame(rows), n_concepts


def main():
    con = duckdb.connect()
    n_edges = con.execute(f"SELECT count(*) FROM '{C.EDGES}'").fetchone()[0]
    assert n_edges == 39_191_609, n_edges
    flags = pd.read_parquet(C.FRAMES / "concept_flags.parquet")
    remap = pd.read_parquet(C.FRAMES / "remap_surviving.parquet")
    ai = pd.read_parquet(C.FRAMES / "ai_frame.parquet")
    taken, parts, design = set(), [], []

    def add(df, stratum, catchment, note, incl=None):
        df = df[["doc", "concept"] + (["incl_prob"] if "incl_prob" in df else [])].copy()
        df["stratum"] = stratum
        if incl is not None:
            df["incl_prob"] = incl
        ids = df["doc"] + "|" + df["concept"]
        assert not ids.isin(taken).any() and not ids.duplicated().any(), f"{stratum}: overlap"
        taken.update(ids)
        parts.append(df)
        design.append({"stratum": stratum, "n": len(df), "catchment": catchment, "rule": note})
        print(f"[S0] {stratum}: {len(df)} drawn from catchment {catchment:,}")

    # R0: simple random sample of all links. A hash-ordered top-n over 39M rows, done in DuckDB.
    r0 = con.execute(f"""
        SELECT doc, concept FROM '{C.EDGES}'
        ORDER BY sha256('{C.SEED}|R0|' || doc || '|' || concept) LIMIT 100""").df()
    add(r0, "R0", n_edges, "simple random sample of all links", incl=100 / n_edges)

    h1_frame = remap[remap["created_by_remap"]][["doc", "concept"]]
    h1, catch = draw_links(h1_frame, "H1", 30, taken)
    add(h1, "H1", catch, "links created only by the mislink remap", incl=30 / catch)

    acr = flags[flags["h2_reason"].str.contains("all_caps|acronym", na=False) & (flags["n_links"] > 0)]
    short = flags[(flags["h2_reason"] == "short<=5") & (flags["n_links"] > 0)]
    h2a, nc = draw_concept_first(con, acr, "H2a", 15, taken)
    add(h2a, "H2a", nc, "acronym-like concept names; concept-first (catchment = concepts)")
    h2b, nc = draw_concept_first(con, short, "H2b", 15, taken)
    add(h2b, "H2b", nc, "short (<=5 chars) common-word names; concept-first (catchment = concepts)")
    h3c = flags[flags["h3_disambig"] & (flags["n_links"] > 0)]
    h3, nc = draw_concept_first(con, h3c, "H3", 20, taken)
    add(h3, "H3", nc, "parenthetical (disambiguated) Wikipedia titles; concept-first")

    # H4: pool of AI-concept links whose concept has a QID; eligible if the concept's QID is not among the
    # paper's OpenAlex concepts (and the paper has at least one OpenAlex concept with a QID).
    ai_q = ai[ai["qid"].notna() & (ai["n_links"] > 0)]
    pool = con.execute(f"""
        SELECT e.doc, e.concept FROM '{C.EDGES}' e WHERE e.concept IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY sha256('{C.SEED}|H4pool|' || e.doc || '|' || e.concept) LIMIT {C.S0_H4_POOL + 200}""",
        [ai_q["concept"].tolist()]).df()
    pool = pool[~(pool["doc"] + "|" + pool["concept"]).isin(taken)].head(C.S0_H4_POOL)
    papers, missing = T.fetch_papers(pool["doc"].tolist())
    qid_of = dict(zip(ai_q["concept"], ai_q["qid"]))
    status = []
    for d, c in zip(pool["doc"], pool["concept"]):
        p = papers.get(d)
        oa = {q for _, q, _ in (p["openalex_concepts"] if p else []) if q}
        status.append("no_paper" if p is None else "no_openalex_qids" if not oa else
                      "agrees" if qid_of[c] in oa else "disagrees")
    pool["h4_status"] = status
    print("[S0] H4 pool:", pool["h4_status"].value_counts().to_dict())
    elig = pool[pool["h4_status"] == "disagrees"]
    h4, catch = draw_links(elig, "H4", 20, taken)
    add(h4, "H4", catch, f"pool of {len(pool)} random AI-concept links; eligible = concept QID absent from "
        f"paper's OpenAlex concepts; pool status {pool['h4_status'].value_counts().to_dict()}")

    s0 = pd.concat(parts, ignore_index=True)
    assert len(s0) == 200 and s0[["doc", "concept"]].drop_duplicates().shape[0] == 200

    # pilot set P: diagnostics + 3 longest abstracts + 2 title-only, from a pool not in S0
    pp = con.execute(f"""SELECT doc, concept FROM '{C.EDGES}'
        ORDER BY sha256('{C.SEED}|Ppool|' || doc || '|' || concept) LIMIT 500""").df()
    pp = pp[~(pp["doc"] + "|" + pp["concept"]).isin(taken)]
    pp_papers, _ = T.fetch_papers(pp["doc"].tolist())
    pp["alen"] = [len(pp_papers[d]["abstract"]) if d in pp_papers else -1 for d in pp["doc"]]
    pp["tonly"] = [d in pp_papers and pp_papers[d]["has_title"] and not pp_papers[d]["has_abstract"] for d in pp["doc"]]
    p_long = pp.nlargest(3, "alen")
    p_title = pp[pp["tonly"]].head(2)
    p = pd.concat([pd.DataFrame([{"doc": d, "concept": WIKI + c, "stratum": "P_diag"} for d, c in DIAGNOSTIC]),
                   p_long[["doc", "concept"]].assign(stratum="P_long"),
                   p_title[["doc", "concept"]].assign(stratum="P_title_only")], ignore_index=True)
    # every diagnostic link must exist in the graph
    chk = con.execute(f"SELECT count(*) FROM '{C.EDGES}' WHERE doc || '|' || concept IN (SELECT unnest(?::VARCHAR[]))",
                      [(p["doc"] + "|" + p["concept"]).tolist()]).fetchone()[0]
    assert chk == len(p), f"pilot links found in graph: {chk} of {len(p)}"

    for name, df in [("S0", s0), ("P", p)]:
        build_and_save(con, name, df)
    pd.DataFrame(design).to_csv(C.SAMPLES / "S0_design.csv", index=False)
    write_design_md(design, s0)


def build_and_save(con, name, df):
    """Attach frozen inputs (SPEC §3.1), verify every link against the graph, save."""
    df = df.copy()
    df["item"] = df["doc"] + "|" + df["concept"]
    n_in = con.execute(f"SELECT count(*) FROM '{C.EDGES}' WHERE doc || '|' || concept IN (SELECT unnest(?::VARCHAR[]))",
                       [df["item"].tolist()]).fetchone()[0]
    if n_in != len(df):
        raise RuntimeError(f"{name}: {len(df) - n_in} sampled links are not in the graph")
    papers, missing = T.fetch_papers(df["doc"].tolist())
    cinfo, _ = T.fetch_concept_info(df["concept"].tolist(), C.CACHE / "wikidata_cache.json")
    states, fl = [], []
    for d, c in zip(df["doc"], df["concept"]):
        s, f = T.prepare_input(papers.get(d), cinfo[c])
        p = papers.get(d) or {}
        f.update({k: p.get(k) for k in ("abs_tokens", "abs_gaps", "abs_collisions")})
        states.append(json.dumps(s, ensure_ascii=False) if s else None)
        fl.append(f)
    df["state"] = states
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(fl)], axis=1)
    C.SAMPLES.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.SAMPLES / f"{name}.parquet", index=False)
    print(f"[{name}] saved {len(df)} links: paper text missing {len(missing)}, no_input {int(df['no_input'].sum())}, "
          f"no abstract {int((~df['has_abstract']).sum())}, truncated {int(df['abstract_truncated'].sum())}, "
          f"no description {int((~df['has_description']).sum())}, abstract gaps>0 {int((df['abs_gaps'].fillna(0) > 0).sum())}, "
          f"collisions>0 {int((df['abs_collisions'].fillna(0) > 0).sum())}")
    print(df.groupby("stratum").agg(n=("item", "size"), no_abstract=("has_abstract", lambda s: int((~s).sum()))).to_string())


def write_design_md(design, s0):
    lines = [f"# S0 design as drawn ({date.today()}, seed {C.SEED})", "",
             "| Stratum | n | Catchment | Rule |", "|---|---:|---:|---|"]
    lines += [f"| {d['stratum']} | {d['n']} | {d['catchment']:,} | {d['rule']} |" for d in design]
    lines += ["", "Strata were drawn in this order, each without replacement from links not drawn before.",
              "Concept-first strata: catchment counts concepts; inclusion probability per link = (n / concepts) x (1 / links of the concept).",
              "", "Concepts in the concept-first strata:", ""]
    for st in ["H2a", "H2b", "H3"]:
        names = [T.concept_name_from_url(c) for c in s0.loc[s0["stratum"] == st, "concept"]]
        lines.append(f"- **{st}**: " + ", ".join(names))
    (C.SAMPLES / "S0_design.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
