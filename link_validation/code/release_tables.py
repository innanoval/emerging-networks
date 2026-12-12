"""Two link-quality tables for the knowledge-graph release (Zenodo), built from the frozen link-validation results.

    python release_tables.py

Inputs (read only): results/flags_per_concept.csv (screening of the AI concepts, 30 links each, decision-model panel),
confirm/per_concept.csv (confirmation of the 19 flagged focal concepts, 40 fresh links each, LLM judges with
adjudication), rank_analysis/rank_analysis_tables.csv (precision by rank), and from the release being built
(emerging-networks/kg_release/tabular): concept_ids.parquet (concept IRIs) and edges_paper_concept.parquet (links).
No API calls. Writes into emerging-networks/kg_release/:
  aikg_link_quality_ai_concepts.csv   one row per screened AI concept
  aikg_link_precision_by_rank.csv     precision of all links and of AI-concept links by the concept's rank in its paper
"""
from pathlib import Path

import duckdb
import pandas as pd

LV = Path(__file__).resolve().parent.parent
REL = LV.parent / "emerging-networks" / "kg_release"
TAB = REL / "tabular"


def concept_table():
    f = pd.read_csv(LV / "results/flags_per_concept.csv")
    c = pd.read_csv(LV / "confirm/per_concept.csv")
    ids = pd.read_parquet(TAB / "concept_ids.parquet", columns=["concept", "iri"])
    links = duckdb.sql(f"SELECT concept, count(*) AS links FROM '{(TAB / 'edges_paper_concept.parquet').as_posix()}' GROUP BY 1").df()
    t = f.merge(ids, on="concept", how="left").merge(links, on="concept", how="left")
    if t.iri.isna().any() or t.links.isna().any():
        raise SystemExit(f"concepts without IRI or links in the release: {t.loc[t.iri.isna() | t.links.isna(), 'name'].tolist()}")
    cc = c.set_index("concept")
    rows = []
    for r in t.itertuples():
        row = {"concept_iri": r.iri, "wikipedia_url": r.concept, "name": r.name, "links": int(r.links),
               "screen_links_judged": int(r.n), "screen_wrong": int(r.wrong), "screen_unresolved": int(r.unresolved),
               "screen_wrong_share": round(r.error_rate, 3), "screen_q_bh": float(f"{r.p_bh:.3g}"), "screen_flagged": bool(r.flag)}
        if r.concept in cc.index:
            x = cc.loc[r.concept]
            row.update(confirm_links_judged=int(x.strict_n),
                       confirm_strict_wrong_share=round(x.strict_rate, 3), confirm_strict_lo=round(x.strict_lo, 3), confirm_strict_hi=round(x.strict_hi, 3),
                       confirm_lenient_wrong_share=round(x.lenient_rate, 3), confirm_lenient_lo=round(x.lenient_lo, 3), confirm_lenient_hi=round(x.lenient_hi, 3))
            row["verdict"] = ("confirmed: off-topic" if x.off_topic else "confirmed: related but not the concept" if x.confirmed else "not confirmed")
        else:
            row["verdict"] = "flagged, not re-checked" if r.flag else "not flagged"
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["screen_flagged", "screen_wrong_share", "links"], ascending=[False, False, False])
    out["confirm_links_judged"] = out["confirm_links_judged"].astype("Int64")
    out.to_csv(REL / "aikg_link_quality_ai_concepts.csv", index=False)
    return out


def rank_table():
    t = pd.read_csv(LV / "rank_analysis/rank_analysis_tables.csv")
    n_all = int(t[(t.table == "top_k_R1_rk_kept") & (t.group == "all")].population_links.iloc[0])
    n_ai = int(t[(t.table == "top_k_A1") & (t.group == "all")].population_links.iloc[0])
    rows = []
    for scope, tb, n in (("all links", "R1_by_rank_group", n_all), ("AI-concept links", "A1_by_rank_group", n_ai)):
        for r in t[(t.table == tb) & (t.rank_def == "rk_kept")].itertuples():
            rows.append(dict(scope=scope, rule="rank group", rank=r.group, links=int(r.population_links), share_of_links=round(r.population_links / n, 3),
                             precision=round(r.prec_pooled, 3), precision_lo=round(r.prec_pooled_lo, 3), precision_hi=round(r.prec_pooled_hi, 3)))
    for scope, tb in (("all links", "top_k_R1_rk_kept"), ("AI-concept links", "top_k_A1")):
        for r in t[t.table == tb].itertuples():
            lo, hi, p = ((r.prec_poststrat_lo, r.prec_poststrat_hi, r.prec_poststrat_pooled) if scope == "all links"
                         else (r.prec_pooled_lo, r.prec_pooled_hi, r.prec_pooled))
            rows.append(dict(scope=scope, rule="top k", rank=r.group.replace("top", "1-") if r.group != "top1" else "1",
                             links=int(r.population_links), share_of_links=round(r.share_links, 3), share_of_papers_with_a_link=round(r.share_papers, 3),
                             precision=round(p, 3), precision_lo=round(lo, 3), precision_hi=round(hi, 3),
                             share_of_correct_links_kept=round(r.correct_retained, 3) if pd.notna(getattr(r, "correct_retained", float("nan"))) else None))
    out = pd.DataFrame(rows)
    out.to_csv(REL / "aikg_link_precision_by_rank.csv", index=False)
    return out


if __name__ == "__main__":
    a = concept_table()
    print("concepts", len(a), a.verdict.value_counts().to_dict())
    b = rank_table()
    print(b.to_string(index=False))
