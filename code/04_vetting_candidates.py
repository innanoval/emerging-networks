"""Candidate table for concept vetting: concepts with a Kleinberg burst after 2010, plus AI specificity.

AI specificity is measured on each concept's earliest quarter of documents, so that concepts which
later diffused are not penalised: lift = share of those documents with primary subfield AI (1702),
divided by the corpus share in the same quarters.
"""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EV = (ROOT / "data_processed/evidence").as_posix()
DQ = (ROOT / "data_processed/doc_quarters.parquet").as_posix()
FIRST = ROOT / "results/first_pass/concept_bursts_first_pass.csv"
OUT = ROOT / "results/vetting"


def main():
    res = pd.read_csv(FIRST, keep_default_na=False)
    for s in ("5_7", "2_0"):
        res[f"post2010_s{s}"] = res[f"kl_s{s}_onset"].str[:4].between("2011", "2024")
    cand = res[res.post2010_s5_7 | res.post2010_s2_0].copy()
    print("candidates", len(cand), "s5.7", int(cand.post2010_s5_7.sum()), "s2", int(cand.post2010_s2_0.sum()))
    con = duckdb.connect()
    con.execute("SET threads TO 32")
    con.register("cand", cand[["url"]])
    con.execute(f"""
        CREATE TABLE ev AS
        SELECT DISTINCT a.concept AS url, a.doc, q.quarter, q.year, d.primary_subfield AS sf, d.primary_field AS fld
        FROM '{EV}/annotations/*.parquet' a JOIN cand c ON a.concept = c.url
        JOIN '{DQ}' q USING (doc) JOIN '{EV}/docs/*.parquet' d USING (doc)
        WHERE a.kept_sq08 AND q.year <= 2024""")
    base = con.execute(f"""
        SELECT q.quarter, avg((d.primary_subfield = '1702')::INT) AS base_ai, avg((d.primary_field = '17')::INT) AS base_cs
        FROM '{DQ}' q JOIN '{EV}/docs/*.parquet' d USING (doc) GROUP BY 1""").fetchdf()
    con.register("base", base)
    early = con.execute("""
        WITH r AS (SELECT *, percent_rank() OVER (PARTITION BY url ORDER BY quarter) AS pr FROM ev)
        SELECT r.url, count(*) AS early_docs, avg((sf = '1702')::INT) AS early_ai, avg((fld = '17')::INT) AS early_cs,
               avg(base_ai) AS exp_ai, avg(base_cs) AS exp_cs
        FROM r JOIN base USING (quarter) WHERE pr <= 0.25 GROUP BY 1""").fetchdf()
    early["ai_lift"] = early.early_ai / early.exp_ai
    early["cs_lift"] = early.early_cs / early.exp_cs
    overall = con.execute("SELECT url, avg((sf = '1702')::INT) AS all_ai, avg((fld = '17')::INT) AS all_cs FROM ev GROUP BY 1").fetchdf()
    meta = con.execute(f"""SELECT concept AS url, any_value(title) AS title, any_value(classes) AS classes
        FROM '{EV}/concept_meta/*.parquet' GROUP BY 1""").fetchdf()
    keep = ["url", "concept", "df_2010_2024", "macd_paper_score", "kl_s5_7_score", "kl_s5_7_onset", "kl_s2_0_score", "kl_s2_0_onset",
            "post2010_s5_7", "post2010_s2_0"]
    out = cand[keep].merge(early, on="url", how="left").merge(overall, on="url", how="left").merge(meta, on="url", how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "vetting_candidates.csv", index=False, encoding="utf8")
    print(out[["ai_lift", "cs_lift", "df_2010_2024"]].describe(percentiles=[.1, .25, .5, .75, .9]).round(2).to_string())
    for t in (1.25, 1.5, 2.0):
        print(f"ai_lift>={t}", int((out.ai_lift >= t).sum()), "with DF>=500", int(((out.ai_lift >= t) & (out.df_2010_2024 >= 500)).sum()))
    show = ["ChatGPT", "Large_language_model", "Retrieval-augmented_generation", "Graph_neural_network", "Federated_learning", "Deep_learning",
            "Blockchain", "Digital_twin", "Master_of_Laws", "GRU_(Russian_Federation)", "Vintners_Quality_Alliance", "COVID-19", "Permalink", "Florida", "Alzheimer%27s_disease", "XGBoost", "Prompt_engineering", "U-Net"]
    print(out[out.concept.isin(show)][["concept", "df_2010_2024", "early_ai", "exp_ai", "ai_lift", "cs_lift", "all_ai", "kl_s2_0_onset"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
