"""Write the document and link exclusions for the cleaned corpus and its sensitivity variants.

Main corpus removes non-research records, paratext and retractions, and collapses versions of one paper.
Copies must share a normalised title of at least MIN_TITLE characters, in a group of at most MAX_GROUP within
MAX_YEARS, so generic titles such as "Introduction" are left alone. The copy kept has a real date, earliest first.
Variants add: no_abstract (title-only papers), late_records (record created since 2020, 5+ years after the
stated date) and share02 (links holding under 2% of their paper's squared PageRank).
"""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EV = (ROOT / "data_processed/evidence").as_posix()
P = ROOT / "data_processed/audit"
KEEP_TYPES = {"article", "preprint", "book-chapter", "review", "dissertation", "book"}
MIN_TITLE, MAX_GROUP, MAX_YEARS = 30, 20, 3
MIN_SHARE = 0.02


def main():
    m = pd.read_parquet(P / "doc_metadata.parquet")
    other_type = ~m.type.isin(KEEP_TYPES)
    print("documents", len(m), "| other record types", int(other_type.sum()), m[other_type].type.value_counts().head(10).to_dict())
    print("paratext", int(m.paratext.sum()), "retracted", int(m.retracted.sum()))
    base = other_type | m.paratext | m.retracted

    c = m[~base & (m.title_len >= MIN_TITLE) & (m.title_hash != "")].copy()
    c["year"] = c.date.str[:4].astype(int)
    g = c.groupby("title_hash").year.agg(["size", "min", "max"])
    ok = g[(g["size"] > 1) & (g["size"] <= MAX_GROUP) & (g["max"] - g["min"] <= MAX_YEARS)].index
    d = c[c.title_hash.isin(ok)].copy()
    d["jan1"] = d.date.str[5:] == "01-01"
    d = d.sort_values(["title_hash", "jan1", "date", "doc"])
    copies = d[d.duplicated("title_hash", keep="first")]
    print("title groups collapsed", len(ok), "copies removed", len(copies), "by type", copies.type.value_counts().head(5).to_dict())
    print("groups left alone as too large or too spread", int(((g["size"] > 1) & ~g.index.isin(ok)).sum()))

    main_ex = set(m[base].doc) | set(copies.doc)
    print("main corpus removes", len(main_ex), "keeps", len(m) - len(main_ex), f"({1 - len(main_ex) / len(m):.1%})")
    write = lambda docs, name: pd.DataFrame({"doc": sorted(docs)}).to_parquet(P / name, index=False)
    write(main_ex, "doc_exclude.parquet")
    write(main_ex | set(m[~m.has_abstract].doc), "doc_exclude_no_abstract.parquet")
    created, pub = pd.to_datetime(m.created, errors="coerce"), pd.to_datetime(m.date, errors="coerce")
    late = m[(created >= "2020") & ((created - pub).dt.days / 365.25 >= 5)]
    write(main_ex | set(late.doc), "doc_exclude_late_records.parquet")
    print("variant no_abstract removes", int((~m.has_abstract).sum()), "| late_records removes", len(late))

    con = duckdb.connect()
    con.execute("SET threads TO 32")
    target = (P / "links_share02.parquet").as_posix()
    con.execute(f"""COPY (WITH t AS (SELECT doc, sum(pagerank * pagerank) AS sq FROM '{EV}/annotations/*.parquet' GROUP BY 1)
        SELECT a.doc, a.concept FROM '{EV}/annotations/*.parquet' a JOIN t USING (doc)
        WHERE a.kept_sq08 AND a.pagerank * a.pagerank / t.sq < {MIN_SHARE}) TO '{target}' (FORMAT PARQUET)""")
    print("variant share02 removes links", con.execute(f"SELECT count(*) FROM '{target}'").fetchone()[0])


if __name__ == "__main__":
    main()
