"""Assign quarters to documents and reconcile recounted series with the published time series.

Papers dated 1 January are spread as in Janez's pipeline (TDocsByPubDate::InitPropsToSpread in
phase4.log), using that year's quarter shares for every such paper; published counts match
observed + n_jan1 * share, without the logged proportion. Allocation is a deterministic hash of the document id. `quarter_observed` marks real dates.
"""
import hashlib
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EV = (ROOT / "data_processed/evidence").as_posix()
OUT = ROOT / "data_processed"
LOG = ROOT / "data/openAlex-timeSeries-filtered-wikified-ai/phase4.log"
SERIES = ROOT / "data/openAlex-timeSeries-filtered-wikified-ai/openAlex-timeSeries-1grams.txt"
PATTERN = re.compile(r"year (\d{4}):.*proportion = ([\d.]+) -> distr by quarters = \(([\d., ]+)\) = \(([\d., ]+)\)")


def load_spread():
    spread = {}
    for line in open(LOG, encoding="utf8", errors="replace"):
        m = PATTERN.search(line)
        if m:
            counts = np.array([float(x) for x in m.group(4).split(",")])
            spread[int(m.group(1))] = (float(m.group(2)), counts / counts.sum())
    return spread


def allocate(doc, year, spread):
    prop, shares = spread[year]
    u = int(hashlib.md5(doc.encode()).hexdigest()[:12], 16) / 16 ** 12
    return min(int(np.searchsorted(np.cumsum(shares), u, side="right")), 3) + 1


def main():
    spread = load_spread()
    print("years with spread parameters:", sorted(spread))
    con = duckdb.connect()
    con.execute("SET threads TO 32")
    docs = con.execute(f"SELECT doc, pub_date, is_jan1 FROM '{EV}/docs/*.parquet'").fetchdf()
    print("documents", len(docs), "duplicates", len(docs) - docs.doc.nunique())
    print("dated from 2025-07:", int((docs.pub_date >= "2025-07").sum()))
    years = docs.pub_date.str[:4].astype(int)
    months = docs.pub_date.str[5:7].astype(int)
    quarter = ((months - 1) // 3 + 1).to_numpy()
    jan1 = docs.is_jan1.to_numpy()
    in_range = years.isin(spread).to_numpy()
    for i in np.where(jan1 & in_range)[0]:
        quarter[i] = allocate(docs.doc.iat[i], int(years.iat[i]), spread)
    docs["year"] = years
    docs["quarter"] = years.astype(str) + "Q" + pd.Series(quarter).astype(str)
    docs["quarter_observed"] = ~jan1
    docs[["doc", "year", "quarter", "quarter_observed"]].to_parquet(OUT / "doc_quarters.parquet", index=False)
    print("share dated 1 January:", round(jan1.mean(), 4))
    print(docs.groupby("year").is_jan1.mean().round(3).to_dict())

    with open(SERIES, encoding="utf8", errors="replace") as f:
        f.readline()
        header = f.readline().rstrip("\n").split("\t")
        qcols = [(i, c) for i, c in enumerate(header) if len(c) == 6 and c[4] == "Q"]
        names, dfs, rows = [], [], []
        for line in f:
            r = line.rstrip("\n").split("\t")
            if len(r) < len(header) - 1:
                continue
            names.append(r[2])
            dfs.append(int(r[1]))
            rows.append([int(r[i] or 0) for i, _ in qcols])
    published = pd.DataFrame(rows, index=names, columns=[c for _, c in qcols])
    pub_df = pd.Series(dfs, index=names)

    con.register("dq", docs[["doc", "year", "quarter"]])
    long = con.execute(f"""
        SELECT a.concept, d.quarter, count(DISTINCT a.doc) AS n
        FROM '{EV}/annotations/*.parquet' a JOIN dq d USING (doc)
        WHERE a.kept_sq08 GROUP BY 1, 2""").fetchdf()
    recount = long.pivot_table(index="concept", columns="quarter", values="n", fill_value=0)
    common = recount.index.intersection(published.index)
    print("concepts published", len(published), "recounted (any DF)", len(recount), "matched", len(common))
    rc_df = recount.loc[common].sum(axis=1)
    ratio = rc_df / pub_df.loc[common]
    print("recount/published DF: quantiles", ratio.quantile([.01, .1, .5, .9, .99]).round(4).to_dict(),
          "exact", int((rc_df == pub_df.loc[common]).sum()))
    cols = [c for c in published.columns if c in recount.columns and c <= "2024Q4"]
    a = recount.loc[common, cols].to_numpy(float)
    b = published.loc[common, cols].to_numpy(float)
    print("quarter totals recount/published:", {c: float(r) for c, r in zip(cols, (a.sum(0) / b.sum(0)).round(3))})
    big = (b.sum(1) >= 1000)
    cors = [np.corrcoef(x, y)[0, 1] for x, y in zip(a[big], b[big])]
    print("per-concept series correlation (DF>=1000): median", round(float(np.median(cors)), 4),
          "p05", round(float(np.percentile(cors, 5)), 4))
    denom = docs[docs.year <= 2024].groupby("quarter").size()
    denom.rename("n_docs").to_csv(OUT / "docs_per_quarter.csv")


if __name__ == "__main__":
    main()
