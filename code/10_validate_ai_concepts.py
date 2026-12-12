"""Check per year whether each AI concept's linked papers mention it, using its name phrase or initialism.

A concept is flagged when any year with at least MIN_DOCS papers has support below MIN_SUPPORT. This is a
screening report only: literal support is low for many valid concepts whose page title papers rarely use
(MNIST database, Residual neural network). The exclusion list comes from 11_write_exclusions.py.
"""
import gzip
import multiprocessing as mp
import re
import urllib.parse
from pathlib import Path

import duckdb
import orjson
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
G = (ROOT / "data_processed/graph").as_posix()
OUT = ROOT / "results/vetting"
MIN_DOCS, MIN_SUPPORT = 100, 0.5
TOKEN = re.compile(r"[A-Za-z0-9]+")
_docs, _terms = None, None


def terms(url):
    name = urllib.parse.unquote(url.rsplit("/", 1)[-1]).replace("_", " ")
    base = re.sub(r"\s*\(.*?\)", "", name).strip().replace("–", "-")
    words = TOKEN.findall(base)
    return base.lower(), "".join(w[0] for w in words).upper() if len(words) >= 3 else None


def init(path, t):
    global _docs, _terms
    _docs = pd.read_parquet(path).groupby("doc").concept.apply(list).to_dict()
    _terms = t


def scan(path):
    out = []
    with gzip.open(path, "rb") as f:
        for line in f:
            d = orjson.loads(line)
            doc = str(d["id"]).rsplit("/", 1)[-1]
            cs = _docs.get(doc)
            if not cs:
                continue
            idx = d.get("abstract_inverted_index") or {}
            text = (d.get("title") or "") + " " + " ".join(w for _, w in sorted((p, w) for w, ps in idx.items() for p in ps))
            low, toks = text.replace("–", "-").lower(), set(TOKEN.findall(text))
            for c in cs:
                phrase, ini = _terms[c]
                out.append((doc, c, (d.get("publication_date") or "")[:4], phrase in low or (ini is not None and (ini in toks or ini + "s" in toks))))
    return out


def main():
    res = pd.read_csv(ROOT / "results/rq1/concept_bursts_vetted.csv", keep_default_na=False)
    ai = list(res[res.ai_union.astype(str) == "True"].url)
    t = {u: terms(u) for u in ai}
    con = duckdb.connect()
    con.register("a", pd.DataFrame({"concept": ai}))
    path = (ROOT / "data_processed/_ai_docs.parquet").as_posix()
    con.execute(f"COPY (SELECT doc, concept FROM '{G}/links.parquet' JOIN a USING (concept)) TO '{path}' (FORMAT PARQUET)")
    files = [f for f in Path("D:/Data/openalex/filtered-ai").glob("ai#*.gz") if f.stat().st_size > 100]
    rows = []
    with mp.Pool(32, init, (path, t)) as pool:
        for r in pool.imap_unordered(scan, files):
            rows.extend(r)
    h = pd.DataFrame(rows, columns=["doc", "concept", "year", "support"])
    y = h.groupby(["concept", "year"]).support.agg(["size", "mean"]).reset_index()
    low = y[(y["size"] >= MIN_DOCS) & (y["mean"] < MIN_SUPPORT)]
    summary = h.groupby("concept").support.agg(n="size", support="mean").reset_index()
    summary["flagged"] = summary.concept.isin(low.concept)
    summary["worst_year_support"] = summary.concept.map(y[y["size"] >= MIN_DOCS].groupby("concept")["mean"].min())
    summary["name"] = summary.concept.map(lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " "))
    summary.sort_values("n", ascending=False).to_csv(OUT / "ai_concept_text_validation.csv", index=False, encoding="utf8")
    print("AI concepts", len(ai), "flagged", int(summary.flagged.sum()), "unsupported links", int((~h.support).sum()), "of", len(h))
    print(summary.support.describe().round(3).to_string())
    print(summary[summary.flagged].sort_values("n", ascending=False)[["name", "n", "support", "worst_year_support"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
