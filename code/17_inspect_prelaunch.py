"""List papers linked to a concept before its real-world start, to see why they are there."""
import gzip
import multiprocessing as mp
from pathlib import Path

import duckdb
import orjson
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
G = (ROOT / "data_processed/graph").as_posix()
CONCEPT = "http://en.wikipedia.org/wiki/ChatGPT"
BEFORE = "2023"
TERMS = ("chatgpt", "chat gpt", "chat-gpt")
_docs = None


def init(docs):
    global _docs
    _docs = docs


def scan(path):
    out = []
    with gzip.open(path, "rb") as f:
        for line in f:
            d = orjson.loads(line)
            doc = str(d["id"]).rsplit("/", 1)[-1]
            if doc not in _docs:
                continue
            idx = d.get("abstract_inverted_index") or {}
            text = (d.get("title") or "") + " " + " ".join(w for _, w in sorted((p, w) for w, ps in idx.items() for p in ps))
            low = text.lower()
            out.append(dict(doc=doc, date=d.get("publication_date"), created=d.get("created_date"), type=d.get("type"), lang=d.get("language"),
                            mentions=any(t in low for t in TERMS), gpt="gpt" in low, chat="chat" in low, has_abstract=bool(idx), title=(d.get("title") or "")[:95]))
    return out


def main():
    docs = set(duckdb.sql(f"SELECT doc FROM '{G}/links.parquet' WHERE concept = '{CONCEPT}' AND quarter < '{BEFORE}'").df().doc)
    print("papers before", BEFORE, len(docs))
    files = [f for f in Path("D:/Data/openalex/filtered-ai").glob("ai#*.gz") if f.stat().st_size > 100]
    rows = []
    with mp.Pool(16, init, (docs,)) as pool:
        for r in pool.imap_unordered(scan, files):
            rows.extend(r)
    h = pd.DataFrame(rows).sort_values("date")
    h.to_csv(ROOT / "results/vetting/chatgpt_prelaunch_papers.csv", index=False, encoding="utf8")
    h["year"] = h.date.str[:4]
    h["after_launch"] = h.date >= "2022-11-30"
    print(h.groupby("year")[["mentions", "gpt", "chat", "has_abstract", "after_launch"]].sum().assign(n=h.groupby("year").size()).to_string())
    print("created year:", h.created.str[:4].value_counts().sort_index().to_dict())
    print("jan1 dates:", int(h.date.str[5:].eq("01-01").sum()), "types:", h.type.value_counts().to_dict(), "lang:", h.lang.value_counts().head(5).to_dict())
    print(h[h.year < "2022"][["date", "created", "mentions", "gpt", "chat", "title"]].to_string(index=False))


if __name__ == "__main__":
    main()
