"""Text evidence for suggested mislink remappings, decided per document without human review.

A document linked to a source concept supports a target only if its title or abstract contains the
target's full phrase. Initialisms are reported but give no support: a mislink usually arises because the
acronym is in the text, so its presence says nothing about which expansion is meant. A mapping is accepted when support among the source's
documents is at least MIN_RATE and at least MIN_LIFT times the corpus rate (from a 5% document sample);
then only supporting documents are remapped. Sources of all suggested mappings stay NOISE otherwise.
Single-word targets have no distinctive term and cannot be accepted.
"""
import gzip
import hashlib
import multiprocessing as mp
import re
import sys
from pathlib import Path

import duckdb
import orjson
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "results/vetting"
EV = (ROOT / "data_processed/evidence").as_posix()
SRC = Path("D:/Data/openalex/filtered-ai")
MIN_RATE, MIN_LIFT = 0.20, 5.0
TOKEN = re.compile(r"[A-Za-z0-9]+")
_docs, _cands = None, None


def terms_for(target):
    base = re.sub(r"\s*\(.*?\)", "", target).strip()
    words = TOKEN.findall(base)
    if len(words) < 2:
        return None, None
    return base.lower(), "".join(w[0] for w in words).upper()


def load_candidates():
    m = pd.read_csv(V / "labels_merged.csv", keep_default_na=False)
    m = m[(m.label_A == "NOISE") | (m.label_B == "NOISE")]
    rows = []
    for _, r in m.iterrows():
        for t in {r.maps_to_A, r.maps_to_B} - {""}:
            phrase, initialism = terms_for(t)
            rows.append({"source": r.url, "source_name": r["name"], "target": t, "phrase": phrase, "initialism": initialism})
    return pd.DataFrame(rows)


def init(doc_path, cands):
    global _docs, _cands
    frame = pd.read_parquet(doc_path)
    _docs = frame.groupby("doc").source.apply(list).to_dict()
    _cands = cands


def text_of(d):
    idx = d.get("abstract_inverted_index") or {}
    pos = sorted((p, w) for w, ps in idx.items() for p in ps)
    return (d.get("title") or "") + " " + " ".join(w for _, w in pos)


def has_phrase(text_low, phrase):
    return phrase is not None and phrase in text_low


def has_initialism(tokens, initialism):
    return initialism is not None and (initialism in tokens or initialism + "s" in tokens)


def scan(path):
    hits, base, n_sample = [], {}, 0
    with gzip.open(path, "rb") as f:
        for line in f:
            d = orjson.loads(line)
            if (d.get("publication_date") or "") < "2010":
                continue
            doc = str(d["id"]).rsplit("/", 1)[-1]
            sources = _docs.get(doc)
            sampled = int(hashlib.md5(doc.encode()).hexdigest()[:4], 16) < 3277
            if not sources and not sampled:
                continue
            text = text_of(d)
            low, tokens = text.lower(), set(TOKEN.findall(text))
            if sampled:
                n_sample += 1
                for t, (p, i) in _cands["terms"].items():
                    if has_phrase(low, p):
                        base[t] = base.get(t, 0) + 1
            for s in sources or []:
                for t, p, i in _cands["by_source"][s]:
                    hits.append((doc, s, t, has_phrase(low, p), has_initialism(tokens, i)))
    return hits, base, n_sample


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cands = load_candidates()
    print("candidate mappings", len(cands), "sources", cands.source.nunique())
    con = duckdb.connect()
    con.register("c", cands[["source"]].drop_duplicates())
    doc_path = ROOT / "data_processed/mislink_source_docs.parquet"
    con.execute(f"""COPY (SELECT DISTINCT a.doc, a.concept AS source FROM '{EV}/annotations/*.parquet' a JOIN c ON a.concept = c.source
                 WHERE a.kept_sq08) TO '{doc_path.as_posix()}' (FORMAT PARQUET)""")
    shared = {"by_source": {s: [(r.target, r.phrase, r.initialism) for r in g.itertuples()] for s, g in cands.groupby("source")},
              "terms": {r.target: (r.phrase, r.initialism) for r in cands.itertuples()}}
    files = [f for f in sorted(SRC.glob("ai#*.gz")) if f.stat().st_size > 100]
    if limit:
        files = files[:limit]
    all_hits, base, n_sample = [], {}, 0
    with mp.Pool(32, init, (doc_path, shared)) as pool:
        for hits, b, n in pool.imap_unordered(scan, files):
            all_hits.extend(hits)
            n_sample += n
            for k, v in b.items():
                base[k] = base.get(k, 0) + v
    h = pd.DataFrame(all_hits, columns=["doc", "source", "target", "support", "acronym"])
    s = h.groupby(["source", "target"]).agg(n_docs=("support", "size"), n_support=("support", "sum"), n_acronym=("acronym", "sum")).reset_index()
    s["rate"] = s.n_support / s.n_docs
    s["base_rate"] = s.target.map(lambda t: base.get(t, 0)) / max(n_sample, 1)
    s["lift"] = s.rate / s.base_rate.clip(lower=1 / max(n_sample, 1))
    s = s.merge(cands, on=["source", "target"])
    s["accepted"] = (s.rate >= MIN_RATE) & (s.lift >= MIN_LIFT) & s.phrase.notna()
    s.sort_values("n_docs", ascending=False).to_csv(V / "mislink_evidence.csv", index=False, encoding="utf8")
    print("sample docs", n_sample, "accepted", int(s.accepted.sum()), "of", len(s))
    # Where two targets are accepted for one source, a document goes to each target it supports.
    ok = h[h.support].merge(s[s.accepted][["source", "target"]], on=["source", "target"])
    ok[["doc", "source", "target"]].to_parquet(ROOT / "data_processed/mislink_remap_docs.parquet", index=False)
    print("remapped document-concept links", len(ok))
    cols = ["source_name", "target", "n_docs", "n_acronym", "n_support", "rate", "base_rate", "lift", "accepted"]
    print(s.sort_values("n_docs", ascending=False)[cols].head(70).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
