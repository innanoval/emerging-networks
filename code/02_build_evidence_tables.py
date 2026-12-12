"""Build document-level evidence tables from paired filtered-ai and wikified-ai files.

Keeps documents dated 2010 or later. Annotations are deduplicated by URL within a document and
flagged with the filter behind the time series (squared PageRank, cumulative 0.8) and the
linear 0.9 alternative. A concept is its English page (secUrl) when one exists, else the page itself,
so a document can hold the same concept twice; count distinct documents downstream. Papers dated 1 January are flagged because their quarter is not observed.

Usage: 02_build_evidence_tables.py [--limit N_FILES] [--match TEXT] [--workers N] [--out DIR]
"""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import traceback
from pathlib import Path

import orjson
import pyarrow as pa
import pyarrow.parquet as pq

SRC = Path("D:/Data/openalex")
ROOT = Path(__file__).resolve().parent.parent
TOPIC_ID = lambda x: str(x or "").rsplit("/", 1)[-1]


def kept_count(values, power, threshold):
    """Number of top annotations needed to reach threshold of the total (values sorted descending)."""
    total = sum(v ** power for v in values)
    cum, k = 0.0, 0
    for v in values:
        cum += v ** power
        k += 1
        if cum >= threshold * total - 1e-15:
            break
    return k


def process(task):
    wiki_path, out_dir = task
    stem = wiki_path.name.split("wikified-ai#")[1].replace(".gz", "").replace("#", "_").replace("=", "-")
    done = out_dir / "_done" / f"{stem}.json"
    if done.exists():
        return json.loads(done.read_text())
    ai_path = SRC / "filtered-ai" / ("ai#" + wiki_path.name.split("wikified-ai#")[1])
    docs, topics, ann, meta = [], [], [], {}
    stats = {"file": stem, "lines": 0, "docs": 0, "misaligned": 0, "len_sq08": 0}
    with gzip.open(wiki_path, "rb") as fw, \
            gzip.open(ai_path, "rb") as fa:
        for lw, la in zip(fw, fa):
            stats["lines"] += 1
            w, d = orjson.loads(lw), orjson.loads(la)
            if w.get("openAlexDocId") != d["id"]:
                stats["misaligned"] += 1
                continue
            date = d.get("publication_date") or ""
            if date < "2010":
                continue
            doc = TOPIC_ID(d["id"])
            best, concept_of = {}, {}
            for a in w.get("annotations") or []:
                u = a["url"]
                pr = a.get("pageRank") or 0.0
                if u not in best or pr > best[u]:
                    best[u] = pr
                c = a.get("secUrl") or u
                concept_of[u] = c
                if c not in meta:
                    meta[c] = (a.get("secTitle") or a.get("title"), a.get("wikiDataItemId"),
                               "|".join(c.get("enLabel") or "" for c in (a.get("wikiDataClasses") or [])[:12]))
            ranked = sorted(best.items(), key=lambda x: -x[1])
            vals = [v for _, v in ranked]
            k_sq = kept_count(vals, 2, 0.8) if vals else 0
            k_lin = kept_count(vals, 1, 0.9) if vals else 0
            stats["docs"] += 1
            stats["len_sq08"] += k_sq
            for i, (u, pr) in enumerate(ranked):
                ann.append((doc, concept_of[u], pr, i, i < k_sq, i < k_lin))
            pt = d.get("primary_topic") or {}
            docs.append((doc, date, date[5:] == "01-01", TOPIC_ID(pt.get("id")),
                         TOPIC_ID((pt.get("subfield") or {}).get("id")), TOPIC_ID((pt.get("field") or {}).get("id")),
                         TOPIC_ID((pt.get("domain") or {}).get("id")), d.get("type"), w.get("language"),
                         d.get("abstract_inverted_index") is not None, len(ranked), k_sq))
            for t in d.get("topics") or []:
                topics.append((doc, TOPIC_ID(t.get("id")), TOPIC_ID((t.get("subfield") or {}).get("id")), t.get("score")))

    def write(name, rows, cols):
        path = out_dir / name
        path.mkdir(parents=True, exist_ok=True)
        table = pa.table({c: [r[i] for r in rows] for i, c in enumerate(cols)})
        pq.write_table(table, path / f"{stem}.parquet", compression="zstd")

    if docs:
        write("docs", docs, ["doc", "pub_date", "is_jan1", "primary_topic", "primary_subfield", "primary_field",
                             "primary_domain", "type", "language", "has_abstract", "n_ann", "n_kept"])
        write("annotations", ann, ["doc", "concept", "pagerank", "pr_rank", "kept_sq08", "kept_lin09"])
        if topics:
            write("topics", topics, ["doc", "topic", "subfield", "score"])
        write("concept_meta", [(u, *m) for u, m in meta.items()],
              ["concept", "title", "wikidata", "classes"])
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(stats))
    return stats


def safe(task):
    try:
        return process(task)
    except Exception:
        return {"file": str(task[0]), "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--match", default="")
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--out", default=str(ROOT / "data_processed/evidence"))
    args = ap.parse_args()
    out = Path(args.out)
    files = sorted((SRC / "wikified-ai").glob("wikified-ai#*.gz"), key=os.path.getsize, reverse=True)
    files = [f for f in files if f.stat().st_size > 100]
    if args.match:
        files = [f for f in files if args.match in f.name]
    if args.limit:
        files = files[:args.limit]
    print(f"{len(files)} non-empty files", flush=True)
    total = {"lines": 0, "docs": 0, "misaligned": 0, "len_sq08": 0}
    errors = []
    with mp.Pool(args.workers) as pool:
        for i, s in enumerate(pool.imap_unordered(safe, [(f, out) for f in files]), 1):
            if "error" in s:
                errors.append(s)
                print("ERROR", s["file"], s["error"][-400:], flush=True)
                continue
            for k in total:
                total[k] += s[k]
            if i % 25 == 0:
                print(i, total, flush=True)
    print("DONE", total, "errors", len(errors), flush=True)


if __name__ == "__main__":
    main()
