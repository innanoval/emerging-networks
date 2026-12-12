"""Audit paper metadata and test whether PageRank separates good annotations from bad ones.

Metadata: extracts dates, type and normalised title for every paper in the corpus (dated 2010 onward).
PageRank benchmarks, both for links kept by the time-series filter:
  A. Per paper, within named concepts: does the paper's text mention the concept?
  B. Across concepts: links to concepts labelled NOISE by both passes against those labelled AI by both.
Scores: pagerank, its share of the paper's squared total, its ratio to the paper's maximum, and rank.
"""
import gzip
import hashlib
import multiprocessing as mp
import re
from pathlib import Path

import duckdb
import orjson
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
EV = (ROOT / "data_processed/evidence").as_posix()
G = (ROOT / "data_processed/graph").as_posix()
OUT = ROOT / "results/audit"
PROC = ROOT / "data_processed/audit"
WIKI = "http://en.wikipedia.org/wiki/"
# Distinctive names, so a paper linked to one should normally use the term.
NAMED = {"ChatGPT": ("chatgpt", "chat gpt", "chat-gpt"), "Large_language_model": ("large language model", "llm"), "GPT-4": ("gpt-4", "gpt4", "gpt 4"),
         "Prompt_engineering": ("prompt",), "Diffusion_model": ("diffusion model", "diffusion probabilistic", "ddpm"), "Federated_learning": ("federated",),
         "Graph_neural_network": ("graph neural", "gnn", "graph convolution"), "Retrieval-augmented_generation": ("retrieval-augmented", "retrieval augmented", " rag "),
         "BERT_(language_model)": ("bert",), "XGBoost": ("xgboost", "extreme gradient boosting"), "U-Net": ("u-net", "unet"), "Vision_transformer": ("vision transformer", "vit")}
SPACE = re.compile(r"[^a-z0-9]+")
_links = None


def init(path):
    global _links
    frame = pd.read_parquet(path)
    _links = frame.groupby("doc").concept.apply(list).to_dict()


def scan(path):
    meta, hits = [], []
    with gzip.open(path, "rb") as f:
        for line in f:
            d = orjson.loads(line)
            date = d.get("publication_date") or ""
            if date < "2010":
                continue
            doc = str(d["id"]).rsplit("/", 1)[-1]
            title = d.get("title") or ""
            norm = SPACE.sub(" ", title.lower()).strip()
            source = ((d.get("primary_location") or {}).get("source") or {})
            meta.append((doc, date, d.get("publication_year"), d.get("created_date") or "", d.get("type") or "", bool(d.get("is_paratext")), bool(d.get("is_retracted")),
                         bool(d.get("doi")), source.get("type") or "", len(norm), hashlib.md5(norm.encode()).hexdigest()[:16] if len(norm) >= 20 else "", bool(d.get("abstract_inverted_index")), int(d.get("cited_by_count") or 0)))
            concepts = _links.get(doc)
            if concepts:
                idx = d.get("abstract_inverted_index") or {}
                text = " " + (title + " " + " ".join(w for _, w in sorted((p, w) for w, ps in idx.items() for p in ps))).lower() + " "
                for c in concepts:
                    hits.append((doc, c, any(t in text for t in NAMED[c])))
    return meta, hits


def auc(y, x):
    return round(float(roc_auc_score(y, x)), 3) if 0 < y.sum() < len(y) else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads TO 32")
    named = pd.DataFrame({"concept": [WIKI + c for c in NAMED]})
    con.register("nm", named)
    link_path = (PROC / "_named_links.parquet").as_posix()
    con.execute(f"""COPY (SELECT DISTINCT doc, replace(concept, '{WIKI}', '') AS concept FROM '{EV}/annotations/*.parquet' JOIN nm USING (concept) WHERE kept_sq08) TO '{link_path}' (FORMAT PARQUET)""")
    files = [f for f in Path("D:/Data/openalex/filtered-ai").glob("ai#*.gz") if f.stat().st_size > 100]
    metas, hits = [], []
    with mp.Pool(32, init, (link_path,)) as pool:
        for i, (m, h) in enumerate(pool.imap_unordered(scan, files)):
            metas.extend(m)
            hits.extend(h)
            if i % 200 == 0:
                print("files", i, flush=True)
    meta = pd.DataFrame(metas, columns=["doc", "date", "pub_year", "created", "type", "paratext", "retracted", "has_doi", "source_type", "title_len", "title_hash", "has_abstract", "cites"])
    meta.to_parquet(PROC / "doc_metadata.parquet", index=False)
    pd.DataFrame(hits, columns=["doc", "concept", "mentions"]).to_parquet(PROC / "named_mentions.parquet", index=False)
    print("metadata rows", len(meta), flush=True)

    # Per-document annotation scores for kept links.
    con.execute(f"""CREATE TABLE scored AS WITH t AS (SELECT doc, sum(pagerank * pagerank) AS sq, max(pagerank) AS top, count(*) AS n FROM '{EV}/annotations/*.parquet' GROUP BY 1)
        SELECT a.doc, a.concept, max(a.pagerank) AS pr, min(a.pr_rank) AS rnk, any_value(t.sq) AS sq, any_value(t.top) AS top, any_value(t.n) AS n
        FROM '{EV}/annotations/*.parquet' a JOIN t USING (doc) WHERE a.kept_sq08 GROUP BY 1, 2""")
    con.execute("ALTER TABLE scored ADD COLUMN share DOUBLE; UPDATE scored SET share = pr * pr / sq")
    con.execute("ALTER TABLE scored ADD COLUMN ratio DOUBLE; UPDATE scored SET ratio = pr / top")

    h = con.execute(f"""SELECT s.*, replace(s.concept, '{WIKI}', '') AS name, m.mentions FROM scored s JOIN '{(PROC / "named_mentions.parquet").as_posix()}' m ON s.doc = m.doc AND replace(s.concept, '{WIKI}', '') = m.concept""").fetchdf()
    rows = []
    for name, g in h.groupby("name"):
        rows.append(dict(concept=name, n=len(g), mention_rate=round(g.mentions.mean(), 3), auc_pagerank=auc(g.mentions, g.pr), auc_share=auc(g.mentions, g.share), auc_ratio=auc(g.mentions, g.ratio), auc_rank=auc(g.mentions, -g.rnk),
                         pr_mention=round(g[g.mentions].pr.median(), 5), pr_no_mention=round(g[~g.mentions].pr.median(), 5) if (~g.mentions).any() else None))
    a = pd.DataFrame(rows).sort_values("n", ascending=False)
    a.to_csv(OUT / "pagerank_named_concepts.csv", index=False)
    print("\nA. Does the paper mention the named concept? (AUC 0.5 = no separation)\n", a.to_string(index=False), flush=True)

    labels = pd.read_csv(ROOT / "results/vetting/labels_merged.csv", keep_default_na=False)
    lab = labels[(labels.label_A == labels.label_B)][["url", "label_A"]].rename(columns={"url": "concept", "label_A": "label"})
    con.register("lab", lab)
    b = con.execute("""SELECT label, count(*) AS links, median(pr) AS med_pr, median(share) AS med_share, median(ratio) AS med_ratio, median(rnk) AS med_rank,
        quantile_cont(pr, 0.1) AS p10_pr, quantile_cont(pr, 0.9) AS p90_pr FROM scored JOIN lab USING (concept) GROUP BY 1 ORDER BY 1""").fetchdf()
    b.to_csv(OUT / "pagerank_by_label.csv", index=False)
    print("\nB. Kept links by concept label\n", b.round(5).to_string(index=False), flush=True)
    sam = con.execute("SELECT label, pr, share, ratio, rnk FROM scored JOIN lab USING (concept) WHERE label IN ('AI', 'NOISE') USING SAMPLE 2000000").fetchdf()
    y = (sam.label == "AI").astype(int)
    print("AUC AI vs NOISE links: pagerank", auc(y, sam.pr), "share", auc(y, sam.share), "ratio", auc(y, sam.ratio), "rank", auc(y, -sam.rnk), flush=True)

    # What each threshold would remove. A useful one removes far more bad links than good ones.
    tests = [("pr", v) for v in (0.001, 0.002, 0.005, 0.01, 0.02)] + [("share", v) for v in (0.005, 0.01, 0.02, 0.05)] + [("ratio", v) for v in (0.1, 0.2, 0.3, 0.5)]
    th = []
    for col, v in tests:
        row = {"score": col, "threshold": v}
        row["bad_named_removed"] = round(float((h[~h.mentions][col] < v).mean()), 3)
        row["good_named_removed"] = round(float((h[h.mentions][col] < v).mean()), 3)
        for lb in ("NOISE", "AI", "DOMAIN", "GENERIC"):
            row[lb.lower() + "_removed"] = round(float((sam[sam.label == lb][col] < v).mean()), 3) if lb in ("NOISE", "AI") else None
        row["all_links_removed"] = con.execute(f"SELECT avg(({col} < {v})::INT) FROM scored").fetchone()[0]
        th.append(row)
    t = pd.DataFrame(th).drop(columns=["domain_removed", "generic_removed"]).round(3)
    t.to_csv(OUT / "pagerank_threshold_tests.csv", index=False)
    print("\nThreshold tests: share of links removed\n", t.to_string(index=False), flush=True)

    # Metadata audit.
    con.register("meta", meta)
    print("\nTypes:", meta.type.value_counts().head(10).to_dict())
    print("paratext", int(meta.paratext.sum()), "retracted", int(meta.retracted.sum()), "no DOI", int((~meta.has_doi).sum()), "no abstract", int((~meta.has_abstract).sum()), "short or missing title", int((meta.title_hash == "").sum()))
    print("pub_year differs from date:", int((meta.pub_year.astype("Int64").astype(str) != meta.date.str[:4]).sum()))
    d = meta[meta.title_hash != ""]
    dup = d.groupby("title_hash").size()
    print("title groups", len(dup), "papers in a duplicated title", int(dup[dup > 1].sum()), "surplus copies", int((dup[dup > 1] - 1).sum()), "share", round(float((dup[dup > 1] - 1).sum() / len(d)), 4), "largest", int(dup.max()))
    print("by type among duplicates:", d[d.title_hash.isin(dup[dup > 1].index)].type.value_counts().head(6).to_dict())
    created = pd.to_datetime(meta.created, errors="coerce")
    pub = pd.to_datetime(meta.date, errors="coerce")
    gap = (created - pub).dt.days / 365.25
    print("years from publication to OpenAlex record: quantiles", gap.quantile([.01, .1, .5, .9, .99]).round(2).to_dict(), "created before published by >1y", int((gap < -1).sum()))
    for lo, hi in ((2, 5), (5, 99)):
        late = meta[(gap >= lo) & (gap < hi) & (created >= "2020")]
        print(f"record created since 2020, {lo}-{hi} years after stated date:", len(late), "by year", late.date.str[:4].value_counts().sort_index().tail(6).to_dict())
    print("future dated (after 2025-06):", int((meta.date >= "2025-07").sum()))

    # Are date errors visible in named concepts before they could exist?
    start = {"ChatGPT": "2022-11-30", "GPT-4": "2023-03-14", "Retrieval-augmented_generation": "2020-05-01"}
    x = pd.read_parquet(PROC / "named_mentions.parquet").merge(meta[["doc", "date", "created", "type"]], on="doc")
    for c, s in start.items():
        g = x[x.concept == c]
        p = g[g.date < s]
        m = p[p.mentions]
        print(f"{c}: {len(g)} papers, {len(p)} dated before {s}, of which mention it {len(m)}; those with record created after that date {int((m.created >= s).sum())}; dated 1 Jan {int(m.date.str[5:].eq('01-01').sum())}")
    print("mention rate after launch:", {c: round(float(x[(x.concept == c) & (x.date >= s)].mentions.mean()), 3) for c, s in start.items()})


if __name__ == "__main__":
    main()
