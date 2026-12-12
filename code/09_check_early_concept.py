"""Share of a concept's papers per year whose text contains its phrase, with sample titles."""
import gzip, multiprocessing as mp, random, sys
from pathlib import Path
import duckdb, orjson, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
G = (ROOT / "data_processed/graph").as_posix()
CHECKS = {"Large_language_model": ["large language model", "llm", "language model"], "Transformer_(deep_learning)": ["transformer"], "Graph_neural_network": ["graph neural"], "Federated_learning": ["federated"], "Prompt_engineering": ["prompt"], "Diffusion_model": ["diffusion model"], "Foundation_model": ["foundation model"]}
_d = None
def init(p):
    global _d
    f = pd.read_parquet(p); _d = f.groupby("doc").concept.apply(list).to_dict()
def text(d):
    i = d.get("abstract_inverted_index") or {}
    return (d.get("title") or "") + " " + " ".join(w for _, w in sorted((p, w) for w, ps in i.items() for p in ps))
def scan(path):
    out = []
    with gzip.open(path, "rb") as f:
        for l in f:
            d = orjson.loads(l); doc = str(d["id"]).rsplit("/", 1)[-1]
            if doc in _d:
                t = text(d); low = t.lower()
                for c in _d[doc]:
                    out.append((doc, c, d.get("publication_date", "")[:4], (d.get("title") or "")[:110], *[k in low for k in (CHECKS[c] + [""] * 3)[:3]]))
    return out
def main():
    urls = ",".join("'http://en.wikipedia.org/wiki/%s'" % c for c in CHECKS)
    p = (ROOT / "data_processed/_check_docs.parquet").as_posix()
    duckdb.connect().execute(f"COPY (SELECT doc, replace(concept,'http://en.wikipedia.org/wiki/','') AS concept FROM '{G}/links.parquet' WHERE concept IN ({urls})) TO '{p}' (FORMAT PARQUET)")
    files = [f for f in Path("D:/Data/openalex/filtered-ai").glob("ai#*.gz") if f.stat().st_size > 100]
    rows = []
    with mp.Pool(32, init, (p,)) as pool:
        for r in pool.imap_unordered(scan, files): rows.extend(r)
    h = pd.DataFrame(rows, columns=["doc", "concept", "year", "title", "t1", "t2", "t3"])
    h.to_parquet(ROOT / "data_processed/early_concept_check.parquet", index=False)
    for c, g in h.groupby("concept"):
        print(c, CHECKS[c]); print(g.groupby("year")[["t1", "t2", "t3"]].agg("mean").round(2).assign(n=g.groupby("year").size()).tail(9).to_string())
    x = h[(h.concept == "Large_language_model") & (h.year.isin(["2019", "2020", "2021"]))]
    print("LLM 2019-21 titles:"); [print(" -", t) for t in x.sample(25, random_state=1).title]
if __name__ == "__main__": main()
