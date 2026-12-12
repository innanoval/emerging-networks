"""Look up the Wikidata item of every concept in the knowledge graph (Wikipedia API, pageprops.wikibase_item).

Titles are resolved through redirects and normalisation, 50 per request, per Wikipedia language.
Writes data_processed/kg/concept_wikidata.csv (concept, wikidata, resolved_title); reruns only fetch missing concepts.
"""
import time
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data_processed/kg/concept_wikidata.csv"
UA = {"User-Agent": "emerging-ai-kg/1.0 (research dataset build script)"}


def lookup(lang, titles):
    """Map each requested title to (QID, resolved title); missing pages get empty strings."""
    r = requests.get(f"https://{lang}.wikipedia.org/w/api.php", headers=UA, timeout=60, params={
        "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
        "prop": "pageprops", "ppprop": "wikibase_item", "titles": "|".join(titles)})
    r.raise_for_status()
    q = r.json()["query"]
    step = {}
    for k in ("normalized", "redirects"):
        for e in q.get(k, []):
            step[e["from"]] = e["to"]
    pages = {p["title"]: p.get("pageprops", {}).get("wikibase_item", "") for p in q.get("pages", [])}
    out = {}
    for t in titles:
        u, seen = t, set()
        while u in step and u not in seen:
            seen.add(u)
            u = step[u]
        out[t] = (pages.get(u, ""), u)
    return out


def main():
    nodes = pd.read_parquet(ROOT / "data_processed/kg/nodes_concepts.parquet", columns=["concept"])
    done = pd.read_csv(OUT, keep_default_na=False) if OUT.exists() else pd.DataFrame(columns=["concept", "wikidata", "resolved_title"])
    todo = nodes[~nodes.concept.isin(done.concept)].copy()
    todo["lang"] = todo.concept.str.extract(r"^https?://([a-z\-]+)\.wikipedia\.org/wiki/")[0]
    todo["title"] = [unquote(u.split("/wiki/", 1)[1]).replace("_", " ") for u in todo.concept]
    rows = []
    for lang, g in todo.groupby("lang"):
        for i in range(0, len(g), 50):
            part = g.iloc[i:i + 50]
            for attempt in range(5):
                try:
                    res = lookup(lang, list(part.title))
                    break
                except Exception as e:  # rate limit or network hiccup
                    print("retry", lang, i, e)
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError(f"lookup failed for {lang} batch {i}")
            rows += [(c, *res[t]) for c, t in zip(part.concept, part.title)]
            if i % 2000 == 0:
                print(lang, i, len(g), flush=True)
            time.sleep(0.2)
    out = pd.concat([done, pd.DataFrame(rows, columns=["concept", "wikidata", "resolved_title"])])
    out.to_csv(OUT, index=False)
    print(f"{len(out)} concepts, {(out.wikidata != '').sum()} with a Wikidata item")


if __name__ == "__main__":
    main()
