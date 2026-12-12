"""Text sources for paper-concept link validation.

Supplies the text shown to decision models:
  * fetch_papers(doc_ids)            -> title, abstract, OpenAlex concepts/keywords
  * fetch_concept_info(concept_urls) -> readable name, Wikidata QID, English label + description

Design rule: nothing is dropped silently. Every requested id comes back either
found or explicitly listed as missing, and counts are printed.

Inputs are read-only (never written):
  KG_DIR/edges_paper_concept.parquet, KG_DIR/concept_wikidata.csv,
  DOCS_INDEX_GLOB (doc -> source parquet stem), RAW_DIR (gzip JSON-lines OpenAlex).
"""
from __future__ import annotations

import gzip
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from urllib.parse import unquote

PROJECT_DIR = "d:/Users/Inna/Desktop/Emerging Networks/data_processed"
KG_DIR = PROJECT_DIR + "/kg"
EDGES_PATH = KG_DIR + "/edges_paper_concept.parquet"
CONCEPT_WIKIDATA_CSV = KG_DIR + "/concept_wikidata.csv"
DOCS_INDEX_GLOB = PROJECT_DIR + "/evidence/docs/*.parquet"
RAW_DIR = "D:/Data/openalex/filtered-ai"

OPENALEX_PREFIX = "https://openalex.org/"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "emerging-networks-link-validation/0.1 (research script)"

_ID_KEY = b'"id": "https://openalex.org/'
_DOC_RE = re.compile(r"^W\d+$")
_QID_RE = re.compile(r"^Q\d+$")

# Details of the most recent call (missing reasons, data-quality counts), for callers that want them.
LAST_PAPER_REPORT: dict = {}
LAST_CONCEPT_REPORT: dict = {}


# --------------------------------------------------------------------------- papers
def normalize_doc_id(x) -> str | None:
    """'https://openalex.org/W123' or 'W123' -> 'W123'; anything else -> None."""
    if x is None:
        return None
    s = str(x).strip()
    for p in ("https://openalex.org/", "http://openalex.org/", "openalex.org/"):
        if s.startswith(p):
            s = s[len(p):]
    return s if _DOC_RE.match(s) else None


def stem_to_raw_path(stem: str) -> str:
    """'updated_date-2024-02-01_part_000' -> RAW_DIR/'ai#updated_date=2024-02-01#part_000.gz'."""
    name = stem.replace("updated_date-", "updated_date=").replace("_part", "#part")
    return f"{RAW_DIR}/ai#{name}.gz"


def reconstruct_abstract(inv) -> str:
    """Rebuild abstract text from an OpenAlex inverted index (word -> positions), in position order."""
    if not inv:
        return ""
    pairs = [(pos, w) for w, positions in inv.items() for pos in (positions or [])]
    pairs.sort(key=lambda t: t[0])
    return " ".join(w for _, w in pairs)


def abstract_quality(inv) -> dict:
    """Integrity of an inverted index: missing positions (gaps) and positions used by more than one word."""
    if not inv:
        return {"abs_tokens": 0, "abs_gaps": 0, "abs_collisions": 0}
    pos = [p for ps in inv.values() for p in (ps or [])]
    distinct = set(pos)
    span = (max(distinct) - min(distinct) + 1) if distinct else 0
    return {"abs_tokens": len(pos), "abs_gaps": span - len(distinct), "abs_collisions": len(pos) - len(distinct)}


_WS = re.compile(r"\s+")
MAX_ABSTRACT_CHARS = 6000   # shared policy for the reference labellers and models (SPEC §3.1)


def normalize_text(s) -> str:
    return _WS.sub(" ", str(s or "")).strip()


def prepare_input(paper: dict | None, concept: dict, max_abstract_chars: int = MAX_ABSTRACT_CHARS):
    """Frozen judgement input (SPEC §3.1), identical for the reference labellers and models.

    Returns (state, flags). state is None when the link has no input (no title and no abstract): such links
    are never sent to a model and are counted as no_input.
    """
    title = normalize_text(paper.get("title")) if paper else ""
    abstract = normalize_text(paper.get("abstract")) if paper else ""
    truncated = len(abstract) > max_abstract_chars
    if truncated:
        abstract = abstract[:max_abstract_chars].rsplit(" ", 1)[0] + " [...]"
    flags = {"has_title": bool(title), "has_abstract": bool(abstract), "abstract_truncated": truncated,
             "paper_found": paper is not None, "no_input": not title and not abstract,
             "has_description": bool(concept.get("description_en")), "has_qid": bool(concept.get("qid"))}
    if flags["no_input"]:
        return None, flags
    state = {
        "paper_title": title or "(no title)",
        "paper_abstract": abstract or "(no abstract)",
        "concept": concept["name"],
        "concept_label": concept.get("label_en") or "",
        "concept_aliases": "; ".join(concept.get("aliases") or []),
        "concept_description": concept.get("description_en") or "",
        "concept_wikipedia_url": concept["wikipedia_url"],
    }
    return state, flags


def _qid_from_url(u):
    if not u:
        return None
    q = str(u).rstrip("/").rsplit("/", 1)[-1]
    return q if _QID_RE.match(q) else None


def _paper_record(r: dict) -> dict:
    title = r.get("title")
    inv = r.get("abstract_inverted_index")
    abstract = reconstruct_abstract(inv)
    quality = abstract_quality(inv)
    concepts = [
        (c.get("display_name"), _qid_from_url(c.get("wikidata")), c.get("score"))
        for c in (r.get("concepts") or [])
    ]
    keywords = [(k.get("display_name"), k.get("score")) for k in (r.get("keywords") or [])]
    return {
        "title": title if title is not None else "",
        "has_title": bool(title and str(title).strip()),
        "abstract": abstract,
        "has_abstract": bool(abstract.strip()),
        "publication_date": r.get("publication_date"),
        "openalex_concepts": concepts,
        "keywords": keywords,
        **quality,
    }


def _scan_file(args):
    """Worker: read one raw gzip file once, return records for the wanted ids."""
    path, wanted = args
    wanted = set(wanted)
    t0 = time.time()
    found, dups = {}, []
    n_lines = n_fallback = n_id_mismatch = 0
    plen = len(_ID_KEY)
    with gzip.open(path, "rb") as fh:
        for line in fh:
            n_lines += 1
            head = line[:80]
            i = head.find(_ID_KEY)
            j = head.find(b'"', i + plen) if i >= 0 else -1
            if i >= 0 and j >= 0:
                wid = head[i + plen:j].decode("ascii", "replace")
                if wid not in wanted:
                    continue
                rec = json.loads(line)
                if normalize_doc_id(rec.get("id")) != wid:  # prefilter sanity check
                    n_id_mismatch += 1
                    wid = normalize_doc_id(rec.get("id"))
                    if wid not in wanted:
                        continue
            else:  # id not where expected: parse the full line
                n_fallback += 1
                rec = json.loads(line)
                wid = normalize_doc_id(rec.get("id"))
                if wid not in wanted:
                    continue
            if wid in found:
                dups.append(wid)  # keep the first occurrence, but report
                continue
            found[wid] = _paper_record(rec)
    return {
        "path": path, "found": found, "dups": dups, "n_lines": n_lines,
        "n_fallback": n_fallback, "n_id_mismatch": n_id_mismatch,
        "seconds": time.time() - t0, "bytes": os.path.getsize(path),
    }


def _lookup_source_files(docs: list[str]):
    """doc -> (raw path, index has_abstract) via the evidence/docs parquet index."""
    import duckdb
    import pandas as pd

    con = duckdb.connect()
    con.register("req", pd.DataFrame({"doc": docs}))
    rows = con.execute(
        f"""select d.doc, d.filename, d.has_abstract
            from read_parquet('{DOCS_INDEX_GLOB}', filename=true) d
            join req using (doc)"""
    ).fetchall()
    con.close()
    out, multi = {}, []
    for doc, fname, has_abs in rows:
        stem = os.path.basename(fname)[: -len(".parquet")]
        if doc in out:
            multi.append(doc)
            continue
        out[doc] = (stem_to_raw_path(stem), has_abs)
    return out, multi


def fetch_papers(doc_ids, workers: int = 12):
    """Fetch title/abstract/concepts/keywords for OpenAlex works.

    Returns (found, missing):
      found   = {doc: {title, abstract, has_abstract, has_title, publication_date,
                       openalex_concepts: [(display_name, qid, score)], keywords: [(display_name, score)]}}
      missing = list of requested ids (as given, deduplicated, request order) not found.
    Missing reasons and data-quality counts are printed and stored in LAST_PAPER_REPORT.
    """
    global LAST_PAPER_REPORT
    t0 = time.time()
    raw_ids = list(doc_ids)
    seen, order, invalid = set(), [], []
    orig_of = {}
    for x in raw_ids:
        d = normalize_doc_id(x)
        if d is None:
            invalid.append(x)
            continue
        if d not in seen:
            seen.add(d)
            order.append(d)
            orig_of[d] = x
    n_dup_input = len(raw_ids) - len(invalid) - len(order)

    src, multi_index = _lookup_source_files(order)
    reasons = {}
    for x in invalid:
        reasons[x] = "invalid_id"
    by_file = {}
    for d in order:
        if d not in src:
            reasons[d] = "not_in_docs_index"
            continue
        path = src[d][0]
        if not os.path.exists(path):
            reasons[d] = "raw_file_not_found"
            continue
        by_file.setdefault(path, []).append(d)

    # largest files first for load balance
    tasks = sorted(by_file.items(), key=lambda kv: -os.path.getsize(kv[0]))
    results = []
    if tasks:
        nproc = max(1, min(workers, len(tasks)))
        if nproc == 1:
            results = [_scan_file(t) for t in tasks]
        else:
            with Pool(nproc) as pool:
                results = list(pool.imap_unordered(_scan_file, tasks, chunksize=1))

    found, dups = {}, []
    n_lines = n_fallback = n_mismatch = bytes_read = 0
    cpu_seconds = 0.0
    for res in results:
        dups += res["dups"]
        n_lines += res["n_lines"]
        n_fallback += res["n_fallback"]
        n_mismatch += res["n_id_mismatch"]
        bytes_read += res["bytes"]
        cpu_seconds += res["seconds"]
        for d, rec in res["found"].items():
            if d in found:
                dups.append(d)
            else:
                found[d] = rec
    for d, ds in by_file.items():
        for x in ds:
            if x not in found:
                reasons[x] = "not_in_mapped_raw_file"

    missing = [orig_of.get(d, d) for d in order if d not in found] + invalid
    assert len(found) + len(missing) == len(order) + len(invalid), "accounting error"

    # data-quality checks
    n_null_title = sum(not r["has_title"] for r in found.values())
    n_no_abs = sum(not r["has_abstract"] for r in found.values())
    abs_disagree = [d for d, r in found.items() if src[d][1] is not None and bool(src[d][1]) != r["has_abstract"]]
    elapsed = time.time() - t0

    reason_counts = {}
    for r in reasons.values():
        reason_counts[r] = reason_counts.get(r, 0) + 1
    LAST_PAPER_REPORT = {
        "requested": len(raw_ids), "unique_valid": len(order), "duplicate_inputs": n_dup_input,
        "found": len(found), "missing": len(missing), "missing_reasons": reasons,
        "missing_reason_counts": reason_counts, "files_read": len(results), "bytes_read": bytes_read,
        "lines_scanned": n_lines, "prefilter_fallbacks": n_fallback, "prefilter_id_mismatches": n_mismatch,
        "duplicate_records_in_raw": sorted(set(dups)), "multiple_index_entries": sorted(set(multi_index)),
        "null_title": n_null_title, "no_abstract": n_no_abs,
        "has_abstract_disagrees_with_index": abs_disagree,
        "elapsed_s": elapsed, "worker_seconds": cpu_seconds,
    }
    print(f"[fetch_papers] requested={len(raw_ids)} unique={len(order)} dup_inputs={n_dup_input} "
          f"invalid={len(invalid)} found={len(found)} missing={len(missing)} files_read={len(results)} "
          f"({bytes_read / 1e6:.0f} MB, {n_lines} lines) elapsed={elapsed:.1f}s")
    if reason_counts:
        print(f"[fetch_papers] missing reasons: {reason_counts}")
    print(f"[fetch_papers] found with empty title={n_null_title}, without abstract={n_no_abs}, "
          f"has_abstract disagrees with docs index={len(abs_disagree)}, "
          f"prefilter fallbacks={n_fallback}, id mismatches={n_mismatch}, "
          f"duplicate raw records={len(set(dups))}, multiple index entries={len(set(multi_index))}")
    return found, missing


# --------------------------------------------------------------------------- concepts
def concept_name_from_url(url: str) -> str:
    """http://en.wikipedia.org/wiki/Self-driving_car -> 'Self-driving car' (percent-decoded)."""
    title = str(url).split("/wiki/", 1)[-1]
    return unquote(title).replace("_", " ").strip()


def _wiki_lang(url: str) -> str:
    m = re.match(r"^https?://([a-z\-]+)\.wikipedia\.org/", str(url))
    return m.group(1) if m else "?"


def _load_cache(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_cache(path, cache):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, ensure_ascii=False, indent=0, sort_keys=True)
    os.replace(tmp, path)


class _Retryable(Exception):
    def __init__(self, msg, wait):
        super().__init__(msg)
        self.wait = wait


def _http_get_json(params, max_retries=6, timeout=60):
    """GET the Wikidata API with retry + exponential backoff on 429/5xx/maxlag/network errors.
    Raises (never returns partial data) when retries are exhausted or on a non-retryable error."""
    import requests

    delay = 2.0
    for attempt in range(max_retries + 1):
        try:
            try:
                r = requests.get(WIKIDATA_API, params=params, headers={"User-Agent": USER_AGENT},
                                 timeout=timeout)
            except (requests.ConnectionError, requests.Timeout) as e:
                raise _Retryable(f"network error {type(e).__name__}", delay)
            if r.status_code == 429 or r.status_code >= 500:
                ra = r.headers.get("Retry-After", "")
                raise _Retryable(f"HTTP {r.status_code}", float(ra) if ra.isdigit() else delay)
            r.raise_for_status()  # other 4xx: not retryable
            data = r.json()
            if "error" in data:
                if data["error"].get("code") == "maxlag":
                    raise _Retryable("maxlag", delay)
                raise RuntimeError(f"Wikidata API error: {data['error']}")
            return data
        except _Retryable as e:
            if attempt == max_retries:
                raise RuntimeError(f"Wikidata request failed after {max_retries} retries: {e}") from e
            print(f"[wikidata] {e}; retry {attempt + 1}/{max_retries} in {e.wait:.0f}s", file=sys.stderr)
            time.sleep(e.wait)
            delay *= 2


def _fetch_wikidata(qids, cache, cache_path, batch=50, pause=1.0):
    """Fill cache[qid] = {label_en, description_en, aliases, status} for every qid. status: ok|missing|redirect:Qx.
    Entries cached before aliases were added are fetched again."""
    todo = [q for q in qids if q not in cache or "aliases" not in cache[q]]
    n_req = 0
    for k in range(0, len(todo), batch):
        chunk = todo[k:k + batch]
        if n_req:
            time.sleep(pause)
        data = _http_get_json({
            "action": "wbgetentities", "ids": "|".join(chunk), "props": "labels|descriptions|aliases",
            "languages": "en", "format": "json", "maxlag": "5",
        })
        n_req += 1
        ents = data.get("entities", {})
        by_from = {e["redirects"]["from"]: e for e in ents.values() if isinstance(e.get("redirects"), dict)}
        for q in chunk:
            e = ents.get(q) or by_from.get(q)
            if e is None:
                raise RuntimeError(f"Wikidata response did not include requested id {q}")
            if "missing" in e:
                cache[q] = {"label_en": "", "description_en": "", "aliases": [], "status": "missing"}
                continue
            status = "ok"
            if e.get("id") and e["id"] != q:
                status = f"redirect:{e['id']}"
            cache[q] = {
                "label_en": (e.get("labels", {}).get("en") or {}).get("value", ""),
                "description_en": (e.get("descriptions", {}).get("en") or {}).get("value", ""),
                "aliases": [a.get("value", "") for a in (e.get("aliases", {}).get("en") or []) if a.get("value")][:15],
                "status": status,
            }
        _save_cache(cache_path, cache)
    return n_req


def fetch_concept_info(concept_urls, cache_path):
    """Describe Wikipedia concepts.

    Returns (info, missing):
      info    = {concept_url: {name, qid, label_en, description_en, wikipedia_url}} for EVERY requested url
      missing = concept urls with neither a QID nor an English description.
    Wikidata results are cached in cache_path (JSON); cached QIDs cause no network calls.
    """
    global LAST_CONCEPT_REPORT
    import pandas as pd

    concept_urls = list(concept_urls)
    n_requested = len(concept_urls)
    urls, seen = [], set()
    for u in concept_urls:
        if u not in seen:
            seen.add(u)
            urls.append(u)
    cw = pd.read_csv(CONCEPT_WIKIDATA_CSV, dtype=str, keep_default_na=False)
    if cw["concept"].duplicated().any():
        raise ValueError("concept_wikidata.csv has duplicate concept rows")
    qid_of = dict(zip(cw["concept"], cw["wikidata"]))

    not_in_csv = [u for u in urls if u not in qid_of]
    qids = {}
    for u in urls:
        q = (qid_of.get(u) or "").strip()
        qids[u] = q if _QID_RE.match(q) else None

    cache = _load_cache(cache_path)
    needed = sorted({q for q in qids.values() if q})
    n_cached = sum(q in cache for q in needed)
    n_req = _fetch_wikidata(needed, cache, cache_path)

    info = {}
    for u in urls:
        q = qids[u]
        c = cache.get(q, {}) if q else {}
        url = str(u)
        info[u] = {
            "name": concept_name_from_url(url),
            "qid": q,
            "label_en": c.get("label_en", ""),
            "description_en": c.get("description_en", ""),
            "aliases": c.get("aliases", []),
            "wikipedia_url": re.sub(r"^http://", "https://", url),
        }
    missing = [u for u in urls if not info[u]["qid"] and not info[u]["description_en"]]
    assert len(info) == len(urls)

    no_qid = [u for u in urls if not qids[u]]
    no_desc = [u for u in urls if not info[u]["description_en"]]
    no_desc_nonen = [u for u in no_desc if _wiki_lang(u) != "en"]
    wd_missing = [u for u in urls if qids[u] and cache.get(qids[u], {}).get("status") == "missing"]
    redirects = [u for u in urls if qids[u] and cache.get(qids[u], {}).get("status", "").startswith("redirect")]
    non_en = [u for u in urls if _wiki_lang(u) != "en"]
    LAST_CONCEPT_REPORT = {
        "requested": n_requested, "unique": len(urls), "not_in_csv": not_in_csv, "no_qid": no_qid, "no_description": no_desc,
        "no_description_non_english": no_desc_nonen, "wikidata_missing_entity": wd_missing,
        "wikidata_redirects": redirects, "non_english_urls": non_en, "missing": missing,
        "qids_needed": len(needed), "qids_from_cache": n_cached, "api_requests": n_req,
    }
    print(f"[fetch_concept_info] requested={n_requested} unique concepts={len(urls)} with_qid={len(urls) - len(no_qid)} "
          f"no_qid={len(no_qid)} (not in csv={len(not_in_csv)}) non_english_urls={len(non_en)}")
    print(f"[fetch_concept_info] qids needed={len(needed)} from cache={n_cached} api requests={n_req}; "
          f"empty description={len(no_desc)} (non-English urls among them={len(no_desc_nonen)}), "
          f"wikidata missing entity={len(wd_missing)}, redirects={len(redirects)}; "
          f"missing (no qid and no description)={len(missing)}")
    return info, missing


# --------------------------------------------------------------------------- self-test
SELF_TEST_LINKS = [
    ("W4402385942", "Large_language_model", "Evaluating the Impact of Advanced LLM Techniques"),
    ("W2071158909", "Markov_chain", "Sequential process convolution Gaussian process"),
    ("W1935984657", "Markov_chain", "Transformation of Markov Random Fields"),
    ("W2689886837", "Markov_chain", "Specifying Non-Markovian Rewards"),
    ("W4312896039", "Self-driving_car", "Efficient 2D LIDAR-Based Map Updating"),
]


def _self_test():
    import duckdb
    import numpy as np

    here = os.path.dirname(os.path.abspath(__file__))
    cache_path = os.path.join(here, "cache", "wikidata_cache.json")
    links = [(d, "http://en.wikipedia.org/wiki/" + c, t) for d, c, t in SELF_TEST_LINKS]

    print("=== 1. links exist in edges_paper_concept.parquet")
    con = duckdb.connect()
    for d, c, _ in links:
        n = con.execute(f"select count(*) from read_parquet('{EDGES_PATH}') where doc=? and concept=?",
                        [d, c]).fetchone()[0]
        print(f"  {d}  {c}  rows={n}")
        assert n >= 1, f"link not in graph: {d} {c}"

    print("=== 2. fetch the five papers and concepts")
    # mix of prefixed / unprefixed ids to exercise normalisation
    req = [OPENALEX_PREFIX + d if i % 2 else d for i, (d, _, _) in enumerate(links)]
    papers, pmiss = fetch_papers(req, workers=5)
    assert not pmiss, f"missing papers: {pmiss}"
    concepts, cmiss = fetch_concept_info([c for _, c, _ in links], cache_path)
    assert not cmiss, f"missing concepts: {cmiss}"
    for d, c, expect in links:
        p, ci = papers[d], concepts[c]
        assert p["title"].startswith(expect), (d, p["title"])
        assert ci["qid"] and ci["description_en"], (c, ci)
        print(f"\n  {d} ({p['publication_date']})  title: {p['title']}")
        print(f"    abstract ({len(p['abstract'].split())} words): {p['abstract'][:200]}...")
        print(f"    openalex concepts: {[x[0] for x in p['openalex_concepts'][:6]]}")
        print(f"    keywords: {[k[0] for k in p['keywords'][:5]]}")
        print(f"    concept: {ci['name']} [{ci['qid']}] label_en={ci['label_en']!r}")
        print(f"      description: {ci['description_en']}")
    print("\n  second concept call (must be served from cache, 0 api requests):")
    fetch_concept_info([c for _, c, _ in links], cache_path)
    assert LAST_CONCEPT_REPORT["api_requests"] == 0

    print("\n=== 3. scale check: 300 random docs from the graph (seed 20261201)")
    docs = [r[0] for r in con.execute(
        f"select distinct doc from read_parquet('{EDGES_PATH}') order by doc").fetchall()]
    rng = np.random.default_rng(20261201)
    sample = [docs[i] for i in rng.choice(len(docs), size=300, replace=False)]
    t0 = time.time()
    found, missing = fetch_papers(sample, workers=12)
    el = time.time() - t0
    rep = LAST_PAPER_REPORT
    print(f"  300 docs: found={len(found)} missing={len(missing)} elapsed={el:.1f}s "
          f"files_read={rep['files_read']} MB_read={rep['bytes_read'] / 1e6:.0f}")
    if missing:
        print(f"  missing ids: {missing}")
    # full-pass estimate: all raw files referenced by the docs index, scaled by bytes
    stems = sorted({os.path.basename(r[0])[: -len(".parquet")] for r in con.execute(
        f"select distinct filename from read_parquet('{DOCS_INDEX_GLOB}', filename=true)").fetchall()})
    total_bytes = sum(os.path.getsize(stem_to_raw_path(s)) for s in stems)
    mb_per_worker_s = rep["bytes_read"] / 1e6 / max(rep["worker_seconds"], 1e-9)
    est = total_bytes / 1e6 / mb_per_worker_s / 12
    print(f"  throughput {mb_per_worker_s:.1f} MB/s per worker; full pass over {len(stems)} indexed raw files "
          f"({total_bytes / 1e9:.1f} GB) estimated at ~{est / 60:.1f} min with 12 workers "
          f"(ideal load balance; measured run read {rep['bytes_read'] / total_bytes:.0%} of the bytes "
          f"in {el:.0f}s wall)")
    assert len(found) + len(missing) == 300
    print("\nSELF-TEST PASSED")


if __name__ == "__main__":
    _self_test()
