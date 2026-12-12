# textsource.py — text for paper–concept link validation

Supplies the text shown to decision models when judging whether a knowledge-graph link
(OpenAlex paper → Wikipedia concept) is correct. Nothing is dropped silently: every requested
id comes back either found or in an explicit `missing` list, and counts are printed.

## Functions

```python
fetch_papers(doc_ids, workers=12) -> (found: dict, missing: list)
```
`found[doc] = {title, abstract, has_abstract, has_title, publication_date,
openalex_concepts: [(display_name, wikidata_qid, score)], keywords: [(display_name, score)]}`.
Ids are accepted with or without `https://openalex.org/`; keys are returned without it.
The abstract is rebuilt from `abstract_inverted_index` in position order, joined by single spaces
(an empty string when the index is null; `has_abstract=False`). The title is the raw OpenAlex
string: it can contain line breaks, and an empty string means the record had no title (`has_title=False`).
Missing reasons (`invalid_id`, `not_in_docs_index`, `raw_file_not_found`, `not_in_mapped_raw_file`)
and data-quality counts are printed and kept in `textsource.LAST_PAPER_REPORT`.

```python
fetch_concept_info(concept_urls, cache_path) -> (info: dict, missing: list)
```
`info[url] = {name, qid, label_en, description_en, wikipedia_url}` for **every** requested url.
`name` is the URL title, percent-decoded with underscores turned into spaces. For non-English
Wikipedia URLs it stays in the original language; `label_en` is the English Wikidata label.
`missing` lists concepts that have neither a QID nor an English description. An empty
description is allowed but is counted. Details are in `textsource.LAST_CONCEPT_REPORT`.
Wikidata is queried with `wbgetentities` (50 ids per request, 1 s pause between requests, retry
with exponential backoff on 429, 5xx, maxlag and network errors, and a generic User-Agent).
Results, including "missing entity" answers, are cached in the JSON file at `cache_path`, so a rerun
makes no requests for ids it has already seen.

## Inputs (read-only)
- `.../Emerging Networks/data_processed/kg/edges_paper_concept.parquet` — graph links (self-test only).
- `.../Emerging Networks/data_processed/evidence/docs/*.parquet` — maps each doc to its source file.
  The stem `updated_date-YYYY-MM-DD_part_NNN` maps to the raw file `ai#updated_date=YYYY-MM-DD#part_NNN.gz`.
- `D:/Data/openalex/filtered-ai/*.gz` — raw OpenAlex JSON lines. Each needed file is read once,
  in parallel. Lines are prefiltered by parsing the exact `"id": "https://openalex.org/W..."`
  in the first 80 bytes; when that pattern is absent the code parses the full line instead.
- `.../Emerging Networks/data_processed/kg/concept_wikidata.csv` — concept URL → QID.

## Running
```
cd link_validation/code
python textsource.py
```
The self-test checks that 5 known links exist in the graph and fetches those papers and concepts
(asserting titles and descriptions). It confirms that a second concept call makes no API
requests. It then fetches 300 random graph docs (seed 20261201) and estimates the time for a full
pass over the raw files. Output from the last run is in `selftest_output.txt`. The Wikidata
cache is at `cache/wikidata_cache.json`.

**Windows note:** `fetch_papers` uses `multiprocessing` (spawn). Call it from a script file under
`if __name__ == "__main__":`. It cannot run from stdin (`python - <<EOF`), where the workers fail to start.

Performance (48-core server, 12 workers): 300 random docs take about 16 s and touch 213 of the
693 indexed files (5.1 GB of 11.7 GB). A request that touches every file is about one full
pass, roughly 40 s to 1 min.
