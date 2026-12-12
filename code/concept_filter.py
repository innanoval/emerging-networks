"""Concept canonicalization and the concept exclusion switch (C5), shared by 07 and 08.

Canonical concept IRI
    A link's concept is canonical after two steps, in this order:
    1. case resolution against the published vocabulary (what 07 does for remap targets): the plain
       Wikipedia IRI of a target title if it is in the vocabulary, else the vocabulary IRI that matches
       it case-insensitively, else the plain IRI (``canonical_target``, ``resolve_case``);
    2. the fixed alias table ``ALIASES`` (what 08 does in SQL with LIME/LIME_LOW: both spellings of
       "Local interpretable model-agnostic explanations" are remap targets outside the vocabulary, so
       case resolution cannot merge them). ``apply_alias`` and ``alias_sql`` apply it in Python and SQL.
    Annotation concepts are vocabulary IRIs already, so both steps leave them unchanged.
    Note: 07 has applied only step 1 so far, which keeps the two LIME spellings as two identical series
    in results/rq1; 08 applies step 2 as well. 07 still applies only step 1, so its default output stays as
    published.

Exclusion switch
    ``EXCLUDE_CONCEPTS=<csv>`` names a CSV with a ``concept`` column of full canonical IRIs (other columns,
    such as ``name``, are ignored). It is independent of ``CORPUS``. When unset or empty, nothing is
    excluded. A relative path is resolved against the repository root (the parent of ``code/``). The list
    applies to the final canonical concept of every link, after the union of the annotation and remap
    branches, so remapped links are filtered too.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WIKI = "http://en.wikipedia.org/wiki/"
ENV = "EXCLUDE_CONCEPTS"
LIME = WIKI + "Local_Interpretable_Model-agnostic_Explanations"
LIME_LOW = WIKI + "Local_interpretable_model-agnostic_explanations"
# Non-canonical IRI -> canonical IRI, for merges that case resolution against the vocabulary cannot do.
ALIASES = {LIME_LOW: LIME}


def title_to_url(title):
    """Plain Wikipedia IRI of a page title (spaces become underscores, nothing else changes)."""
    return WIKI + title.replace(" ", "_")


def case_index(vocab):
    """Lower-cased IRI -> vocabulary IRI. Where two vocabulary IRIs differ only in case, the later one
    wins (07's historical behaviour); such IRIs never need resolving because each is itself in the
    vocabulary."""
    return {u.lower(): u for u in vocab}


def resolve_case(url, vocab, index):
    """07's case resolution: ``url`` if it is in ``vocab`` (a set), else the vocabulary IRI matching it
    case-insensitively via ``index`` (from ``case_index``), else ``url`` unchanged."""
    if url in vocab:
        return url
    return index.get(url.lower(), url)


def canonical_target(title, vocab, index):
    """Case-resolved IRI of a remap target title (step 1 only; equals 07's former ``target_url``)."""
    return resolve_case(title_to_url(title), vocab, index)


def apply_alias(url):
    """Step 2: map a known non-canonical IRI to its canonical form (``ALIASES``)."""
    return ALIASES.get(url, url)


def canonical_concept(url, vocab, index):
    """Both steps: case resolution, then aliases."""
    return apply_alias(resolve_case(url, vocab, index))


def alias_sql(column="concept"):
    """SQL expression applying ``ALIASES`` to ``column``; for ALIASES = {LIME_LOW: LIME} it is exactly
    08's ``CASE WHEN concept = '<LIME_LOW>' THEN '<LIME>' ELSE concept END``."""
    if not ALIASES:
        return column
    whens = " ".join(f"WHEN {column} = '{_sql_str(k)}' THEN '{_sql_str(v)}'" for k, v in ALIASES.items())
    return f"CASE {whens} ELSE {column} END"


def _sql_str(s):
    return s.replace("'", "''")


def exclusion_path():
    """Resolved path of the exclusion CSV, or None when ``EXCLUDE_CONCEPTS`` is unset or empty."""
    raw = os.environ.get(ENV, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


def excluded_concepts():
    """Set of full concept IRIs to exclude, from the CSV at ``EXCLUDE_CONCEPTS`` (column ``concept``).

    Returns an empty set when the variable is unset. Raises if the file is missing, has no ``concept``
    column, has no rows, has blank, non-Wikipedia or duplicate IRIs, or lists an IRI that is not in its
    canonical form (an ``ALIASES`` key). Membership in the concept universe is checked by the caller,
    which knows the universe, with ``check_known``."""
    path = exclusion_path()
    if path is None:
        return set()
    if not path.is_file():
        raise FileNotFoundError(f"{ENV}={os.environ[ENV]!r}: file not found ({path})")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "concept" not in df.columns:
        raise ValueError(f"{path}: no 'concept' column (columns: {list(df.columns)})")
    c = df["concept"]
    if c.empty:
        raise ValueError(f"{path}: lists no concepts; unset {ENV} to exclude nothing")
    bad = sorted(set(c[(c.str.strip() != c) | (c == "") | ~c.str.startswith(WIKI)]))
    if bad:
        raise ValueError(f"{path}: blank, padded or non-Wikipedia concept IRIs: {bad}")
    dups = sorted(set(c[c.duplicated()]))
    if dups:
        raise ValueError(f"{path}: duplicate concepts: {dups}")
    alias = sorted(set(c) & set(ALIASES))
    if alias:
        raise ValueError(f"{path}: non-canonical IRIs {alias}; use {[ALIASES[a] for a in alias]}")
    return set(c)


def check_known(excluded, universe, where):
    """Raise unless every excluded IRI is a concept of ``universe`` (the canonical concepts ``where`` can
    link to). An unknown IRI is a typo or a non-canonical spelling, and excluding it would do nothing."""
    unknown = sorted(set(excluded) - set(universe))
    if unknown:
        raise ValueError(f"{ENV}: {len(unknown)} concepts are not in the {where} concept universe: {unknown}")


def check_absent(excluded, concepts, where):
    """Raise if any excluded IRI is among ``concepts`` (e.g. the concepts of an output table)."""
    left = sorted(set(excluded) & set(concepts))
    if left:
        raise AssertionError(f"{ENV}: excluded concepts still present in {where}: {left}")
