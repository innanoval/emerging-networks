"""Exclude Large language model links in papers that mention neither the phrase nor the term LLM.

Its pre-2023 links are mostly wrong (1-4% of 2016-2021 papers contain the phrase), which is a shift in
meaning over time, not the title-wording effect seen for other concepts. Uses 09's per-paper check.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
h = pd.read_parquet(ROOT / "data_processed/early_concept_check.parquet")
llm = h[h.concept == "Large_language_model"]
ex = llm[~(llm.t1 | llm.t2)][["doc"]].drop_duplicates()
ex["concept"] = "http://en.wikipedia.org/wiki/Large_language_model"
ex.to_parquet(ROOT / "data_processed/concept_doc_exclusions.parquet", index=False)
print("Large language model links", len(llm), "excluded", len(ex))
print(llm.assign(kept=llm.t1 | llm.t2).groupby("year").kept.agg(["size", "sum"]).tail(8).to_string())
