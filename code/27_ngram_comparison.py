"""RQ1 comparison: concept-level bursts against n-gram bursts from the n-gram paper's data, in the Artificial
Intelligence subfield (1702), 2010Q1-2024Q4.

N-gram series: data/ts-mindf1000/*-perSubfield.txt (all OpenAlex, n = 1..5, minimum DF 1000), rows for subfield
1702. Concept series: data_processed/graph/concept_subfield_quarter (primary subfield 1702, cleaned corpus).
Both are scored with the same code as RQ1 (01_first_pass_bursts.py): MACD 24/48/12 and Kleinberg s = 5.7 and 2,
with the scope's own sum of series as the Kleinberg baseline (per n for n-grams), bursts starting in 2010 dropped.

Matching: an AI concept is linked to the n-grams that spell its Wikipedia title (lower case, text in parentheses
and punctuation removed), singular and plural series summed. No acronyms or synonyms are added, so the match is
conservative. Outputs results/rq1_ngram/: matched pairs with scores and onsets, the top n-gram and concept lists
with categories, and summary.json.
"""
import importlib.util
import json
import re
import urllib.parse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
NG = ROOT / "data/ts-mindf1000"
OUT = ROOT / "results/rq1_ngram"
SUB = "https://openalex.org/subfields/1702"
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
TOP = 50
# Manual coding of the top n-grams by Kleinberg s = 5.7 in subfield 1702 (one entry per n-gram in the list this
# script produces): AI term (with the concept it names, acronyms and fragments included), writing style, or
# metadata/markup/non-English noise. Anything not listed is coded "other".
CODES = {
    "Large language model": ["llms", "large language", "large language models", "language models", "llm", "models llms", "large language models llms",
                             "language models llms", "large language model", "llm based"],
    "Artificial intelligence": ["ai"], "ChatGPT": ["chatgpt"], "Generative pre-trained transformer": ["gpt"],
    "Prompt engineering": ["prompt", "prompts", "prompting"], "Generative artificial intelligence": ["generative ai"],
    "Retrieval-augmented generation": ["rag", "retrieval augmented", "augmented generation"], "Llama (language model)": ["llama"],
    "Diffusion model": ["diffusion"],
    "_style": ["enhancing", "advancements", "offering", "enhances", "leveraging", "insights", "underscores", "pivotal", "valuable insights",
               "highlighting", "intricate", "delves", "capabilities", "advancing"],
    "_noise": ["obat", "aborsi", "full text", "tex", "wiley", "google scholar", "papers author", "scholar", "mml:math xmlns:mml http www w3",
               "tex xmlns:mml", "title abstract title", "title", "abstract title"],
    "_other": ["covid"],
}
CODE_OF = {g: k for k, gs in CODES.items() for g in gs}
spec = importlib.util.spec_from_file_location("first_pass", ROOT / "code/01_first_pass_bursts.py")
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)
name = lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " ")


def norm(text):
    text = re.sub(r"\(.*?\)", " ", text.lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def variants(title):
    base = norm(title)
    if not base:
        return []
    toks = base.split()
    last = toks[-1]
    plural = last[:-1] + "ies" if last.endswith("y") and len(last) > 2 and last[-2] not in "aeiou" else last + ("es" if last.endswith(("s", "x", "ch", "sh")) else "s")
    return list(dict.fromkeys([base, " ".join(toks[:-1] + [plural])]))


def load_ngrams():
    rows, names, ns = [], [], []
    for n in range(1, 6):
        with open(NG / f"openAlex-timeSeries-{n}grams-perSubfield.txt", encoding="utf8", errors="replace") as f:
            f.readline()
            header = f.readline().rstrip("\n").split("\t")
            cols = [header.index(q) for q in QUARTERS]
            for line in f:
                r = line.rstrip("\n").split("\t")
                if len(r) > 3 and r[3] == SUB:
                    names.append(r[2])
                    ns.append(n)
                    rows.append([int(r[c] or 0) for c in cols])
    return pd.DataFrame(np.array(rows, float), columns=QUARTERS, index=pd.Index(names, name="ngram")), np.array(ns)


def scores(P, D):
    """MACD 24/48/12 score and emerging Kleinberg scores and onsets, one dict per row."""
    hist, contrib = fp.macd(P, fp.MACD_SPANS["paper"])
    macd = np.where(hist > 0, contrib, 0).sum(axis=1)
    out = []
    for i in range(len(P)):
        r = {"macd": float(macd[i])}
        for s, tag in ((5.7, "kl57"), (2.0, "kl2")):
            b = [x for x in fp.kleinberg(np.round(P[i]), D[i], s) if x[0] >= 4]
            r[tag] = float(sum(x[2] for x in b))
            r[tag + "_onset"] = QUARTERS[b[0][0]] if b else ""
        out.append(r)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ng, ns = load_ngrams()
    print("n-gram rows in subfield 1702:", len(ng), {n: int((ns == n).sum()) for n in range(1, 6)}, flush=True)
    d_n = {n: ng[ns == n].sum().to_numpy() for n in range(1, 6)}

    lab = pd.read_csv(ROOT / "results/rq1/concept_bursts_vetted.csv", usecols=["url", "ai_agreed"], keep_default_na=False)
    ai = sorted(lab[lab.ai_agreed.astype(str) == "True"].url)
    vetted = set(lab.url)
    con = duckdb.connect()
    cs = con.execute(f"SELECT concept, quarter, n FROM '{(ROOT / 'data_processed/graph/concept_subfield_quarter.parquet').as_posix()}' WHERE subfield = '1702'").fetchdf()
    C = cs.pivot_table(index="concept", columns="quarter", values="n", aggfunc="sum", fill_value=0).reindex(columns=QUARTERS, fill_value=0)
    d_c = C.sum().to_numpy()
    C = C[C.index.isin(vetted)]

    # Link AI concepts to n-grams by title.
    index = set(ng.index)
    links = []
    for u in ai:
        forms = [v for v in variants(name(u)) if v in index]
        if forms and u in C.index:
            n = len(forms[0].split())
            series = ng.loc[forms].sum().to_numpy() if len(forms) > 1 else ng.loc[forms[0]].to_numpy()
            if n == len(forms[-1].split()):
                links.append((u, forms, n, series))
    print(f"AI concepts {len(ai)}, with papers in subfield 1702 {C.index.isin(ai).sum()}, linked to an n-gram {len(links)}", flush=True)

    cs_sc = scores(np.array([C.loc[u].to_numpy() for u, *_ in links]), [d_c] * len(links))
    ng_sc = scores(np.array([s for *_, s in links]), [d_n[n] for _, _, n, _ in links])
    rows = []
    for (u, forms, n, s), a, b in zip(links, cs_sc, ng_sc):
        c = C.loc[u].to_numpy()
        share_c, share_n = c / np.maximum(d_c, 1), s / np.maximum(d_n[n], 1)
        ok = (c + s) > 0
        rho = spearmanr(share_c[ok], share_n[ok]).correlation if ok.sum() > 5 else np.nan
        rows.append(dict(concept=name(u), ngrams="|".join(forms), n=n, concept_papers=int(c.sum()), ngram_docs=int(s.sum()), series_spearman=rho,
                         **{"concept_" + k: v for k, v in a.items()}, **{"ngram_" + k: v for k, v in b.items()}))
    m = pd.DataFrame(rows)
    qi = {q: i for i, q in enumerate(QUARTERS)}
    for tag in ("kl57", "kl2"):
        both = m[(m["concept_" + tag + "_onset"] != "") & (m["ngram_" + tag + "_onset"] != "")]
        m[tag + "_onset_diff"] = [qi[b] - qi[a] if a and b else np.nan for a, b in zip(m["concept_" + tag + "_onset"], m["ngram_" + tag + "_onset"])]
    m.to_csv(OUT / "matched_concepts.csv", index=False)

    summ = {"ngram_rows_1702": int(len(ng)), "ai_concepts": len(ai), "ai_in_1702": int(C.index.isin(ai).sum()), "linked": int(len(m)),
            "linked_share": round(len(m) / max(C.index.isin(ai).sum(), 1), 2), "series_spearman_median": round(float(m.series_spearman.median()), 2),
            "series_spearman_q25_q75": [round(float(m.series_spearman.quantile(q)), 2) for q in (.25, .75)]}
    for tag in ("macd", "kl57", "kl2"):
        summ[f"score_spearman_{tag}"] = round(float(spearmanr(m["concept_" + tag], m["ngram_" + tag]).correlation), 2)
        k = 20
        summ[f"top{k}_overlap_{tag}"] = len(set(m.nlargest(k, "concept_" + tag).concept) & set(m.nlargest(k, "ngram_" + tag).concept))
    for tag in ("kl57", "kl2"):
        has_c, has_n = m["concept_" + tag] > 0, m["ngram_" + tag] > 0
        d = m[tag + "_onset_diff"].dropna()
        summ[tag + "_burst"] = {"both": int((has_c & has_n).sum()), "concept_only": int((has_c & ~has_n).sum()), "ngram_only": int((~has_c & has_n).sum()), "neither": int((~has_c & ~has_n).sum()),
                                "onset_diff_median_q": float(d.median()) if len(d) else None, "onset_within_4q": round(float((d.abs() <= 4).mean()), 2) if len(d) else None,
                                "ngram_earlier": int((d < 0).sum()), "same": int((d == 0).sum()), "ngram_later": int((d > 0).sum())}

    # Top lists in subfield 1702: n-grams (all n) against concepts (all vetted), Kleinberg s = 5.7.
    ng_all = scores(ng.to_numpy(), [d_n[n] for n in ns])
    ngt = pd.DataFrame({"ngram": ng.index, "n": ns, "kl57": [r["kl57"] for r in ng_all], "kl57_onset": [r["kl57_onset"] for r in ng_all], "macd": [r["macd"] for r in ng_all]})
    title_forms = {}
    for u in vetted:
        for v in variants(name(u)):
            title_forms.setdefault(v, u)
    ai_set = set(ai)
    ngt["concept"] = ngt.ngram.map(lambda g: name(title_forms[g]) if g in title_forms else "")
    ngt["category"] = ngt.ngram.map(lambda g: "AI concept" if title_forms.get(g) in ai_set else "other Wikipedia concept" if g in title_forms else "no concept")
    top_ng = ngt.nlargest(TOP, "kl57").copy()
    code = top_ng.ngram.map(lambda g: CODE_OF.get(g, "_other"))
    top_ng["manual_code"] = code.map(lambda c: {"_style": "writing style", "_noise": "metadata or noise", "_other": "other"}.get(c, "AI term"))
    top_ng["manual_concept"] = code.map(lambda c: "" if c.startswith("_") else c)
    top_ng.to_csv(OUT / "top_ngrams_kl57.csv", index=False)
    labels = pd.read_csv(ROOT / "results/vetting/labels_merged.csv", keep_default_na=False) if (ROOT / "results/vetting/labels_merged.csv").exists() else None
    cc_sc = scores(C.to_numpy(float), [d_c] * len(C))
    cct = pd.DataFrame({"concept": [name(u) for u in C.index], "url": C.index, "kl57": [r["kl57"] for r in cc_sc], "kl57_onset": [r["kl57_onset"] for r in cc_sc]})
    cct["ai"] = cct.url.isin(ai_set)
    top_c = cct.nlargest(TOP, "kl57")
    top_c.to_csv(OUT / "top_concepts_kl57.csv", index=False)
    summ["top_ngrams_categories"] = top_ng.category.value_counts().to_dict()
    summ["top_ngrams_manual"] = top_ng.manual_code.value_counts().to_dict()
    summ["top_ngrams_manual_concepts"] = top_ng[top_ng.manual_code == "AI term"].manual_concept.value_counts().to_dict()
    summ["top_ngrams_uncoded"] = [g for g in top_ng.ngram if g not in CODE_OF]
    summ["top_concepts_ai"] = int(top_c.ai.sum())
    summ["top_ngrams_distinct_ai_concepts"] = int(top_ng[top_ng.category == "AI concept"].concept.nunique())
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print("\nTop n-grams (s = 5.7):", list(zip(top_ng.ngram, top_ng.category))[:50])
    print("\nTop concepts (s = 5.7):", list(zip(top_c.concept, top_c.ai))[:50])
    print("\nLargest disagreements in onset (kl2):")
    print(m.dropna(subset=["kl2_onset_diff"]).reindex(m.kl2_onset_diff.abs().sort_values(ascending=False).index).head(12)[["concept", "ngrams", "concept_kl2_onset", "ngram_kl2_onset", "series_spearman"]].to_string(index=False))


if __name__ == "__main__":
    main()
