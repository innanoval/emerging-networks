"""RQ1: recount vetted concept series and detect bursts, with take-off dates.

Vetting removes concepts both passes label NOISE and all sources of suggested mappings; documents passing
the phrase test in 06 count towards the target. Quarterly counts spread 1 January papers fractionally by
the yearly shares from phase4.log, as in the published series. Take-off is the first quarter whose
prevalence reaches TAKEOFF_SHARE of the peak (4-quarter mean) and stays there in 3 of the next 4 quarters.
EXCLUDE_CONCEPTS (see concept_filter.py) drops listed concepts from the final canonical links of both
branches (annotations and remaps); unset, nothing is dropped.
"""
import importlib.util
import json
import os
import re
import sys
import urllib.parse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EV = (ROOT / "data_processed/evidence").as_posix()
V = ROOT / "results/vetting"
# Corpus variant: "" is the main cleaned corpus; others are sensitivity runs with their own output folders.
CORPUS = os.environ.get("CORPUS", "")
SUFFIX = "_" + CORPUS if CORPUS else ""
AUDIT = ROOT / "data_processed/audit"
DOC_EXCLUDE = (AUDIT / ("doc_exclude_" + CORPUS + ".parquet" if CORPUS in ("no_abstract", "late_records") else "doc_exclude.parquet")).as_posix()
KEPT = "kept_lin09" if CORPUS == "lin09" else "kept_sq08"
OUT = ROOT / ("results/rq1" + SUFFIX)
PUBLISHED = ROOT / "data/openAlex-timeSeries-filtered-wikified-ai/openAlex-timeSeries-1grams.txt"
LOG = ROOT / "data/openAlex-timeSeries-filtered-wikified-ai/phase4.log"
TAKEOFF_SHARE = 0.10
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
PERSIST_K = 4

sys.path.insert(0, str(ROOT / "code"))
import concept_filter as cf  # noqa: E402

spec = importlib.util.spec_from_file_location("first_pass", ROOT / "code/01_first_pass_bursts.py")
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)


def yearly_shares():
    pat = re.compile(r"year (\d{4}):.*distr by quarters = \([\d., ]+\) = \(([\d., ]+)\)")
    out = {}
    for line in open(LOG, encoding="utf8", errors="replace"):
        m = pat.search(line)
        if m:
            c = np.array([float(x) for x in m.group(2).split(",")])
            out[int(m.group(1))] = c / c.sum()
    return out


def published_vocabulary():
    with open(PUBLISHED, encoding="utf8", errors="replace") as f:
        f.readline()
        f.readline()
        return [line.split("\t", 3)[2] for line in f if line.count("\t") > 3]


def spread(con, table, shares):
    """Return concept x quarter counts with 1 January papers spread fractionally."""
    rows = con.execute(f"""SELECT concept, year, q, jan1, count(*) AS n FROM {table} WHERE year <= 2024 GROUP BY ALL""").fetchdf()
    idx = {c: i for i, c in enumerate(sorted(rows.concept.unique()))}
    mat = np.zeros((len(idx), len(QUARTERS)))
    for r in rows.itertuples():
        base = (r.year - 2010) * 4
        if r.jan1:
            mat[idx[r.concept], base:base + 4] += r.n * shares[r.year]
        else:
            mat[idx[r.concept], base + r.q - 1] += r.n
    return list(idx), mat


def takeoff(prev):
    smooth = pd.Series(prev).rolling(4, min_periods=1).mean().to_numpy()
    level = TAKEOFF_SHARE * smooth.max()
    above = smooth >= level
    for t in range(len(prev)):
        if above[t] and above[t + 1:t + 5].sum() >= min(3, len(prev) - t - 1):
            return t
    return None


def main():
    shares = yearly_shares()
    labels = pd.read_csv(V / "labels_merged.csv", keep_default_na=False)
    evidence = pd.read_csv(V / "mislink_evidence.csv", keep_default_na=False)
    vocab = published_vocabulary()
    vocab_set, index = set(vocab), cf.case_index(vocab)
    excluded = cf.excluded_concepts()
    accepted = evidence[evidence.accepted.astype(str) == "True"].copy()
    accepted["target_url"] = accepted.target.map(lambda t: cf.apply_alias(cf.canonical_target(t, vocab_set, index)))  # C8: same LIME canonical form as 08
    remap = pd.read_parquet(ROOT / "data_processed/mislink_remap_docs.parquet").merge(accepted[["source", "target", "target_url"]], on=["source", "target"])
    remap = remap[["doc", "target_url"]].drop_duplicates()
    drop = set(labels[(labels.label_A == "NOISE") & (labels.label_B == "NOISE")].url) | set(evidence.source)
    print("vocabulary", len(vocab), "removed as noise or mapping source", len(drop), "remapped doc links", len(remap), "targets", remap.target_url.nunique())
    print("targets outside vocabulary:", sorted(set(remap.target_url) - set(vocab)))
    universe = (set(vocab) - drop) | set(remap.target_url)
    if excluded:
        cf.check_known(excluded, universe, "07")
        print(f"excluding {len(excluded)} concepts listed in {cf.exclusion_path()}")

    con = duckdb.connect()
    con.execute("SET threads TO 32")
    con.register("u", pd.DataFrame({"concept": sorted(universe)}))
    con.register("rm", remap)
    ex = pd.read_parquet(ROOT / "data_processed/concept_doc_exclusions.parquet")
    if CORPUS == "share02":
        ex = pd.concat([ex, pd.read_parquet(AUDIT / "links_share02.parquet")])
    con.register("ex", ex)
    con.execute(f"""CREATE TABLE d AS SELECT doc, substr(pub_date,1,4)::INT AS year, (substr(pub_date,6,2)::INT-1)//3+1 AS q, is_jan1 AS jan1
                    FROM '{EV}/docs/*.parquet' WHERE doc NOT IN (SELECT doc FROM '{DOC_EXCLUDE}')""")
    con.execute(f"""CREATE TABLE links AS
        SELECT DISTINCT doc, concept FROM (
            SELECT a.doc, a.concept FROM '{EV}/annotations/*.parquet' a JOIN u USING (concept) WHERE a.{KEPT}
            UNION ALL SELECT doc, target_url FROM rm)
        WHERE (doc, concept) NOT IN (SELECT doc, concept FROM ex)""")
    if excluded:
        exclude_links(con, excluded)
    con.execute("CREATE VIEW j AS SELECT l.concept, d.year, d.q, d.jan1 FROM links l JOIN d USING (doc)")
    names, P = spread(con, "j", shares)
    docs_q = np.zeros(len(QUARTERS))
    for r in con.execute("SELECT year, q, jan1, count(*) AS n FROM d WHERE year <= 2024 GROUP BY ALL").fetchdf().itertuples():
        base = (r.year - 2010) * 4
        if r.jan1:
            docs_q[base:base + 4] += r.n * shares[r.year]
        else:
            docs_q[base + r.q - 1] += r.n
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(P, index=names, columns=QUARTERS).round(2).to_parquet(OUT / "concept_series_vetted.parquet")
    pd.DataFrame({"quarter": QUARTERS, "n_docs": docs_q.round(1)}).to_csv(OUT / "docs_per_quarter.csv", index=False)

    # Kleinberg's binomial needs whole counts, so spread values are rounded for it.
    R = np.round(P)
    d = R.sum(axis=0)
    res = pd.DataFrame({"url": names, "df": P.sum(axis=1).round().astype(int)})
    for tag, spans in fp.MACD_SPANS.items():
        hist, contrib = fp.macd(P, spans)
        res[f"macd_{tag}_score"] = np.where(hist > 0, contrib, 0).sum(axis=1)
    for s in fp.KLEINBERG_S:
        tag = f"kl_s{s}".replace(".", "_")
        bursts = [fp.kleinberg(r, d, s) for r in R]
        res[f"{tag}_score"] = [sum(b[2] for b in x) for x in bursts]
        res[f"{tag}_onset"] = [QUARTERS[x[0][0]] if x else "" for x in bursts]
        res[f"{tag}_intervals"] = [json.dumps([[QUARTERS[b], QUARTERS[e]] for b, e, _ in x]) for x in bursts]
    prev = P / docs_q
    res["takeoff"] = [(lambda t: QUARTERS[t] if t is not None else "")(takeoff(p)) for p in prev]

    not_concept = re.compile(r"/(List_of|Outline_of|Applications_of|Conference_on|Association_for|North_American_Chapter)")
    ai = {u for u in set(labels[(labels.label_A == "AI") & (labels.label_B == "AI")].url) | set(remap.target_url) if not not_concept.search(u)}
    union = {u for u in set(labels[(labels.label_A == "AI") | (labels.label_B == "AI")].url) | set(remap.target_url) if not not_concept.search(u)}
    res["ai_agreed"] = res.url.isin(ai)
    res["ai_union"] = res.url.isin(union)
    res["name"] = res.url.map(lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " "))
    res.to_csv(OUT / "concept_bursts_vetted.csv", index=False, encoding="utf8")
    if excluded:
        cf.check_absent(excluded, pd.read_parquet(OUT / "concept_series_vetted.parquet").index, "concept_series_vetted.parquet")
        cf.check_absent(excluded, pd.read_csv(OUT / "concept_bursts_vetted.csv", usecols=["url"], keep_default_na=False).url, "concept_bursts_vetted.csv")
        cf.check_absent(excluded, set(res.url[res.ai_agreed]) | set(res.url[res.ai_union]), "the AI concept lists")
        print("CHECK excluded concepts absent from series, bursts and AI lists: ok")
    report(res, prev, names)


def exclude_links(con, excluded):
    """Drop the links of excluded concepts from the final links table (both branches, after the union),
    print the removed counts per concept, and check that exactly those links went."""
    con.register("xc", pd.DataFrame({"concept": sorted(excluded)}))
    per = con.execute("""SELECT x.concept,
            (SELECT count(*) FROM links l WHERE l.concept = x.concept) AS links,
            (SELECT count(*) FROM links l WHERE l.concept = x.concept AND l.doc IN (SELECT doc FROM d WHERE year <= 2024)) AS links_eligible
        FROM xc x ORDER BY 1""").fetchdf()
    before = con.execute("SELECT count(*), count(DISTINCT doc) FROM d").fetchone()
    n0 = con.execute("SELECT count(*) FROM links").fetchone()[0]
    con.execute("DELETE FROM links WHERE concept IN (SELECT concept FROM xc)")
    n1 = con.execute("SELECT count(*) FROM links").fetchone()[0]
    print("removed links per excluded concept (all docs / eligible docs to 2024):")
    for r in per.itertuples():
        print(f"  {r.concept}  {r.links}  {r.links_eligible}")
    print(f"links {n0} -> {n1}, removed {n0 - n1} (listed concepts: {int(per.links.sum())})")
    if n0 - n1 != int(per.links.sum()):
        raise AssertionError(f"removed {n0 - n1} links, expected {int(per.links.sum())}")
    left = con.execute("SELECT count(*) FROM links WHERE concept IN (SELECT concept FROM xc)").fetchone()[0]
    if left:
        raise AssertionError(f"{left} links of excluded concepts remain")
    if con.execute("SELECT count(*), count(DISTINCT doc) FROM d").fetchone() != before:
        raise AssertionError("document table changed while excluding concepts")
    print("CHECK exclusion removed exactly the listed concepts' links; document denominators unchanged")


def report(res, prev, names):
    pos = {n: i for i, n in enumerate(names)}
    a = res[res.ai_agreed].copy()
    print("AI concepts", len(a), "union", int(res.ai_union.sum()))
    for s in ("5_7", "2_0"):
        col = f"kl_s{s}_onset"
        real = a[a[col].str[:4].between("2011", "2024")]
        print(f"s={s}: AI with post-2010 burst {len(real)}; onset by year", real[col].str[:4].value_counts().sort_index().to_dict())
        print("  top 30:", list(real.nlargest(30, f"kl_s{s}_score").name))
    print("MACD paper top 30 (AI):", list(a.nlargest(30, "macd_paper_score").name))
    print("Spearman AI:\n", a[["macd_paper_score", "macd_repo_score", "kl_s5_7_score", "kl_s2_0_score", "df"]].corr(method="spearman").round(2).to_string())
    print("take-off by year (AI):", a.takeoff.str[:4].value_counts().sort_index().to_dict())
    durations, persist, censored = [], [], 0
    real = a[a.kl_s2_0_onset.str[:4].between("2011", "2024")]
    for r in real.itertuples():
        b, e = json.loads(r.kl_s2_0_intervals)[0]
        i, j = QUARTERS.index(b), QUARTERS.index(e)
        durations.append(j - i + 1)
        if j + PERSIST_K >= len(QUARTERS):
            censored += 1
            continue
        p = prev[pos[r.url]]
        persist.append(p[j + 1:j + 1 + PERSIST_K].mean() / max(p[i:j + 1].mean(), 1e-12))
    print("first burst duration s=2: median", np.median(durations), "IQR", np.percentile(durations, [25, 75]).tolist(), "still in burst near end", censored)
    if persist:
        print("post-burst prevalence / in-burst: median", round(float(np.median(persist)), 2), "share >=0.75", round(float(np.mean(np.array(persist) >= .75)), 2), "n", len(persist))
    show = ["Large language model", "ChatGPT", "Deep learning", "Graph neural network", "Federated learning", "Retrieval-augmented generation", "Gated recurrent unit", "Visual question answering", "Convolutional neural network", "Transformer (deep learning)", "Blockchain", "COVID-19"]
    print(res[res.name.isin(show)][["name", "df", "ai_agreed", "takeoff", "kl_s5_7_onset", "kl_s2_0_onset"]].to_string(index=False))
    gap = a[(a.kl_s2_0_onset != "") & (a.takeoff != "")]
    lag = [QUARTERS.index(x) - QUARTERS.index(y) for x, y in zip(gap.kl_s2_0_onset, gap.takeoff)]
    print("Kleinberg s=2 onset minus take-off (quarters): median", np.median(lag), "IQR", np.percentile(lag, [25, 75]).tolist())


if __name__ == "__main__":
    main()
