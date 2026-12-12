"""RQ1 burst index: MACD and Kleinberg scores per concept, overall and per subfield.

Follows the n-gram paper's repo: MACD score is the sum of positive histogram / sqrt(99.5th percentile), and
Kleinberg is two-state with gamma = 1 and bursts of at least 2 quarters with weight > 0. The denominator is the
sum of all series per period within the scope: all concepts overall, or all concepts in the subfield, so a
subfield's own growth does not make every concept in it burst. Pairs need at least MIN_DF papers. Kleinberg
bursts starting in 2010 are dropped from the emerging score, because a concept already high when the data begins
is not emerging. Writes full results to results/rq1 and the top entries per scope to webapp/rq1.json.

Subfield series (SUBFIELD_MODE): "all" counts a paper in every subfield of any of its OpenAlex topics
(concept_subfield_quarter_all from 08); "primary" (default) uses only its primary subfield, the definition of the article. The
scope denominator is the sum of all concept counts in the subfield and quarter under the same definition,
including series below the MIN_DF scoring threshold. Subfield names and fields come from the pinned hierarchy
code/openalex_hierarchy.csv. The mode is recorded in burst_index_meta.json next to the scores and in rq1.json.

Scope denominator (BURST_DENOM): "subfield" (default, as above) or "global", which scores the subfield series
against the corpus-wide denominator of the overall scope (the sum of all vetted concept series per quarter): the
"all-of-science baseline" of the burst robustness variant globald. The global mode needs BURST_INDEX_OUT.

Sensitivity runs: CORPUS (a corpus variant's graph and vetted series), BURST_OBSERVED=1 (papers with real
dates only) and BURST_INDEX_OUT (folder for the scores; the page data is then not written).
"""
import os
import importlib.util
import json
import multiprocessing as mp
import urllib.parse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CORPUS = os.environ.get("CORPUS", "")
SUFFIX = "_" + CORPUS if CORPUS else ""
G = (ROOT / ("data_processed/graph" + SUFFIX)).as_posix()
RQ1 = ROOT / ("results/rq1" + SUFFIX)
OBSERVED = os.environ.get("BURST_OBSERVED") == "1"
NCOL = "n_observed" if OBSERVED else "n"
OUT = Path(os.environ["BURST_INDEX_OUT"]) if os.environ.get("BURST_INDEX_OUT") else ROOT / "results/rq1"
SUBFIELD_MODE = os.environ.get("SUBFIELD_MODE", "primary")
if SUBFIELD_MODE not in ("all", "primary"):
    raise SystemExit(f"SUBFIELD_MODE must be 'all' or 'primary', not {SUBFIELD_MODE!r}")
SUBFIELD_TABLE = "concept_subfield_quarter_all" if SUBFIELD_MODE == "all" else "concept_subfield_quarter"
HIERARCHY = ROOT / "code/openalex_hierarchy.csv"
DENOM = os.environ.get("BURST_DENOM", "subfield")
if DENOM not in ("subfield", "global"):
    raise SystemExit(f"BURST_DENOM must be 'subfield' or 'global', not {DENOM!r}")
if DENOM == "global" and not os.environ.get("BURST_INDEX_OUT"):
    raise SystemExit("BURST_DENOM=global is a sensitivity run: set BURST_INDEX_OUT so the main index is not overwritten")
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
QI = {q: i for i, q in enumerate(QUARTERS)}
MIN_DF, TOP = 10, 20
spec = importlib.util.spec_from_file_location("first_pass", ROOT / "code/01_first_pass_bursts.py")
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)
name = lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " ")


def kleinberg_row(args):
    r, d = args
    row = {}
    for s in fp.KLEINBERG_S:
        tag = "kl57" if s == 5.7 else "kl2"
        bursts = fp.kleinberg(r, d, s)
        emerging = [b for b in bursts if b[0] >= 4]
        row[tag] = float(sum(b[2] for b in emerging))
        row[tag + "_iv"] = [[int(b[0]), int(b[1]), round(float(b[2]), 3)] for b in emerging]
    return row


def score(P, D, pool, chunk=2000):
    """All scores for a count matrix with one Kleinberg denominator per row; returns one dict per row."""
    out = [{} for _ in range(len(P))]
    for tag, spans in fp.MACD_SPANS.items():
        hist, contrib = fp.macd(P, spans)
        s = np.where(hist > 0, contrib, 0).sum(axis=1)
        for i in range(len(P)):
            out[i]["macd_" + tag] = float(s[i])
            if tag == "paper":
                rr = fp.runs(hist[i] > 0)
                best = max(rr, key=lambda x: contrib[i, x[0]:x[1] + 1].sum()) if rr else None
                out[i]["macd_iv"] = [[int(best[0]), int(best[1])]] if best else []
    for i, k in enumerate(pool.imap(kleinberg_row, zip(np.round(P), D), chunksize=chunk)):
        out[i].update(k)
    return out


def hierarchy():
    """subfield id -> (name, field id), from the pinned OpenAlex hierarchy."""
    h = pd.read_csv(HIERARCHY, dtype=str, keep_default_na=False)
    return {s: (n, f) for s, n, f in zip(h.subfield, h.subfield_name, h.field)}


def subfield_series(con, sub_names):
    """Concept-subfield series with at least MIN_DF papers (matrix S) and their scope denominators (matrix D).
    The denominator sums every concept's count in the subfield and quarter, including sub-threshold series."""
    long = con.execute(f"SELECT concept, subfield, quarter, {NCOL} AS n FROM '{G}/{SUBFIELD_TABLE}.parquet'").fetchdf()
    unknown = sorted(set(long.subfield) - set(sub_names))
    if unknown:
        raise SystemExit(f"subfields missing from {HIERARCHY}: {unknown[:10]}")
    long["q"] = long.quarter.map(QI)
    if long.q.isna().any():
        raise SystemExit(f"quarters outside 2010Q1-2024Q4 in {SUBFIELD_TABLE}: {sorted(set(long.quarter[long.q.isna()]))[:5]}")
    sub_d = long.pivot_table(index="subfield", columns="q", values="n", aggfunc="sum", fill_value=0).reindex(columns=range(60), fill_value=0)
    totals = long.groupby(["concept", "subfield"]).n.sum()
    keep = totals[totals >= MIN_DF].index
    print(f"subfield mode {SUBFIELD_MODE} ({SUBFIELD_TABLE}, {NCOL}): concept-subfield pairs", len(totals), "with at least", MIN_DF, "papers:", len(keep), flush=True)
    long = long.set_index(["concept", "subfield"]).loc[keep].reset_index()
    rows = {k: i for i, k in enumerate(keep)}
    S = np.zeros((len(keep), 60))
    S[[rows[k] for k in zip(long.concept, long.subfield)], long.q.to_numpy()] = long.n.to_numpy()
    D = sub_d.loc[[k[1] for k in keep]].to_numpy(float)
    return keep, S, D


def main():
    con = duckdb.connect()
    con.execute("SET threads TO 16")
    labels = pd.read_csv(RQ1 / "concept_bursts_vetted.csv", usecols=["url", "ai_agreed", "takeoff"], keep_default_na=False)
    ai = set(labels[labels.ai_agreed.astype(str) == "True"].url)
    takeoff = dict(zip(labels.url, labels.takeoff))

    glob = pd.read_parquet(RQ1 / "concept_series_vetted.parquet")[QUARTERS]
    if OBSERVED:
        obs = con.execute(f"SELECT concept, quarter, n_observed FROM '{G}/concept_quarter.parquet'").fetchdf()
        glob = obs.pivot_table(index="concept", columns="quarter", values="n_observed", aggfunc="sum", fill_value=0).reindex(index=glob.index, columns=QUARTERS, fill_value=0)
    sub_names = hierarchy()
    keep, S, D = subfield_series(con, sub_names)
    d = np.round(glob.to_numpy()).sum(axis=0)
    if DENOM == "global":
        D = np.tile(d.astype(float), (len(S), 1))
        print("scope denominator: global (corpus-wide, the overall scope's d) for", len(S), "subfield series", flush=True)

    with mp.Pool(32) as pool:
        g_scores = score(glob.to_numpy(float), [d] * len(glob), pool, 200)
        print("overall done", flush=True)
        s_scores = score(S, D, pool, 2000)
    print("subfield done", flush=True)

    flat = lambda urls, sub, sc: pd.DataFrame([{"url": u, "subfield": x, **{k: v for k, v in r.items() if not k.endswith("_iv")}, "macd_interval": json.dumps(r["macd_iv"]), "kl57_intervals": json.dumps(r["kl57_iv"]), "kl2_intervals": json.dumps(r["kl2_iv"])} for u, x, r in zip(urls, sub, sc)])
    gdf = flat(glob.index, ["all"] * len(glob), g_scores)
    sdf = flat([k[0] for k in keep], [k[1] for k in keep], s_scores)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([gdf, sdf]).to_csv(OUT / "burst_index_all_scopes.csv", index=False, encoding="utf8")
    meta = {"subfield_mode": SUBFIELD_MODE, "subfield_table": SUBFIELD_TABLE, "count_column": NCOL, "corpus": CORPUS or "main",
            "scope_denominator": ("sum of all concept counts in the subfield and quarter (" + SUBFIELD_TABLE + "), including series below min_df") if DENOM == "subfield"
                                 else "global: sum of all vetted concept series per quarter (the overall scope's denominator)",
            "burst_denom": DENOM,
            "min_df": MIN_DF, "subfield_pairs_scored": int(len(keep))}
    (OUT / "burst_index_meta.json").write_text(json.dumps(meta, indent=1))
    if os.environ.get("BURST_INDEX_OUT"):
        print("written", OUT)
        return

    entries = {}
    def top_lists(urls, scores, series):
        res, arr = {}, np.array([[r["macd_paper"], r["macd_repo"], r["kl57"], r["kl2"]] for r in scores]) if scores else np.zeros((0, 4))
        for j, method in enumerate(["macd", "macd_repo", "kl57", "kl2"]):
            for group, mask in (("ai", np.array([u in ai for u in urls])), ("all", np.ones(len(urls), bool))):
                v = np.where(mask, arr[:, j], -1)
                order = [i for i in np.argsort(-v)[:TOP] if v[i] > 0]
                key = method + "_" + group
                res[key] = []
                for i in order:
                    r = scores[i]
                    iv = {"macd": r["macd_iv"], "macd_repo": r["macd_iv"], "kl57": r["kl57_iv"], "kl2": r["kl2_iv"]}[method]
                    res[key].append([name(urls[i]), round(float(arr[i, j]), 2), [[QUARTERS[a], QUARTERS[b]] for a, b, *_ in iv], [int(round(x)) for x in series[i]], int(urls[i] in ai), takeoff.get(urls[i], "")])
        return res

    entries["all"] = top_lists(list(glob.index), g_scores, glob.to_numpy())
    by_sub = {}
    for i, k in enumerate(keep):
        by_sub.setdefault(k[1], []).append(i)
    for sub, idx in by_sub.items():
        entries[sub] = top_lists([keep[i][0] for i in idx], [s_scores[i] for i in idx], S[idx])

    # Where and when AI concepts burst: counts of first post-2010 s=5.7 bursts per subfield and year.
    a_mask = [k[0] in ai for k in keep]
    onset = {}
    for i, k in enumerate(keep):
        if a_mask[i] and s_scores[i]["kl2_iv"]:
            onset.setdefault(k[1], {}).setdefault(QUARTERS[s_scores[i]["kl2_iv"][0][0]][:4], 0)
            onset[k[1]][QUARTERS[s_scores[i]["kl2_iv"][0][0]][:4]] += 1
    gdf["ai"] = gdf.url.isin(ai)
    agree = {}
    for group, df in (("ai", gdf[gdf.ai]), ("all", gdf)):
        sets = {m: set(df.nlargest(100, m).url) for m in ("macd_paper", "macd_repo", "kl57", "kl2")}
        agree[group] = {"macd_kl57": len(sets["macd_paper"] & sets["kl57"]), "macd_kl2": len(sets["macd_paper"] & sets["kl2"]), "macd_spans": len(sets["macd_paper"] & sets["macd_repo"]), "kl_s": len(sets["kl57"] & sets["kl2"]),
                        "n": len(df), "with_kl57": int((df.kl57 > 0).sum()), "with_kl2": int((df.kl2 > 0).sum()),
                        "spearman_macd_kl57": round(float(df[["macd_paper", "kl57"]].corr(method="spearman").iloc[0, 1]), 2), "spearman_macd_kl2": round(float(df[["macd_paper", "kl2"]].corr(method="spearman").iloc[0, 1]), 2)}
    onset_years = {}
    for r, u in zip(g_scores, glob.index):
        if u in ai and r["kl57_iv"]:
            y = QUARTERS[r["kl57_iv"][0][0]][:4]
            onset_years.setdefault("kl57", {}).setdefault(y, 0)
            onset_years["kl57"][y] += 1
        if u in ai and r["kl2_iv"]:
            y = QUARTERS[r["kl2_iv"][0][0]][:4]
            onset_years.setdefault("kl2", {}).setdefault(y, 0)
            onset_years["kl2"][y] += 1
        if u in ai and takeoff.get(u) and takeoff[u] >= "2011":
            onset_years.setdefault("takeoff", {}).setdefault(takeoff[u][:4], 0)
            onset_years["takeoff"][takeoff[u][:4]] += 1
    data = {"scopes": {k: {"name": v[0], "field": v[1]} for k, v in sub_names.items() if k in entries}, "entries": entries, "agree": agree, "onsetYears": onset_years, "subfieldOnsets": onset, "minDf": MIN_DF, "top": TOP, "subfieldMode": SUBFIELD_MODE}
    p = ROOT / "webapp/rq1.json"
    p.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
    print("bytes", p.stat().st_size, "scopes", len(entries), "named", len(data["scopes"]))
    print("agree", json.dumps(agree))
    print("onset years", json.dumps(onset_years))
    for k in ("macd_ai", "kl57_ai", "kl2_ai"):
        print(k, [x[0] for x in entries["all"][k][:15]])
    sample = sub_names and next(iter(sorted(by_sub, key=lambda s: -len(by_sub[s]))))
    print("largest subfield", sample, sub_names.get(sample), [x[0] for x in entries[sample]["kl57_ai"][:8]])
    for code in ("2746", "2739", "3304", "2204"):
        if code in entries:
            print(code, sub_names.get(code), [x[0] for x in entries[code]["kl57_ai"][:6]], [x[0] for x in entries[code]["macd_ai"][:6]])


if __name__ == "__main__":
    main()
