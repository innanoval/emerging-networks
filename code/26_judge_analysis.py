"""Compare LLM-judge votes (25_llm_judge.py) with the burst scores and with naive baselines.

A judge's vote on a pair counts only when both presentation orders pick the same concept. Agreement with a
measure is the share of voted pairs where the judge picks the concept the measure scores higher (pairs the
measure ties are left out), with a 95% bootstrap interval. Measures: MACD 24/48/12 and 6/16/7, Kleinberg
s = 5.7 and s = 2 (overall emerging scores from the burst index), and baselines: total papers (popularity),
late-to-early ratio (papers per 10,000 in 2022-24 over 2010-12) and recency (later take-off).
The majority vote needs at least three of four judges agreeing. Onset years are compared with take-off and
first-burst years. Writes results/rq1_judge/summary.json and agreement.csv.
"""
import json
import urllib.parse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "results/rq1_judge"
RNG = np.random.default_rng(1)
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
name = lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " ")


def parse(text, key):
    try:
        return json.loads(text)[key]
    except Exception:
        return None


def boot(x):
    x = np.asarray(x, float)
    if len(x) < 5:
        return [np.nan, np.nan]
    b = [RNG.choice(x, len(x)).mean() for _ in range(2000)]
    return [round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)]


def main():
    resp = pd.DataFrame([json.loads(l) for l in (J / "responses.jsonl").open(encoding="utf8")])
    pairs = pd.read_csv(J / "pairs.csv").set_index("pair")
    share = pd.read_csv(J / "series_per10k.csv", index_col=0)
    share.columns = share.columns.astype(int)
    bi = pd.read_csv(ROOT / "results/rq1/burst_index_all_scopes.csv", usecols=["url", "subfield", "macd_paper", "macd_repo", "kl57", "kl2", "kl57_intervals", "kl2_intervals"], dtype={"subfield": str}, keep_default_na=False)
    bi = bi[bi.subfield == "all"].set_index("url")
    lab = pd.read_csv(ROOT / "results/rq1/concept_bursts_vetted.csv", usecols=["url", "takeoff", "df", "ai_agreed"], keep_default_na=False).set_index("url")
    ai = json.loads((J / "concepts.json").read_text()) if (J / "concepts.json").exists() else sorted(share.index)
    # Only pairs of two concepts in the AI vocabulary are analysed.
    vocab = set(lab.index[lab.ai_agreed.astype(str) == "True"])
    pairs = pairs[pairs.a.isin(vocab) & pairs.b.isin(vocab)]
    papers = pd.read_parquet(ROOT / "results/rq1/concept_series_vetted.parquet")[QUARTERS].sum(axis=1)
    measures = {"MACD 24/48/12": bi.macd_paper, "MACD 6/16/7": bi.macd_repo, "Kleinberg s=5.7": bi.kl57, "Kleinberg s=2": bi.kl2,
                "Total papers": papers, "Late/early ratio": (share[[2022, 2023, 2024]].mean(axis=1) + 0.1) / (share[[2010, 2011, 2012]].mean(axis=1) + 0.1),
                "Recency (take-off year)": lab.takeoff.map(lambda t: int(t[:4]) + int(t[5]) / 4 if t else np.nan)}

    # Votes per model, task and pair.
    pr = resp[resp.task.isin(["names", "series"])].copy()
    pr["choice"] = pr.answer.map(lambda t: parse(t, "choice"))
    votes = {}
    for (model, task, item), g in pr.groupby(["model", "task", "item"]):
        if item not in pairs.index:
            continue
        o = dict(zip(g.order, g.choice))
        if "ab" not in o or "ba" not in o:
            continue
        a, b = pairs.loc[item, "a"], pairs.loc[item, "b"]
        w1 = a if o["ab"] == "A" else b if o["ab"] == "B" else None
        w2 = b if o["ba"] == "A" else a if o["ba"] == "B" else None
        votes[(model, task, item)] = w1 if w1 is not None and w1 == w2 else None
    models = sorted({k[0] for k in votes})
    rows, summ = [], {"models": models, "pairs": int(len(pairs)), "consistency": {}, "kappa": {}, "names_vs_series": {}}
    for task in ("names", "series"):
        items = sorted({k[2] for k in votes if k[1] == task})
        for m in models:
            vs = [votes.get((m, task, i), "missing") for i in items]
            asked = [v for v in vs if v != "missing"]
            summ["consistency"][f"{m}|{task}"] = {"asked": len(asked), "consistent": round(sum(v is not None for v in asked) / max(len(asked), 1), 2)}
        maj = {}
        for i in items:
            vs = [votes.get((m, task, i)) for m in models]
            vs = [v for v in vs if v]
            if vs:
                top = max(set(vs), key=vs.count)
                if vs.count(top) >= 3:
                    maj[i] = top
        judges = {**{m: {i: votes.get((m, task, i)) for i in items} for m in models}, "Majority (3 of 4)": maj}
        for jname, jv in judges.items():
            for mname, s in measures.items():
                hits = []
                for i, w in jv.items():
                    if not w:
                        continue
                    a, b = pairs.loc[i, "a"], pairs.loc[i, "b"]
                    sa, sb = s.get(a, np.nan), s.get(b, np.nan)
                    if pd.isna(sa) or pd.isna(sb) or sa == sb:
                        continue
                    hits.append(float((w == a) == (sa > sb)))
                rows.append(dict(task=task, judge=jname, measure=mname, n=len(hits), agreement=round(float(np.mean(hits)), 2) if hits else np.nan, ci=boot(hits)))
        ks = []
        for m1, m2 in combinations(models, 2):
            common = [i for i in items if votes.get((m1, task, i)) and votes.get((m2, task, i))]
            if len(common) >= 10:
                x = [votes[(m1, task, i)] == pairs.loc[i, "a"] for i in common]
                y = [votes[(m2, task, i)] == pairs.loc[i, "a"] for i in common]
                ks.append(cohen_kappa_score(x, y))
        summ["kappa"][task] = {"mean_pairwise": round(float(np.mean(ks)), 2) if ks else None, "range": [round(float(min(ks)), 2), round(float(max(ks)), 2)] if ks else None}
        summ[f"majority_votes_{task}"] = len(maj)
    for m in models:
        common = [i for i in pairs.index if votes.get((m, "names", i)) and votes.get((m, "series", i))]
        summ["names_vs_series"][m] = round(float(np.mean([votes[(m, "names", i)] == votes[(m, "series", i)] for i in common])), 2) if common else None
    agree = pd.DataFrame(rows)
    agree.to_csv(J / "agreement.csv", index=False)

    # Agreement matrix: judges and measures as annotators of the same pairs. Each annotator picks a or b (a measure
    # picks the concept it scores higher; ties and inconsistent judges abstain). Cells: share agreeing and Cohen's kappa
    # on pairs where both annotators pick.
    ann_measures = ["Kleinberg s=5.7", "Kleinberg s=2", "MACD 24/48/12", "Total papers", "Recency (take-off year)"]
    mpick = {}
    for mname in ann_measures:
        s_ = measures[mname]
        mpick[mname] = {}
        for i in pairs.index:
            sa, sb = s_.get(pairs.loc[i, "a"], np.nan), s_.get(pairs.loc[i, "b"], np.nan)
            mpick[mname][i] = None if pd.isna(sa) or pd.isna(sb) or sa == sb else (pairs.loc[i, "a"] if sa > sb else pairs.loc[i, "b"])
    mats = []
    for task in ("names", "series"):
        annot = {**{m.split(":")[0]: {i: votes.get((m, task, i)) for i in pairs.index} for m in models}, **mpick}
        names_ = list(annot)
        for x in names_:
            for y in names_:
                common = [i for i in pairs.index if annot[x].get(i) and annot[y].get(i)]
                if len(common) < 10:
                    mats.append(dict(task=task, row=x, col=y, n=len(common), agree=np.nan, kappa=np.nan))
                    continue
                u = [annot[x][i] == pairs.loc[i, "a"] for i in common]
                v = [annot[y][i] == pairs.loc[i, "a"] for i in common]
                k = cohen_kappa_score(u, v) if len(set(u)) > 1 or len(set(v)) > 1 else np.nan
                mats.append(dict(task=task, row=x, col=y, n=len(common), agree=round(float(np.mean(np.array(u) == np.array(v))), 2), kappa=round(float(k), 2)))
    mat = pd.DataFrame(mats)
    mat.to_csv(J / "agreement_matrix.csv", index=False)
    for task in ("names", "series"):
        print(f"\nAgreement matrix ({task}), share agreeing:")
        print(mat[mat.task == task].pivot(index="row", columns="col", values="agree").reindex(index=names_, columns=names_).to_string())

    # Onset years.
    on = resp[resp.task == "onset"].copy()
    if len(on):
        on["year"] = on.answer.map(lambda t: parse(t, "year"))
        on["url"] = on["item"].map(lambda i: ai[i])
        first = lambda iv: int(QUARTERS[json.loads(iv)[0][0]][:4]) if iv and json.loads(iv) else np.nan
        refs = {"take-off": lab.takeoff.map(lambda t: int(t[:4]) if t else np.nan), "first burst s=2": bi.kl2_intervals.map(first), "first burst s=5.7": bi.kl57_intervals.map(first)}
        med = on.groupby("url").year.median()
        summ["onset"] = {}
        for jname, ys in [*[(m, on[on.model == m].set_index("url").year) for m in models], ("Median of judges", med)]:
            for rname, ref in refs.items():
                d = pd.concat([ys.rename("y"), ref.rename("r")], axis=1).dropna()
                d = d[d.index.isin(vocab)]
                if len(d) >= 10:
                    err = d.y - d.r
                    summ["onset"][f"{jname}|{rname}"] = {"n": int(len(d)), "mae": round(float(err.abs().mean()), 1), "median_signed": float(err.median()),
                                                       "within_2y": round(float((err.abs() <= 2).mean()), 2), "spearman": round(float(d.y.corr(d.r, method="spearman")), 2)}
    (J / "summary.json").write_text(json.dumps(summ, indent=1))
    pd.set_option("display.width", 200)
    print(json.dumps({k: v for k, v in summ.items() if k != "onset"}, indent=1))
    print(agree.pivot_table(index=["task", "judge"], columns="measure", values="agreement").round(2).to_string())
    if "onset" in summ:
        print(pd.DataFrame(summ["onset"]).T.to_string())


if __name__ == "__main__":
    main()
