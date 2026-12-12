"""First-pass burst detection on global concept series (before concept vetting).

Follows the n-gram paper's repo (Gapa00/Science-n-grams-analysis-app, commit ce6dfc9):
MACD with a sqrt(99.5th percentile) denominator; two-state Kleinberg with s=5.7, gamma=1,
keeping bursts of at least 2 quarters with weight > 0. The denominator d is the sum of
all series per period, as in the repo. Window is 2010Q1-2024Q4.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from burst_algorithm import burst_detection, enumerate_bursts, burst_weights

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/openAlex-timeSeries-filtered-wikified-ai/openAlex-timeSeries-1grams.txt"
OUT = ROOT / "results/first_pass"
MACD_SPANS = {"paper": (24, 48, 12), "repo": (6, 16, 7)}
KLEINBERG_S = (5.7, 2.0)
GAMMA = 1.0


def load_series():
    with open(SRC, encoding="utf8", errors="replace") as f:
        f.readline()
        header = f.readline().rstrip("\n").split("\t")
        all_q = [(i, c) for i, c in enumerate(header) if len(c) == 6 and c[4] == "Q"]
        keep = [(i, c) for i, c in all_q if c <= "2024Q4"]
        names, dfs, rows = [], [], []
        for line in f:
            r = line.rstrip("\n").split("\t")
            if len(r) < len(header) - 1:
                continue
            names.append(r[2])
            dfs.append(int(r[1]))
            rows.append([int(r[i] or 0) for i, _ in keep])
    return names, np.array(dfs), np.array(rows, dtype=float), [c for _, c in keep]


def macd(P, spans):
    short, long_, signal = spans
    ema = lambda x, s: pd.DataFrame(x).T.ewm(alpha=2 / (s + 1), adjust=False).mean().T.to_numpy()
    line = ema(P, short) - ema(P, long_)
    hist = line - ema(line, signal)
    base = np.nanpercentile(np.where(P > 0, P, np.nan), 99.5, axis=1)
    base = np.where(np.isfinite(base) & (base > 0), base, P.max(axis=1))
    contrib = hist / np.sqrt(np.where(base > 0, base, 1e-12))[:, None]
    return hist, contrib


def runs(mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def kleinberg(r, d, s):
    if r.sum() == 0:
        return []
    q, _, _, p, _ = burst_detection(r, d, n=len(r), s=s, gamma=GAMMA)
    found = enumerate_bursts(q, label="c")
    if len(found) == 0:
        return []
    found = burst_weights(found, r, d, p)
    found = found[(found["end"] - found["begin"] + 1 >= 2) & (found["weight"] > 0)]
    return sorted((int(b), int(e), float(w)) for b, e, w in zip(found["begin"], found["end"], found["weight"]))


def main():
    names, dfs, P, quarters = load_series()
    d = P.sum(axis=0)
    res = pd.DataFrame({"url": names, "concept": [n.rsplit("/", 1)[-1] for n in names], "df": dfs, "df_2010_2024": P.sum(axis=1).astype(int)})
    for tag, spans in MACD_SPANS.items():
        hist, contrib = macd(P, spans)
        res[f"macd_{tag}_score"] = np.where(hist > 0, contrib, 0).sum(axis=1)
        strongest, n_runs = [], []
        for h, c in zip(hist, contrib):
            rr = runs(h > 0)
            n_runs.append(len(rr))
            best = max(rr, key=lambda x: c[x[0]:x[1] + 1].sum()) if rr else None
            strongest.append(f"{quarters[best[0]]}-{quarters[best[1]]}" if best else "")
        res[f"macd_{tag}_n_runs"] = n_runs
        res[f"macd_{tag}_strongest"] = strongest
    for s in KLEINBERG_S:
        bursts = [kleinberg(r, d, s) for r in P]
        tag = f"kl_s{s}".replace(".", "_")
        res[f"{tag}_score"] = [sum(b[2] for b in x) for x in bursts]
        res[f"{tag}_n"] = [len(x) for x in bursts]
        res[f"{tag}_onset"] = [quarters[x[0][0]] if x else "" for x in bursts]
        res[f"{tag}_intervals"] = [json.dumps([[quarters[b], quarters[e]] for b, e, _ in x]) for x in bursts]
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "concept_bursts_first_pass.csv", index=False, encoding="utf8")
    pd.DataFrame({"quarter": quarters, "d_sum_of_series": d.astype(int)}).to_csv(OUT / "denominator_d.csv", index=False)

    print("concepts", len(res), "quarters", quarters[0], quarters[-1])
    for tag in MACD_SPANS:
        print(f"MACD {tag}: score>0 {(res[f'macd_{tag}_score'] > 0).sum()}, median runs {res[f'macd_{tag}_n_runs'].median()}")
        print("  top 40:", list(res.nlargest(40, f"macd_{tag}_score")["concept"]))
    for s in KLEINBERG_S:
        tag = f"kl_s{s}".replace(".", "_")
        print(f"Kleinberg s={s}: with burst {(res[f'{tag}_n'] > 0).sum()}")
        print("  onset by year:", res.loc[res[f"{tag}_n"] > 0, f"{tag}_onset"].str[:4].value_counts().sort_index().to_dict())
        print("  top 40:", list(res.nlargest(40, f"{tag}_score")["concept"]))
    rank = lambda c: set(res.nlargest(500, c)["concept"])
    a, b, k = rank("macd_paper_score"), rank("macd_repo_score"), rank("kl_s5_7_score")
    print("top-500 overlap: paper-vs-repo MACD", len(a & b), "paper MACD-Kleinberg", len(a & k), "repo MACD-Kleinberg", len(b & k))
    cols = ["macd_paper_score", "macd_repo_score", "kl_s5_7_score", "df_2010_2024"]
    print("Spearman:\n", res[cols].corr(method="spearman").round(2).to_string())
    watch = ["ChatGPT", "Large_language_model", "Retrieval-augmented_generation", "Graph_neural_network", "Federated_learning",
             "Deep_learning", "Master_of_Laws", "GRU_(Russian_Federation)", "COVID-19", "Scientific_method"]
    show = ["concept", "macd_paper_strongest", "macd_repo_strongest", "kl_s5_7_intervals", "kl_s2_0_intervals"]
    print(res[res.concept.isin(watch)][show].to_string(index=False))


if __name__ == "__main__":
    main()
