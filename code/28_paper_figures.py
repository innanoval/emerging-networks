"""Figures for the paper, written as PDF to paper/Networks_of_Emerging_Science/figures/.

fig_rq1_series     example concept series with Kleinberg bursts and take-off
fig_rq1_onsets     AI concepts per year by take-off and first Kleinberg burst
fig_rq1_ngram      top-50 n-gram bursts by manual code, and matched concept vs n-gram burst scores
fig_rq1_judge      LLM-judge agreement with burst measures and baselines (appendix; when results/rq1_judge/agreement.csv exists)
fig_rq1_judge_matrix  pairwise agreement and Cohen's kappa between the four LLM judges
fig_rq2_event      focal concepts and matched controls around take-off: effective number of fields, size-adjusted breadth,
                   non-CS share, with the number of concepts behind each quarter
fig_rq2_fields     uptake lag and first-burst lag per field as a dumbbell, fields ordered by uptake (fields of the
                   burst-uptake correlation of 21), with counts
fig_coburst_null   co-burst edges per year (2019-2024) as the ratio of the observed count to the mean of each null model
                   (degree-preserving rewiring, size-stratified labels, random labels), with each null's 95% range, at
                   s = 5.7 and s = 2 (results/rq2_burst/coburst_null*.{csv,parquet} of step 29)
fig_rq2_network    yearly network of 2023: bursting concepts (s = 5.7) and co-burst edges marked, node size by papers, the
                   largest group joined by co-burst edges enlarged; concepts with confirmed low link precision marked *
fig_app_networks   AI concept network in four years on one layout, bursts at s = 2 marked (appendix)
fig_app_ego        ego networks of three concepts in three years each (appendix)
fig_app_cascades   subfield bursts of four concepts, grouped by field (appendix)
fig_app_precedence net burst precedence between fields (appendix)
fig_pipeline, fig_schema are TikZ sources (figures/*.tex) compiled here when pdflatex is on PATH.

The network figures are reproducible: nodes are drawn in id order, links by (weight desc, ids), label candidates are
ranked with the id as the last key, ego rings follow the neighbour rank written by 14, and the precedence heatmap axis is
ordered by (median lag, concepts bursting desc, field id). LEGACY_LAYOUT=1 restores the published orderings.
"""
import json
import os
import urllib.parse
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper/Networks_of_Emerging_Science/figures"   # output folder (not tracked in git)
FIG.mkdir(parents=True, exist_ok=True)
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
LEGACY = os.environ.get("LEGACY_LAYOUT") == "1"
BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#9aa5a1", "#0f1a1a"
FIELDS = json.loads((ROOT / "webapp/data.json").read_text(encoding="utf8"))["fieldNames"]
name = lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " ")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def tikz_figs():
    # fig_pipeline and fig_schema are TikZ drawings; compile them with the TinyTeX pdflatex when it is on PATH.
    import shutil
    import subprocess
    if not shutil.which("pdflatex"):
        print("pdflatex not found; TikZ figures not recompiled")
        return
    for stem in ("fig_pipeline", "fig_schema"):
        if not (FIG / f"{stem}.tex").exists():
            print(f"{stem}.tex not found; not compiled")
            continue
        subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"], cwd=FIG, check=True, capture_output=True)
        for ext in (".aux", ".log"):
            (FIG / f"{stem}{ext}").unlink(missing_ok=True)


def place_labels(points, size, nodes, node_r, bounds):
    """Greedy label placement: each label (in the given priority order) takes the nearest candidate position around its
    point whose box (width, height in data units) overlaps no placed label, no node (radius node_r) and stays within bounds.
    Returns centre positions, or None for a label that found no free position."""
    (bx0, bx1), (by0, by1) = bounds
    rx, ry = node_r
    placed, out = [], []
    nodes = np.asarray(nodes)
    for (x, y), (w, h) in zip(points, size):
        best = None
        for ring in range(16):
            gx, gy = rx + ring * h * .6 * rx / ry, ry + ring * h * .6
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                cx = x + dx * (gx + w / 2)
                cy = y + dy * (gy + h / 2)
                if cx - w / 2 < bx0 or cx + w / 2 > bx1 or cy - h / 2 < by0 or cy + h / 2 > by1:
                    continue
                if any(abs(cx - px) < (w + pw) / 2 and abs(cy - py) < (h + ph) / 2 for px, py, pw, ph in placed):
                    continue
                if len(nodes) and np.any((np.abs(nodes[:, 0] - cx) < w / 2 + rx) & (np.abs(nodes[:, 1] - cy) < h / 2 + ry)):
                    continue
                best = (cx, cy)
                break
            if best:
                break
        if best:
            placed.append((*best, w, h))
        out.append(best)
    return out


def series_fig():
    glob = pd.read_parquet(ROOT / "results/rq1/concept_series_vetted.parquet")[QUARTERS]
    qd = duckdb.sql(f"SELECT quarter, n_docs FROM '{(ROOT / 'data_processed/graph/quarter_docs.parquet').as_posix()}'").df().set_index("quarter").n_docs.reindex(QUARTERS)
    bi = pd.read_csv(ROOT / "results/rq1/burst_index_all_scopes.csv", usecols=["url", "subfield", "kl57_intervals", "kl2_intervals"], dtype={"subfield": str}, keep_default_na=False)
    bi = bi[bi.subfield == "all"].set_index("url")
    lab = pd.read_csv(ROOT / "results/rq1/concept_bursts_vetted.csv", usecols=["url", "takeoff"], keep_default_na=False).set_index("url")
    picks = ["Deep_learning", "Federated_learning", "Large_language_model", "Random_forest"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.8))
    x = np.arange(60)
    for ax, p in zip(axes, picks):
        u = "http://en.wikipedia.org/wiki/" + p
        y = glob.loc[u].to_numpy() / qd.to_numpy() * 1e4
        for col, key, lab_ in ((GREY, "kl2_intervals", "s = 2"), (ORANGE, "kl57_intervals", "s = 5.7")):
            for a, b, *_ in json.loads(bi.loc[u, key]):
                ax.axvspan(a, b + 1, color=col, alpha=.25 if col == GREY else .35, lw=0)
        ax.plot(x, y, color=BLUE, lw=1.4)
        t = lab.loc[u, "takeoff"]
        if t:
            ax.axvline(QUARTERS.index(t), color=INK, lw=.8, ls="--")
        ax.set_title(name(u))
        ax.set_xticks([0, 20, 40, 59], ["2010", "2015", "2020", "2024"])
    axes[0].set_ylabel("papers per 10,000")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(color=GREY, alpha=.4, label="Kleinberg burst, s = 2"), Patch(color=ORANGE, alpha=.5, label="Kleinberg burst, s = 5.7"), Line2D([], [], color=INK, ls="--", lw=.8, label="take-off")], loc="lower center", ncol=3, bbox_to_anchor=(.5, -.12))
    save(fig, "fig_rq1_series")


def onsets_fig():
    # (a) AI concepts per year by take-off and first whole-corpus burst; (b) Deep learning's share of all paper-concept
    # links per quarter with its base share, the s = 2 threshold (s-1)/ln s times the base share, take-off and burst.
    o = json.loads((ROOT / "webapp/rq1.json").read_text(encoding="utf8"))["onsetYears"]
    years = list(range(2011, 2025))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1, 1.15], "wspace": .3})
    for key, col, label in (("takeoff", BLUE, "take-off"), ("kl2", GREY, "first burst, s = 2"), ("kl57", ORANGE, "first burst, s = 5.7")):
        a1.plot(years, [o.get(key, {}).get(str(y), 0) for y in years], color=col, lw=1.6, marker="o", ms=2.5, label=label)
    a1.set_ylabel("AI concepts")
    a1.set_xticks(years[::2], [str(y) for y in years[::2]])
    a1.legend(loc="upper left")
    a1.set_title("(a) All AI concepts", loc="left")

    u = "http://en.wikipedia.org/wiki/Deep_learning"
    glob = pd.read_parquet(ROOT / "results/rq1/concept_series_vetted.parquet")[QUARTERS]
    d = np.round(glob.to_numpy()).sum(axis=0)  # the whole-corpus Kleinberg denominator of 20_burst_index.py
    r = np.round(glob.loc[u].to_numpy())
    share, base = 100 * r / d, 100 * r.sum() / d.sum()
    thr = base * (2 - 1) / np.log(2)
    bi = pd.read_csv(ROOT / "results/rq1/burst_index_all_scopes.csv", usecols=["url", "subfield", "kl2_intervals"], dtype={"subfield": str}, keep_default_na=False)
    iv = json.loads(bi[(bi.url == u) & (bi.subfield == "all")].kl2_intervals.iloc[0])
    t_off = QUARTERS.index(pd.read_csv(ROOT / "results/rq1/concept_bursts_vetted.csv", usecols=["url", "takeoff"], keep_default_na=False).set_index("url").takeoff[u])
    cross = int(np.argmax(share > base))
    top = share.max() * 1.04
    for b, e, *_ in iv:
        a2.axvspan(b - .5, e + .5, color=GREY, alpha=.25, lw=0)
    a2.text((iv[0][0] + iv[0][1]) / 2, top, "burst, s = 2", ha="center", va="bottom", fontsize=7, color=INK)
    a2.axhline(base, color=INK, lw=.8, ls="--")
    a2.axhline(thr, color=INK, lw=.8, ls=":")
    a2.text(1, base, "base share", va="bottom", fontsize=7, color=INK)
    a2.text(1, thr, "1.44 × base share", va="bottom", fontsize=7, color=INK)
    a2.axvline(t_off, color=BLUE, lw=1)
    a2.text(t_off - .8, top, "take-off", ha="right", va="bottom", fontsize=7, color=INK)
    a2.plot(np.arange(60), share, color=INK, lw=1.6)
    a2.plot([cross], [share[cross]], "o", ms=4, color=INK, mec="white", mew=.8)
    a2.annotate("passes base share", (cross, share[cross]), xytext=(cross + 4, share[cross] - .17), fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="-", lw=.6, color=INK))
    a2.set_ylim(0, share.max() * 1.18)
    a2.set_xlim(-.5, 59.5)
    a2.set_xticks(range(0, 60, 8), [QUARTERS[i][:4] for i in range(0, 60, 8)])
    a2.set_ylabel("share of paper–concept links (%)")
    a2.set_title("(b) Deep learning", loc="left")
    print(f"fig_rq1_onsets (b): base share {base:.3f}%, 1.44x {thr:.3f}%, take-off {QUARTERS[t_off]}, passes base {QUARTERS[cross]}, burst s=2 {[(QUARTERS[b], QUARTERS[e]) for b, e, *_ in iv]}")
    save(fig, "fig_rq1_onsets")


def ngram_fig():
    top = pd.read_csv(ROOT / "results/rq1_ngram/top_ngrams_kl57.csv", keep_default_na=False)
    tc = pd.read_csv(ROOT / "results/rq1_ngram/top_concepts_kl57.csv", keep_default_na=False)
    m = pd.read_csv(ROOT / "results/rq1_ngram/matched_concepts.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.1, 1]})
    cats = [("AI term", BLUE), ("writing style", ORANGE), ("metadata or noise", GREY), ("other", "#c9d1ce")]
    counts = top.manual_code.value_counts()
    left = 0
    for c, col in cats:
        v = int(counts.get(c, 0))
        a1.barh(1, v, left=left, color=col, height=.5)
        if v:
            a1.text(left + v / 2, 1, str(v), ha="center", va="center", color="white", fontsize=7.5)
        left += v
    ai_terms = top[top.manual_code == "AI term"].manual_concept.nunique()
    nai = int((tc.ai.astype(str) == "True").sum())
    a1.barh(0, nai, color=BLUE, height=.5)
    a1.barh(0, len(tc) - nai, left=nai, color="#c9d1ce", height=.5)
    a1.text(nai / 2, 0, str(nai), ha="center", va="center", color="white", fontsize=7.5)
    a1.text(nai + (len(tc) - nai) / 2, 0, str(len(tc) - nai), ha="center", va="center", fontsize=7.5)
    a1.set_yticks([0, 1], ["50 top concepts", "50 top n-grams"])
    a1.set_xlabel(f"Kleinberg s = 5.7, AI subfield (n-gram AI terms name {ai_terms} concepts)")
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=c, label=l) for l, c in cats], loc="upper center", bbox_to_anchor=(.5, -.32), ncol=4, fontsize=6.5)
    x, y = np.log10(m.concept_kl2 + 1), np.log10(m.ngram_kl2 + 1)
    a2.scatter(x, y, s=6, color=BLUE, alpha=.6, lw=0)
    lim = max(x.max(), y.max()) * 1.05
    a2.plot([0, lim], [0, lim], color=GREY, lw=.8, ls="--")
    a2.set_xlabel("concept burst score, s = 2 (log10 + 1)")
    a2.set_ylabel("n-gram burst score (log10 + 1)")
    a2.set_title(f"{len(m)} AI concepts matched by title")
    save(fig, "fig_rq1_ngram")


def judge_fig():
    f = ROOT / "results/rq1_judge/agreement.csv"
    if not f.exists():
        return
    a = pd.read_csv(f)
    measures = ["Kleinberg s=5.7", "Kleinberg s=2", "MACD 24/48/12", "MACD 6/16/7", "Total papers", "Late/early ratio", "Recency (take-off year)"]
    judges = [j for j in a.judge.unique() if j != "Majority (3 of 4)"] + ["Majority (3 of 4)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, task, title in zip(axes, ["names", "series"], ["Judges see concept names", "Judges see anonymous yearly series"]):
        sub = a[a.task == task]
        w = .8 / len(judges)
        for k, j in enumerate(judges):
            v = [sub[(sub.judge == j) & (sub.measure == mm)].agreement.mean() for mm in measures]
            ax.bar(np.arange(len(measures)) + (k - len(judges) / 2 + .5) * w, v, width=w, color=INK if j.startswith("Majority") else [BLUE, ORANGE, GREEN, GREY][k % 4], label=j.split(":")[0] if not j.startswith("Majority") else j)
        ax.axhline(.5, color=GREY, lw=.8, ls="--")
        ax.set_xticks(range(len(measures)), [mm.replace(" (take-off year)", "").replace("Kleinberg ", "KL ") for mm in measures], rotation=35, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of pairs agreeing")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=6.5)
    save(fig, "fig_rq1_judge")


def judge_matrix_fig():
    f = ROOT / "results/rq1_judge/agreement_matrix.csv"
    if not f.exists():
        return
    m = pd.read_csv(f)
    # Judges only; their agreement with burst measures and baselines is in fig_rq1_judge (appendix).
    short = {"gemma4": "Gemma 4", "gpt-oss": "gpt-oss", "llama3": "Llama 3", "qwen2.5": "Qwen2.5"}
    order = [o for o in dict.fromkeys(m.row) if o in short]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.7))
    for ax, task, title in zip(axes, ["names", "series"], ["Judges see concept names", "Judges see anonymous series"]):
        g = m[m.task == task]
        A = g.pivot(index="row", columns="col", values="agree").reindex(index=order, columns=order)
        K = g.pivot(index="row", columns="col", values="kappa").reindex(index=order, columns=order)
        arr = A.to_numpy(float)
        np.fill_diagonal(arr, np.nan)
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("white")
        ax.imshow(arr, cmap=cmap, vmin=.4, vmax=1)
        for i in range(len(order)):
            for j in range(len(order)):
                a_, k_ = A.iat[i, j], K.iat[i, j]
                if i != j and pd.notna(a_):
                    ax.text(j, i, f"{a_:.2f}\n{k_:.2f}" if pd.notna(k_) else f"{a_:.2f}", ha="center", va="center", fontsize=7, color="white" if a_ > .8 else INK)
        labels = [short[o] for o in order]
        ax.set_xticks(range(len(order)), labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(order)), labels if ax is axes[0] else [""] * len(order), fontsize=7)
        ax.set_title(title)
        for sp in ax.spines.values():
            sp.set_visible(False)
    save(fig, "fig_rq1_judge_matrix")


def event_fig():
    ev = pd.read_parquet(ROOT / "results/rq2/event_table.parquet")
    # Same measures and order as the matched before-after differences (did_results.csv); the non-CS share in percentage points.
    cols = [("eff_fields", "(a) Effective number of fields", 1), ("rare_fields", "(b) Size-adjusted breadth", 1), ("noncs_share", "(c) Non-CS share (pp)", 100)]
    g = ev.groupby("rel")
    m = g[[c for c, *_ in cols] + [c + "_ctrl" for c, *_ in cols]].mean()
    n = g[[c for c, *_ in cols] + [c + "_ctrl" for c, *_ in cols]].count()
    pre = m[(m.index >= -4) & (m.index <= -1)].mean()
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 2.75), sharex=True, gridspec_kw={"height_ratios": [1, .42], "hspace": .12, "wspace": .32})
    for k, (c, t, scale) in enumerate(cols):
        ax, an = axes[0, k], axes[1, k]
        for a in (ax, an):
            a.axvspan(-4.4, -.6, color="#eef1f0", lw=0, zorder=0)
            a.axvspan(3.6, 8.4, color="#eef1f0", lw=0, zorder=0)
            a.axvline(0, color=INK, lw=.8, ls="--", zorder=1)
        # Change from each group's own mean over T-4..T-1: descriptive group means over the concepts with a value in each quarter.
        for col, lab, s in ((BLUE, "focal concepts", c), (ORANGE, "matched controls", c + "_ctrl")):
            ax.plot(m.index, (m[s] - pre[s]) * scale, color=col, lw=1.6, marker="o", ms=2.2, label=lab, zorder=3)
            an.step(n.index, n[s], where="mid", color=col, lw=1.2, zorder=3)
            print(f"event {s}: n per quarter {n[s].min()}-{n[s].max()}; values {dict(((m[s] - pre[s]) * scale).round(3))}")
        ax.axhline(0, color=GREY, lw=.6, zorder=1)
        ax.set_title(t, loc="left")
        an.set_ylim(0, 200)
        an.set_yticks([0, 100, 200])
        an.set_xticks(range(-4, 9, 2))
        an.set_xlim(-4.4, 8.4)
        an.set_xlabel("quarters from take-off")
        an.grid(axis="y", color="#e3e8e6", lw=.6)
    axes[0, 0].set_ylabel("change from mean\nover T\u22124 to T\u22121")
    axes[1, 0].set_ylabel("concepts")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, -.15), ncol=2, fontsize=6.5)
    save(fig, "fig_rq2_event")


SHORT_FIELD = {"12": "Arts & Humanities", "13": "Biochemistry", "14": "Business", "17": "Computer Science", "18": "Decision Sciences", "19": "Earth Sciences",
               "20": "Economics", "21": "Energy", "22": "Engineering", "23": "Environmental Sci.", "25": "Materials Science", "26": "Mathematics", "27": "Medicine",
               "28": "Neuroscience", "31": "Physics", "32": "Psychology", "33": "Social Sciences", "36": "Health Professions", "11": "Agricultural Sci.", "16": "Chemistry",
               "35": "Dentistry", "15": "Chemical Eng.", "24": "Immunology", "29": "Nursing", "30": "Pharmacology", "34": "Veterinary"}
short_name = lambda s: s.replace("Reinforcement learning from human feedback", "RLHF").replace("Generative pre-trained transformer", "Generative pre-trained transf.").replace(" (deep learning)", "").replace(" (language model)", "").replace(" (machine learning)", " (ML)").replace(" (neural network)", "")


def fields_fig():
    o = pd.read_csv(ROOT / "results/rq2_burst/field_burst_order.csv", dtype={"Unnamed: 0": str}).rename(columns={"Unnamed: 0": "field"})
    up = pd.read_csv(ROOT / "results/rq2/field_entries.csv", dtype={"field": str})
    o["uptakes"] = o.field.map(up.groupby("field").size())
    cs = o[o.field == "17"].iloc[0]
    # The fields of the burst-uptake correlation in 21: 10+ concepts bursting and an uptake median (Computer Science has no uptake).
    o = o[(o.concepts_bursting >= 10) & o.uptake_median_lag.notna()]
    # Dumbbell: fields ordered by median uptake lag (earliest at the top); the bar joins uptake and first burst in each field.
    o = o.sort_values(["uptake_median_lag", "median_lag_from_takeoff", "field"], ascending=[False, False, False]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    y = np.arange(len(o))
    ax.axvline(cs.median_lag_from_takeoff, color=GREY, lw=.9, ls="--", zorder=1)
    ax.text(cs.median_lag_from_takeoff + .4, len(o) - .35, f"first burst in Computer Science\n(median, {cs.concepts_bursting:.0f} concepts)", fontsize=6, color=INK, va="bottom", ha="left")
    ax.hlines(y, o.uptake_median_lag, o.median_lag_from_takeoff, color="#c9d0ce", lw=2.2, zorder=2)
    ax.scatter(o.uptake_median_lag, y, s=26, facecolor="white", edgecolor=BLUE, lw=1.4, zorder=3, label="uptake")
    ax.scatter(o.median_lag_from_takeoff, y, s=26, color=ORANGE, lw=0, zorder=3, label="first burst in the field")
    ax.set_yticks(y, [SHORT_FIELD.get(f, FIELDS.get(f, f)) for f in o.field], fontsize=6.5)
    tr = ax.get_yaxis_transform()
    for i, r in o.iterrows():
        ax.text(1.06, i, f"{r.uptakes:.0f}", transform=tr, va="center", ha="right", fontsize=6, color=INK)
        ax.text(1.17, i, f"{r.concepts_bursting:.0f}", transform=tr, va="center", ha="right", fontsize=6, color=INK)
    ax.text(1.06, len(o) - .35, "uptakes", transform=tr, va="bottom", ha="right", fontsize=6, color=INK)
    ax.text(1.17, len(o) - .35, "bursts", transform=tr, va="bottom", ha="right", fontsize=6, color=INK)
    ax.set_xlim(0, 38)
    ax.set_ylim(-.7, len(o) + .9)
    ax.set_xlabel("median quarters after the concept's take-off")
    ax.grid(axis="x", color="#e3e8e6", lw=.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(.45, -.22), ncol=2, fontsize=6.5)
    print("fields", len(o), o[["field", "uptakes", "uptake_median_lag", "concepts_bursting", "median_lag_from_takeoff"]].to_dict("records"))
    save(fig, "fig_rq2_fields")


def coburst_null_fig():
    t = pd.read_csv(ROOT / "results/rq2_burst/coburst_null.csv")
    r = pd.read_parquet(ROOT / "results/rq2_burst/coburst_null_replicates.parquet")
    years = list(range(2019, 2025))
    # Observed co-burst edges divided by the mean of each null model (1 = as expected by chance); the bar beside each marker is
    # the 95% range of that null model on the same scale (replicate count / replicate mean). Colour and marker shape both
    # identify the null model. A year with fewer than two bursting concepts cannot have a co-burst edge and is marked not testable.
    nulls = (("rewire", "degree-preserving rewiring", BLUE, "o", "rewire_mean"),
             ("size", "burst labels shuffled within size quintiles", GREEN, "s", "size_mean"),
             ("labels", "random burst labels", ORANGE, "D", "labels_mean"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, gridspec_kw={"wspace": .08})
    for ax, key, title in zip(axes, ("kl57", "kl2"), ("(a) Strict setting, s = 5.7", "(b) Sensitive setting, s = 2")):
        d = t[(t.setting == key) & t.year.isin(years)].set_index("year").reindex(years)
        ax.axhline(1, color=INK, lw=.8, zorder=1)
        for j, (nl, lab, col, mk, mcol) in enumerate(nulls):
            g = r[(r.setting == key) & (r.null == nl)].groupby("year")["count"]
            mean = g.mean().reindex(years)
            # The replicate file must reproduce the table it belongs to (whose means are rounded to 2 decimals).
            assert np.allclose(mean, d[mcol], rtol=0, atol=.0051), f"{nl} replicates do not match coburst_null.csv"
            lo, hi = g.quantile(.025).reindex(years), g.quantile(.975).reindex(years)
            ok = ((d.bursting >= 2) & (mean > 0)).to_numpy()
            x = np.arange(len(years))[ok] + (j - 1) * .22
            ax.vlines(x, (lo / mean)[ok], (hi / mean)[ok], color=col, lw=2.2, alpha=.35, zorder=2)
            ax.scatter(x, (d.observed / mean)[ok], s=24, marker=mk, color=col, edgecolor="white", lw=.6, zorder=3, label=lab)
            print(key, nl, "ratio", dict(zip(np.array(years)[ok], (d.observed / mean)[ok].round(2))), "95% range", dict(zip(np.array(years)[ok], zip((lo / mean)[ok].round(2), (hi / mean)[ok].round(2)))))
        for i, yr in enumerate(years):
            if d.loc[yr, "bursting"] < 2:
                ax.text(i, 1.12, "not\ntestable", ha="center", va="bottom", fontsize=6, color=GREY)
        ax.set_xticks(range(len(years)), [f"{yr}\n{d.loc[yr, 'bursting']:.0f}/{d.loc[yr, 'concepts']:.0f}" for yr in years], fontsize=6.5)
        ax.set_xlim(-.6, len(years) - .4)
        ax.grid(axis="y", color="#e3e8e6", lw=.6)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
    axes[0].set_ylim(0, 3.5)
    axes[0].set_ylabel("observed co-burst edges\n\u00f7 mean expected by chance")
    axes[0].text(-.5, .93, "1 = as expected by chance", fontsize=6, color=INK, ha="left", va="top")
    # Second line of the year ticks: concepts bursting in the year / concepts in the yearly network.
    axes[0].text(-.7, -.115, "bursting/concepts", transform=axes[0].get_xaxis_transform(), fontsize=6, color=INK, ha="right", va="center")
    h, lab = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([], [], color=GREY, lw=2.2, alpha=.6))
    lab.append("95% range of the null model")
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(.5, -.2), ncol=2, fontsize=6.5)
    save(fig, "fig_coburst_null")


def _network_inputs():
    D = json.loads((ROOT / "webapp/data.json").read_text(encoding="utf8"))
    N = json.loads((ROOT / "webapp/networks.json").read_text(encoding="utf8"))
    B = json.loads((ROOT / "webapp/bursts.json").read_text(encoding="utf8"))
    ends = {}
    for c in D["concepts"]:
        if c["cluster"] is not None and c["endNonCs"] is not None:
            ends.setdefault(c["cluster"], []).append(c["endNonCs"])
    spread = max(ends, key=lambda k: np.mean(ends[k]))
    colour = {c["id"]: GREEN if c["cluster"] is None else ORANGE if c["cluster"] == spread else BLUE for c in D["concepts"]}
    names = {c["id"]: short_name(c["name"]) for c in D["concepts"]}
    pos = {k: np.array([v[0], 1 - v[1]]) for k, v in N["layout"].items()}
    return D, N, B, colour, names, pos


def _year_view(N, B, year, key):
    """Concepts shown in a year (at least 100 papers), links among them, and concepts with a Kleinberg burst (key = kl57 or kl2) overlapping the year."""
    yi = N["years"].index(year)
    a, b = (int(year) - 2010) * 4, (int(year) - 2010) * 4 + 3
    act = [u for u in (N["layout"] if LEGACY else sorted(N["layout"])) if N["ysizes"].get(u, [0] * 15)[yi] >= 100]
    ids = set(act)
    if key == "kl57":
        spans = lambda u: B["concepts"][u]["kl57"]
    else:
        spans = lambda u: [(s, e) for s, e, m, _ in B["concepts"][u]["overall"] if "kl2" in m]
    hot = {u for u in act if u in B["concepts"] and any(s <= b and e >= a for s, e, *_ in spans(u))}
    L = [l for l in N["links"][year] if l[0] in ids and l[1] in ids]
    if not LEGACY:
        L.sort(key=lambda l: (-l[2], l[0], l[1]))
    size = {u: N["ysizes"][u][yi] for u in act}
    return act, hot, L, size


def _draw_network(ax, act, hot, L, size, pos, colour, smax, dim=.3, lw=.4):
    for u, v, w in L:
        both = u in hot and v in hot
        ax.plot(*zip(pos[u], pos[v]), color=INK if both else GREY, lw=lw * 2 if both else lw, alpha=.75 if both else .35, zorder=1)
    for u in act:
        h = u in hot
        ax.scatter(*pos[u], s=6 + 120 * np.sqrt(size[u] / smax), color=colour.get(u, GREY), alpha=1 if h else dim, edgecolors=INK if h else "none", linewidths=.9, zorder=2)


def _labels(ax, fig, items, pos, others=(), fs=6, offset=(.0, .03)):
    """Place labels near their nodes without overlaps; a thin leader line joins a label that had to move.
    others: further nodes in view that labels should not cover."""
    if not items:
        return
    fig.canvas.draw()
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    sx, sy = (x1 - x0) / bb.width * fig.dpi / 72, (y1 - y0) / bb.height * fig.dpi / 72  # data units per point
    r = fig.canvas.get_renderer()
    size = []
    for _, t in items:
        e = ax.text(0, 0, t, fontsize=fs).get_window_extent(renderer=r)
        size.append(((e.width / fig.dpi * 72 + 3) * sx, (e.height / fig.dpi * 72 + 1.5) * sy))
    for txt in ax.texts[-len(items):]:
        txt.remove()
    nodes = [pos[u] for u, _ in items] + [pos[u] for u in others]
    p = place_labels([pos[u] for u, _ in items], size, nodes, (3.5 * sx, 3.5 * sy), ((x0, x1), (y0, y1)))
    for (u, t), q in zip(items, p):
        if q is None:
            print("label not placed:", t)
            continue
        # Leader line when the label sits beyond the first ring around its node.
        if abs(q[1] - pos[u][1]) > 12 * sy and abs(q[0] - pos[u][0]) > 4 * sx or abs(q[1] - pos[u][1]) > 16 * sy:
            ax.plot(*zip(pos[u], q), color=GREY, lw=.4, zorder=3)
        ax.text(*q, t, fontsize=fs, ha="center", va="center", color=INK, zorder=4,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=.8))


def _legend_handles(burst_label):
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="o", ls="", color=ORANGE, label="spreads beyond CS"), Line2D([], [], marker="o", ls="", color=BLUE, label="stays close to CS"),
            Line2D([], [], marker="o", ls="", color=GREEN, label="too recent to classify"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label=burst_label)]


NET_FILL, NET_EDGE = "#c9d1ce", "#b9c2bf"   # concepts without a burst, edges that are not co-burst edges


def _net_name(s):
    """Full concept names for the network figure; the longest ones on two lines, nothing truncated or abbreviated."""
    s = s.replace(" (deep learning)", "").replace(" (language model)", "").replace(" (machine learning)", "")
    two = {"Generative pre-trained transformer": "Generative pre-trained\ntransformer",
           "Reinforcement learning from human feedback": "Reinforcement learning\nfrom human feedback",
           "Physics-informed neural networks": "Physics-informed\nneural networks",
           "Artificial intelligence in healthcare": "Artificial intelligence\nin healthcare",
           "Multimodal sentiment analysis": "Multimodal\nsentiment analysis",
           "Convolutional neural network": "Convolutional\nneural network"}
    return two.get(s, s)


def _node_area(n, smax):
    # Marker area (points^2) grows with the square root of the papers, so the largest concepts do not hide the rest.
    return 5 + 150 * np.sqrt(n / smax)


def _place_net_labels(ax, fig, items, pos, area, hot, view, edges=(), avoid=(), pad=2.0):
    """Place labels next to their nodes. Hard rules: a label overlaps no other label, no leader line, no bursting
    node, no rectangle in avoid (data coordinates) and stays inside the panel; a context label (style key "context")
    also overlaps no other node. Among the free positions a label takes the one with the lowest cost: its distance from
    the node (times 1.6 when it needs a leader line), plus 18 and 1.5 per point of radius for each node without a burst
    that it covers, plus 25 for each bursting node nearer to the label than its own node, plus 6 for each co-burst edge
    and 2 for each other edge (edges: (u, v, is_co_burst)) that it crosses. A label whose text has a line break may also be set on one line. A label
    more than 6 points from its node gets a thin leader line. Labels are placed in the given order; when a bursting
    concept's label finds no position, it moves to the front and the placement is repeated (at most 8 times).
    Works in display points; returns the texts that found no position."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = 72 / fig.dpi
    to_pt = lambda p: np.asarray(ax.transData.transform(p)) * k
    inv = lambda v: ax.transData.inverted().transform(np.asarray(v) / k)
    bb = ax.get_window_extent()
    bx0, by0, bx1, by1 = bb.x0 * k + pad, bb.y0 * k + pad, bb.x1 * k - pad, bb.y1 * k - pad
    hot_d = [(*to_pt(pos[u]), np.sqrt(area[u]) / 2 + .8) for u in view if u in hot]
    cold_d = [(*to_pt(pos[u]), np.sqrt(area[u]) / 2 + .5) for u in view if u not in hot]
    rects = []
    for (x0, y0), (x1, y1) in avoid:
        (px0, py0), (px1, py1) = to_pt((x0, y0)), to_pt((x1, y1))
        rects.append(((px0 + px1) / 2, (py0 + py1) / 2, abs(px1 - px0) + 2, abs(py1 - py0) + 2))
    tt = np.linspace(0, 1, 20)[None, :, None]
    if edges:
        ep = np.array([[to_pt(pos[u]), to_pt(pos[v])] for u, v, _ in edges])
        esamp = ep[:, :1] + tt * (ep[:, 1:] - ep[:, :1])          # edges x samples x 2
        ew = np.array([6.0 if co else 2.0 for *_, co in edges])
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1), (2, 1), (-2, 1), (2, -1), (-2, -1), (1, 2), (-1, 2), (1, -2), (-1, -2)]
    dirs = [np.array(d) / np.hypot(*d) for d in dirs]
    hits_disc = lambda c, w, h, d: max(abs(d[0] - c[0]) - w / 2, 0) ** 2 + max(abs(d[1] - c[1]) - h / 2, 0) ** 2 < d[2] ** 2
    hits_rect = lambda c, w, h, b, m=.8: abs(c[0] - b[0]) < (w + b[2]) / 2 + m and abs(c[1] - b[1]) < (h + b[3]) / 2 + m

    def seg_hits_rect(p, q, b):
        s = p + np.linspace(0, 1, 32)[:, None] * (q - p)
        return bool(np.any((np.abs(s[:, 0] - b[0]) < b[2] / 2) & (np.abs(s[:, 1] - b[1]) < b[3] / 2)))

    sizes = {}
    for u, text, style in items:
        st = {x: y for x, y in style.items() if x != "context"}
        for variant in [text] + ([text.replace("\n", " ")] if "\n" in text else []):
            t = ax.text(0, 0, variant, linespacing=1.0, **st)
            e = t.get_window_extent(renderer=r)
            t.remove()
            sizes[variant, style["fontsize"]] = (e.width * k + 2.4, e.height * k + 1.2)

    def place(order):
        boxes, segs, done, missed = [], [], [], []
        for u, text, style in order:
            context = style.get("context", False)
            p = to_pt(pos[u])
            rad = np.sqrt(area[u]) / 2
            best = None
            for variant in [text] + ([text.replace("\n", " ")] if "\n" in text else []):
                w, h = sizes[variant, style["fontsize"]]
                for gap in (1.5, 4, 7) if context else (1.5, 4, 7, 10, 14, 19, 25, 32, 40, 50, 62, 76, 92):
                    for j, d in enumerate(dirs):
                        c = p + d * (rad + gap) + np.array([np.sign(round(d[0], 6)) * w / 2, np.sign(round(d[1], 6)) * h / 2])
                        cost = gap * (1.6 if gap > 6 else 1) + .3 * j
                        if best is not None and cost >= best[0]:
                            continue
                        if c[0] - w / 2 < bx0 or c[0] + w / 2 > bx1 or c[1] - h / 2 < by0 or c[1] + h / 2 > by1:
                            continue
                        if any(hits_rect(c, w, h, b) for b in boxes) or any(hits_rect(c, w, h, b, 0) for b in rects):
                            continue
                        if any(hits_disc(c, w, h, dd) for dd in hot_d):
                            continue
                        covered = [dd for dd in cold_d if hits_disc(c, w, h, dd)]
                        if covered and context:
                            continue
                        cost += sum(18 + 1.5 * dd[2] for dd in covered)
                        # A label nearer to another bursting node than to its own could be read as that node's label.
                        near = lambda dd: np.hypot(max(abs(dd[0] - c[0]) - w / 2, 0), max(abs(dd[1] - c[1]) - h / 2, 0)) - dd[2]
                        own = near((*p, rad))
                        cost += 25 * sum(near(dd) < own for dd in hot_d if np.hypot(dd[0] - p[0], dd[1] - p[1]) > 1)
                        if edges:
                            inside = (np.abs(esamp[..., 0] - c[0]) < w / 2) & (np.abs(esamp[..., 1] - c[1]) < h / 2)
                            cost += float(ew[inside.any(1)].sum())
                        if best is not None and cost >= best[0]:
                            continue
                        seg = None
                        if gap > 6:
                            q = np.clip(p, c - [w / 2, h / 2], c + [w / 2, h / 2])
                            seg = (p + (q - p) / max(np.hypot(*(q - p)), 1e-9) * rad, q)
                            if any(seg_hits_rect(*seg, b) for b in boxes) or any(seg_hits_rect(*seg, (*dd[:2], 2 * dd[2], 2 * dd[2])) for dd in hot_d if np.hypot(dd[0] - p[0], dd[1] - p[1]) > 1):
                                continue
                        if any(seg_hits_rect(s0, s1, (c[0], c[1], w + 1, h + 1)) for s0, s1 in segs):
                            continue
                        best = (cost, variant, (c[0], c[1], w, h), seg)
            if best is None:
                missed.append((u, text, style))
                continue
            boxes.append(best[2])
            if best[3] is not None:
                segs.append(best[3])
            done.append((u, style, *best[1:]))
        return done, missed

    order = list(items)
    for _ in range(8):
        done, missed = place(order)
        first = [it for it in missed if not it[2].get("context", False)]
        if not first:
            break
        order = first + [it for it in order if it not in first]
    for u, style, variant, box, seg in done:
        if seg is not None:
            ax.plot(*zip(inv(seg[0]), inv(seg[1])), color="#7d8784", lw=.5, zorder=3, solid_capstyle="butt")
        ax.text(*inv(box[:2]), variant, ha="center", va="center", zorder=4, linespacing=1.0,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=.85), **{x: y for x, y in style.items() if x != "context"})
    return [text for _, text, _ in missed]


def network_fig(year="2023"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    D, N, B, _, _, pos = _network_inputs()
    act, hot, L, size = _year_view(N, B, year, "kl57")
    full = {c["id"]: c["name"] for c in D["concepts"]}
    low = {u.rsplit("/", 1)[-1] for u in pd.read_csv(ROOT / "results/vetting/exclude_confirmed.csv").concept}
    co = [l for l in L if l[0] in hot and l[1] in hot]
    # The plotted network must be the one of the co-burst test (step 29).
    t = pd.read_csv(ROOT / "results/rq2_burst/coburst_null.csv").set_index(["setting", "year"]).loc[("kl57", int(year))]
    assert (len(act), len(L), len(hot), len(co)) == (t.concepts, t.links, t.bursting, t.observed), "network differs from coburst_null.csv"
    smax = max(size.values())
    area = {u: _node_area(size[u], smax) for u in act}
    label = lambda u: _net_name(full[u]) + ("*" if u in low else "")
    # Enlarged box: the largest group of bursting concepts joined by co-burst edges (ties by the sorted member ids).
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(sorted(hot))
    G.add_edges_from((u, v) for u, v, _ in co)
    groups = sorted((sorted(c) for c in nx.connected_components(G)), key=lambda c: (-len(c), c))
    group = groups[0]
    xy = np.array([pos[u] for u in group])
    lo, hi = xy.min(0) - .03, xy.max(0) + .03
    inside = lambda u: bool(np.all(pos[u] >= lo) and np.all(pos[u] <= hi))

    def draw(ax, nodes, lw):
        nodes = set(nodes)
        for u, v, w in L:
            if u in nodes and v in nodes and not (u in hot and v in hot):
                ax.plot(*zip(pos[u], pos[v]), color=NET_EDGE, lw=lw, zorder=1, solid_capstyle="round")
        for u, v, w in co:
            if u in nodes and v in nodes:
                ax.plot(*zip(pos[u], pos[v]), color=INK, lw=lw * 2.4, alpha=.8, zorder=1.5, solid_capstyle="round")
        cold = [u for u in sorted(nodes) if u not in hot]
        warm = sorted((u for u in nodes if u in hot), key=lambda u: (-size[u], u))   # small ones on top
        ax.scatter([pos[u][0] for u in cold], [pos[u][1] for u in cold], s=[area[u] for u in cold], color=NET_FILL, edgecolors="white", linewidths=.4, zorder=2)
        ax.scatter([pos[u][0] for u in warm], [pos[u][1] for u in warm], s=[area[u] for u in warm], color=ORANGE, edgecolors=INK, linewidths=.7, zorder=2.5)

    hot_style = dict(fontsize=6.2, color=INK)
    cold_style = dict(fontsize=5.8, color="#56625e", style="italic", context=True)
    fig = plt.figure(figsize=(7.2, 4.9))
    a1 = fig.add_axes([0.0, 0.08, 0.47, 0.86])
    a2 = fig.add_axes([0.48, 0.08, 0.52, 0.86])
    draw(a1, act, .45)
    a1.add_patch(Rectangle(lo, *(hi - lo), fill=False, ec=INK, lw=.6, ls=(0, (3, 2)), zorder=5))
    a1.set_xlim(-.03, 1.03)
    a1.set_ylim(-.04, 1.04)
    a1.set_axis_off()
    rank = lambda u: (-size[u], u)
    out_hot = [u for u in sorted(hot, key=rank) if not inside(u)]
    big_cold = [u for u in sorted(act, key=rank) if u not in hot and not inside(u)][:6]
    items1 = [(u, label(u), hot_style) for u in out_hot] + [(u, label(u), cold_style) for u in big_cold]
    miss1 = _place_net_labels(a1, fig, items1, pos, area, hot, act, [(u, v, u in hot and v in hot) for u, v, _ in L], avoid=[(lo, hi)])
    a1.set_title(f"(a) {year}: {len(act)} concepts, {len(L)} edges,\n{len(hot)} bursting concepts, {len(co)} co-burst edges", loc="left", fontsize=7.5, linespacing=1.15)
    # (b) the box, enlarged; the margin keeps labels of the outer nodes inside the panel.
    box = [u for u in act if inside(u)]
    draw(a2, box, .6)
    span = hi - lo
    a2.set_xlim(lo[0] - .22 * span[0], hi[0] + .22 * span[0])
    a2.set_ylim(lo[1] - .02 * span[1], hi[1] + .02 * span[1])
    a2.set_axis_off()
    a2.add_patch(Rectangle((0, 0), 1, 1, transform=a2.transAxes, fill=False, ec=INK, lw=.6, ls=(0, (3, 2)), zorder=0.5))
    in_hot = [u for u in sorted(box, key=rank) if u in hot]
    in_cold = [u for u in sorted(box, key=rank) if u not in hot][:4]
    items2 = [(u, label(u), hot_style) for u in in_hot] + [(u, label(u), cold_style) for u in in_cold]
    miss2 = _place_net_labels(a2, fig, items2, pos, area, hot, box, [(u, v, u in hot and v in hot) for u, v, _ in L if inside(u) and inside(v)], pad=4)
    n_group = sum(u in group and v in group for u, v, _ in co)
    a2.set_title(f"(b) the dashed box enlarged: the largest group of concepts\njoined by co-burst edges ({len(group)} concepts, {n_group} co-burst edges)", loc="left", fontsize=7.5, linespacing=1.15)
    # Every bursting concept must carry a label; context labels may be dropped for lack of space.
    lost = [x for x in miss1 + miss2 if any(x == label(u) for u in hot)]
    assert not lost, f"bursting concepts without a label: {lost}"
    sizes = (100, 1000, 10000)
    handles = [Line2D([], [], marker="o", ls="", ms=6, mfc=ORANGE, mec=INK, mew=.7, label=f"bursting in {year} (Kleinberg, s = 5.7)"),
               Line2D([], [], marker="o", ls="", ms=6, mfc=NET_FILL, mec="white", label=f"not bursting in {year}"),
               Line2D([], [], color=INK, lw=1.1, alpha=.8, label="co-burst edge"),
               Line2D([], [], color=NET_EDGE, lw=.8, label="other edge")]
    handles += [Line2D([], [], marker="o", ls="", ms=np.sqrt(_node_area(s, smax)), mfc=NET_FILL, mec="#8d9894", mew=.5, label=f"{s:,} papers") for s in sizes]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 0.0), ncol=7, fontsize=6.3, handletextpad=.3, columnspacing=1.2)
    fig.text(.5, -.012, "* concept with confirmed low link precision", ha="center", va="top", fontsize=6.3, color=INK)
    n, h = len(act), len(hot)
    print(f"network {year}: {n} concepts, {len(L)} edges, {h} bursting, {len(co)} co-burst edges ({len(L) * h * (h - 1) / (n * (n - 1)):.1f} expected under random labels); "
          f"panel b: {len(box)} concepts, {sum(u in hot for u in box)} bursting; labels a: {[x for _, x, _ in items1 if x not in miss1]}; labels b: {[x for _, x, _ in items2 if x not in miss2]}; "
          f"not placed: {miss1 + miss2}; confirmed low precision in network: {sorted(low & set(act))}, labelled: {sorted(u for u, x, _ in items1 + items2 if u in low and x not in miss1 + miss2)}; "
          f"node papers min {min(size.values())} max {smax}; co-burst groups (concepts, edges): {[(len(g), sum(u in g and v in g for u, v, _ in co)) for g in groups]}; "
          f"box: {len(box)} concepts, {sum(u in hot for u in box)} bursting, bursting outside the largest group: {sorted(u for u in box if u in hot and u not in group)}")
    save(fig, "fig_rq2_network")


def app_networks_fig(years=("2016", "2019", "2022", "2024")):
    D, N, B, colour, names, pos = _network_inputs()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0))
    smax = max(N["ysizes"][u][N["years"].index(y)] for u in N["layout"] for y in years)
    rows = []
    for ax, y in zip(axes.flat, years):
        act, _, L, size = _year_view(N, B, y, "kl57")
        yi = N["years"].index(y)
        # Concepts that reach 100 papers in this year for the first time.
        new = {u for u in act if max(N["ysizes"][u][:yi]) < 100}
        _draw_network(ax, act, new, L, size, pos, colour, smax)
        ax.set_xlim(-.03, 1.03)
        ax.set_ylim(-.03, 1.06)
        ax.set_axis_off()
        rank = (lambda u: -size[u]) if LEGACY else (lambda u: (-size[u], u))
        _labels(ax, fig, [(u, names[u]) for u in sorted(new, key=rank)][:9], pos, others=new if LEGACY else sorted(new), fs=5.5)
        rows.append((y, len(act), len(L), len(new)))
        ax.set_title(f"{y}: {len(act)} concepts, {len(L)} links, {len(new)} new", loc="left", fontsize=7.5)
    print("yearly networks", rows)
    fig.legend(handles=_legend_handles("new in the network this year"), loc="lower center", bbox_to_anchor=(.5, -.01), ncol=4, fontsize=6.5)
    fig.tight_layout(rect=(0, .03, 1, 1))
    save(fig, "fig_app_networks")


def app_ego_fig(picks=(("Deep_learning", ("2014", "2018", "2023")), ("Federated_learning", ("2019", "2021", "2024")), ("Large_language_model", ("2022", "2023", "2024")))):
    N = json.loads((ROOT / "webapp/networks.json").read_text(encoding="utf8"))
    gcol = {0: BLUE, 1: GREY, 2: ORANGE}
    fig, axes = plt.subplots(len(picks), 3, figsize=(7.2, 6.6))
    for row, (cid, years) in zip(axes, picks):
        for ax, y in zip(row, years):
            e = N["ego"][cid][y]
            nodes, edges = e["nodes"], e["edges"]
            k = len(nodes)
            # The ring position is the neighbour rank, which 14 writes as (co-occurrence desc, neighbour id).
            if not LEGACY and any(a[1] < b[1] for a, b in zip(nodes, nodes[1:])):
                raise ValueError(f"ego neighbours of {cid} {y} are not in rank order")
            # Neighbours on a ring in order of decreasing co-occurrence with the focal concept, clockwise from the top;
            # the half-step offset keeps labels off the vertical axis, where they would collide.
            ang = np.pi / 2 - 2 * np.pi * (np.arange(k) + .5) / k
            xy = np.c_[1.15 * np.cos(ang), .95 * np.sin(ang)]
            nmax = max(n for _, n, *_ in nodes)
            for (_, n, *_), p in zip(nodes, xy):
                ax.plot([0, p[0]], [0, p[1]], color=GREY, lw=.3 + 2.2 * n / nmax, alpha=.55, zorder=1, solid_capstyle="round")
            wmax = max([w for *_, w in edges] or [1])
            for i, j, w in edges:
                ax.plot(*zip(xy[i], xy[j]), color=INK, lw=.3 + 1.6 * w / wmax, alpha=.6, zorder=1)
            for (nm, n, g, _), p, a in zip(nodes, xy, ang):
                ax.scatter(*p, s=10 + 70 * np.sqrt(n / nmax), color=gcol[g], zorder=2, lw=0)
                t = short_name(nm)
                t = t if len(t) <= 21 else t[:20] + "."
                c, s = np.cos(a), np.sin(a)
                ax.text(p[0] + .12 * np.sign(c), p[1] + .04 * s, t, fontsize=5.2, ha="left" if c > 0 else "right", va="center", color=INK)
            ax.scatter(0, 0, s=110, color=INK, zorder=3)
            ax.set_xlim(-2.75, 2.75)
            ax.set_ylim(-1.12, 1.12)
            ax.set_axis_off()
            ax.set_title(f"{name(cid)}, {y}", fontsize=7.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK, ms=7, label="focal concept"), Line2D([], [], marker="o", ls="", color=BLUE, label="AI concept"),
                        Line2D([], [], marker="o", ls="", color=GREY, label="other, mostly used in CS"), Line2D([], [], marker="o", ls="", color=ORANGE, label="other, mostly used outside CS")],
               loc="lower center", bbox_to_anchor=(.5, 0), ncol=4, fontsize=6.5)
    fig.tight_layout(rect=(0, .03, 1, 1), h_pad=.2, w_pad=.2)
    save(fig, "fig_app_ego")


def app_cascades_fig(picks=("Deep_learning", "Generative_adversarial_network", "Federated_learning", "Large_language_model")):
    B = json.loads((ROOT / "webapp/bursts.json").read_text(encoding="utf8"))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for ax, cid in zip(axes.flat, picks):
        c = B["concepts"][cid]
        # One row per field; each subfield episode is drawn translucent, so darker stretches have several subfields bursting.
        per, subs = {}, {}
        for sub, s, e, m, n in c["subs"]:
            f = B["subfields"][sub][1]
            per.setdefault(f, []).append((s, e, n))
            subs.setdefault(f, set()).add(sub)
        rows = sorted(per.items(), key=lambda kv: (min(s for s, _, _ in kv[1]), kv[0] != "17"))
        for i, (f, spans) in enumerate(rows):
            for s, e, n in spans:
                ax.plot([s, e + 1], [i, i], color=BLUE if f == "17" else ORANGE, lw=3.2, alpha=.45, solid_capstyle="butt")
            ax.scatter(min(s for s, _, _ in spans), i, s=9, color=BLUE if f == "17" else ORANGE, zorder=3, lw=0)
        for s, e, m, _ in c["overall"]:
            ax.axvspan(s, e + 1, color=GREY, alpha=.15, lw=0)
        if c["takeoff"]:
            ax.axvline(QUARTERS.index(c["takeoff"]), color=INK, lw=.8, ls="--")
        ax.set_yticks(range(len(rows)), [f"{SHORT_FIELD.get(f, f)} ({len(subs[f])})" for f, _ in rows], fontsize=5.5)
        ax.invert_yaxis()
        ax.set_xlim(16, 60)
        ax.set_xticks([16, 24, 32, 40, 48, 56], ["2014", "2016", "2018", "2020", "2022", "2024"])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e3e8e6", lw=.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{name(cid)}: bursts in {sum(len(v) for v in subs.values())} subfields of {len(per)} fields", loc="left", fontsize=7)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=3, alpha=.6, label="subfield burst, Computer Science"), Line2D([], [], color=ORANGE, lw=3, alpha=.6, label="subfield burst, other field"),
                        Patch(color=GREY, alpha=.3, label="burst in the whole corpus"), Line2D([], [], color=INK, ls="--", lw=.8, label="take-off")],
               loc="lower center", bbox_to_anchor=(.5, 0), ncol=4, fontsize=6.5)
    fig.tight_layout(rect=(0, .04, 1, 1))
    save(fig, "fig_app_cascades")


def app_precedence_fig():
    p = pd.read_csv(ROOT / "results/rq2_burst/field_burst_precedence.csv", dtype={"source": str, "target": str})
    o = pd.read_csv(ROOT / "results/rq2_burst/field_burst_order.csv", dtype={"Unnamed: 0": str}).rename(columns={"Unnamed: 0": "field"})
    if LEGACY:
        o = o.sort_values("median_lag_from_takeoff")
    else:
        # Ties at the median lag are frequent; break them as 21 orders the CSV (more concepts first), then by field id.
        o = o.sort_values(["median_lag_from_takeoff", "concepts_bursting", "field"], ascending=[True, False, True], kind="mergesort")
    order = [f for f in o.field if f in set(p.source) | set(p.target)]
    k = len(order)
    M = np.full((k, k), np.nan)
    sig = np.zeros((k, k), bool)
    idx = {f: i for i, f in enumerate(order)}
    for r in p.itertuples():
        i, j = idx[r.source], idx[r.target]
        M[i, j], M[j, i] = r.net, -r.net
        sig[i, j] = r.q_bh < .05
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    lim = np.nanmax(np.abs(M))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ii, jj = np.where(sig)
    ax.scatter(jj, ii, s=5, color=INK, marker="o", lw=0)
    labels = [SHORT_FIELD.get(f, f) for f in order]
    ax.set_xticks(range(k), labels, rotation=55, ha="right", fontsize=6)
    ax.set_yticks(range(k), labels, fontsize=6)
    ax.set_xlabel("field that bursts later")
    ax.set_ylabel("field that bursts first")
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=.7)
    cb.set_label("net number of concepts bursting first in the row field", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    save(fig, "fig_app_precedence")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    tikz_figs()
    series_fig()
    onsets_fig()
    ngram_fig()
    judge_fig()
    judge_matrix_fig()
    event_fig()
    fields_fig()
    coburst_null_fig()
    network_fig()
    app_networks_fig()
    app_ego_fig()
    app_cascades_fig()
    app_precedence_fig()
    print(sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
