"""Burst layer of the temporal knowledge graph, and burst cascades across fields.

Layer 1, burst episodes: each concept stays one node. Its Kleinberg bursts (s = 2 and s = 5.7, from
20_burst_index.py) in a scope (all of science or one subfield) are merged into episodes where they overlap or
touch, so one surge is one event however many settings find it. Each episode records which settings found it,
their weights, whether the concept's strongest MACD run overlaps it, its papers and peak quarter.

Layer 2, burst cascades: for each AI concept, the first episode with at least MIN_EPISODE_PAPERS papers in each field (earliest over the
field's subfields). Field precedence counts how often field A bursts strictly before field B on the same
concept, tested by shuffling onset times within concept (as in 12_rq2_diffusion.py, but with computer science
included). The same is done for subfields with enough bursting AI concepts.

Snapshots: per year, whether AI concepts bursting at the same time are more strongly linked to each other
(cosine weight) than to other AI concepts.

Writes data_processed/burst/ (concepts, burst_episodes, subfields; assembled into the graph by 23) and results/rq2_burst/; co-burst links are
flagged on the co-occurrence edges by 23_build_kg.py.

Subfield series follow SUBFIELD_MODE as in 20_burst_index.py: "all" (every subfield of any of a paper's
topics) or "primary" (default; the definition of the article); the mode must match the burst index's burst_index_meta.json.
Under "all" the burst-versus-uptake comparison mixes definitions: bursts use the subfield mode, uptake (field entries from
RQ2) uses each paper's primary field; the log and summary.json say so. Subfield names and fields come from
code/openalex_hierarchy.csv. Permutation p-values are (b + 1) / (B + 1); LEGACY_PVAL=1 restores b / B.

Sensitivity runs set BURST_OUT (results/robustness_burst/<name>; graph files and snapshots are then not
written) and any of: CORPUS (corpus variant), BURST_INDEX (folder with burst_index_all_scopes.csv),
BURST_RQ2 (RQ2 results to compare uptake with), BURST_MIN_EP, BURST_SETTING (both, kl57 or kl2),
BURST_MIN_SUB, BURST_AI_UNION=1.
"""
import os
import json
import urllib.parse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
CORPUS = os.environ.get("CORPUS", "")
SUFFIX = "_" + CORPUS if CORPUS else ""
G = (ROOT / ("data_processed/graph" + SUFFIX)).as_posix()
RQ1 = ROOT / ("results/rq1" + SUFFIX)
INDEX = Path(os.environ.get("BURST_INDEX", RQ1))
RQ2 = Path(os.environ.get("BURST_RQ2", ROOT / "results/rq2"))
VARIANT = os.environ.get("BURST_OUT", "")
KG = ROOT / "data_processed/burst"
OUT = ROOT / "results/robustness_burst" / VARIANT if VARIANT else ROOT / "results/rq2_burst"
SETTING = os.environ.get("BURST_SETTING", "both")
AI_UNION = os.environ.get("BURST_AI_UNION") == "1"
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
QI = {q: i for i, q in enumerate(QUARTERS)}
CS = "17"
MIN_SUB_CONCEPTS = int(os.environ.get("BURST_MIN_SUB", 30))
MIN_EPISODE_PAPERS = int(os.environ.get("BURST_MIN_EP", 10))  # cascades only; thinner episodes stay in the graph with their paper count
MIN_PAIR = 5
N_PERM = 1000
RNG = np.random.default_rng(42)
LEGACY_PVAL = os.environ.get("LEGACY_PVAL") == "1"
SUBFIELD_MODE = os.environ.get("SUBFIELD_MODE", "primary")
if SUBFIELD_MODE not in ("all", "primary"):
    raise SystemExit(f"SUBFIELD_MODE must be 'all' or 'primary', not {SUBFIELD_MODE!r}")
SUBFIELD_TABLE = "concept_subfield_quarter_all" if SUBFIELD_MODE == "all" else "concept_subfield_quarter"
COMPARISON_LABEL = ("bursts: all-topic subfields; uptake: primary field" if SUBFIELD_MODE == "all"
                    else "bursts: primary subfields; uptake: primary field")
HIERARCHY = pd.read_csv(ROOT / "code/openalex_hierarchy.csv", dtype=str, keep_default_na=False)
FIELDS = dict(zip(HIERARCHY.field, HIERARCHY.field_name))
# Semantic trajectory labels from 12 (focal_concepts_summary.csv, column trajectory_type) and their display names.
TRAJECTORY = {"close": "stays close to CS", "spread": "spreads early and broadly"}
name = lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " ")


def episodes(kl2, kl57, macd):
    """Merge overlapping or touching Kleinberg intervals into episodes. Intervals may lack weights (older index)."""
    kl2 = kl2 if SETTING != "kl57" else []
    kl57 = kl57 if SETTING != "kl2" else []
    items = sorted([(iv[0], iv[1], iv[2] if len(iv) > 2 else 0.0, "kl2") for iv in kl2] + [(iv[0], iv[1], iv[2] if len(iv) > 2 else 0.0, "kl57") for iv in kl57])
    out = []
    for a, b, w, m in items:
        if out and a <= out[-1]["end"] + 1:
            e = out[-1]
            e["end"] = max(e["end"], b)
        else:
            e = {"start": a, "end": b, "kl2_weight": 0.0, "kl57_weight": 0.0, "found": set()}
            out.append(e)
        e[m + "_weight"] += w
        e["found"].add(m)
    for e in out:
        found = e.pop("found")
        e["methods"] = "+".join(m for m in ("kl57", "kl2") if m in found)
        e["macd_overlap"] = any(a <= e["end"] and b >= e["start"] for a, b in macd)
    return out


def precedence(M, labels):
    """Net count of 'row bursts strictly before column' over concepts, with a within-concept shuffle test."""
    def net(m):
        a = np.nan_to_num((m[:, :, None] < m[:, None, :]).sum(axis=0).astype(float))
        return a - a.T

    obs = net(M)
    perms = np.zeros((N_PERM,) + obs.shape)
    rows = [np.where(np.isfinite(v))[0] for v in M]
    for b in range(N_PERM):
        pm = M.copy()
        for i, ok in enumerate(rows):
            pm[i, ok] = RNG.permutation(pm[i, ok])
        perms[b] = net(pm)
    z = (obs - perms.mean(axis=0)) / np.maximum(perms.std(axis=0), 1e-9)
    b = (np.abs(perms) >= np.abs(obs)).sum(axis=0)
    p = b / N_PERM if LEGACY_PVAL else (b + 1) / (N_PERM + 1)
    e = pd.DataFrame([dict(source=labels[i], target=labels[j], net=obs[i, j], z=z[i, j], p=p[i, j])
                      for i in range(len(labels)) for j in range(len(labels)) if obs[i, j] > 0],
                     columns=["source", "target", "net", "z", "p"]).sort_values("p")  # columns kept when no pair has a positive net
    m = len(e)
    e["q_bh"] = (e.p * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1)
    return e


def main():
    if not VARIANT:
        KG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads TO 16")
    lab = pd.read_csv(RQ1 / "concept_bursts_vetted.csv", usecols=["url", "ai_agreed", "ai_union", "takeoff"], keep_default_na=False)
    ai = set(lab[lab["ai_union" if AI_UNION else "ai_agreed"].astype(str) == "True"].url)
    takeoff = {u: t for u, t in zip(lab.url, lab.takeoff) if t}
    summary = pd.read_csv(RQ2 / "focal_concepts_summary.csv", keep_default_na=False, na_values=[""])
    takeoff.update({u: t for u, t in zip(summary.url, summary.takeoff) if isinstance(t, str) and t})
    if "trajectory_type" in summary.columns:
        trajectory = {u: TRAJECTORY.get(t) for u, t in zip(summary.url, summary.trajectory_type) if isinstance(t, str)}
    else:  # older RQ2 output without semantic labels: cluster 0 stays close, cluster 1 spreads (as published)
        trajectory = {u: {0.0: TRAJECTORY["close"], 1.0: TRAJECTORY["spread"]}.get(c) for u, c in zip(summary.url, summary.cluster)}
        print("focal_concepts_summary.csv has no trajectory_type column; assuming cluster 0 = close, 1 = spread")
    sub_field = dict(zip(HIERARCHY.subfield, HIERARCHY.field))
    sub_name = dict(zip(HIERARCHY.subfield, HIERARCHY.subfield_name))

    meta_path = INDEX / "burst_index_meta.json"
    if meta_path.exists():
        index_mode = json.loads(meta_path.read_text())["subfield_mode"]
        if index_mode != SUBFIELD_MODE:
            raise SystemExit(f"burst index {INDEX} was built with SUBFIELD_MODE={index_mode}, this run uses {SUBFIELD_MODE}")
    else:
        print(f"WARNING: {meta_path} missing; the burst index's subfield mode is not recorded, assuming {SUBFIELD_MODE}")
    print(f"Subfield mode {SUBFIELD_MODE} ({SUBFIELD_TABLE}); {COMPARISON_LABEL}")

    # Layer 1: burst episodes per concept and scope.
    bi = pd.read_csv(INDEX / "burst_index_all_scopes.csv", dtype={"subfield": str}, keep_default_na=False)
    scopes = sorted(set(bi.subfield) - {"all"})
    unknown = [k for k in scopes if k not in sub_field]
    if unknown:
        raise SystemExit(f"burst index subfields missing from code/openalex_hierarchy.csv: {unknown[:10]}")
    bi = bi[(bi.kl2 > 0) | (bi.kl57 > 0)]
    glob = pd.read_parquet(RQ1 / "concept_series_vetted.parquet")[QUARTERS]
    con.register("want", bi[bi.subfield != "all"][["url", "subfield"]])
    sub = con.execute(f"""SELECT c.concept, c.subfield, c.quarter, c.n FROM '{G}/{SUBFIELD_TABLE}.parquet' c
        JOIN want w ON c.concept = w.url AND c.subfield = w.subfield""").fetchdf()
    series = {}
    for (u, s), g in sub.groupby(["concept", "subfield"]):
        v = np.zeros(60)
        v[g.quarter.map(QI).to_numpy()] = g.n.to_numpy()
        series[(u, s)] = v
    rows = []
    for r in bi.itertuples():
        v = glob.loc[r.url].to_numpy() if r.subfield == "all" else series[(r.url, r.subfield)]
        for e in episodes(json.loads(r.kl2_intervals), json.loads(r.kl57_intervals), json.loads(r.macd_interval)):
            seg = v[e["start"]:e["end"] + 1]
            rows.append(dict(concept=r.url, scope=r.subfield, field="all" if r.subfield == "all" else sub_field[r.subfield],
                             start=QUARTERS[e["start"]], end=QUARTERS[e["end"]], start_i=e["start"], end_i=e["end"],
                             kl57_weight=round(e["kl57_weight"], 3), kl2_weight=round(e["kl2_weight"], 3), methods=e["methods"],
                             macd_overlap=e["macd_overlap"], papers=int(round(seg.sum())), peak_quarter=QUARTERS[e["start"] + int(seg.argmax())],
                             ai=r.url in ai))
    ep = pd.DataFrame(rows)
    ep.insert(0, "episode_id", ep.concept + "|" + ep.scope + "|" + ep.start)
    assert ep.episode_id.is_unique
    if not VARIANT:
        ep.drop(columns=["start_i", "end_i"]).to_parquet(KG / "burst_episodes.parquet", index=False)

    # Concept nodes carry burst summaries as properties, so bursty concepts are not duplicated.
    ov = ep[ep.scope == "all"].sort_values("start")
    sb = ep[ep.scope != "all"].sort_values("start")
    totals = glob.sum(axis=1)
    strongest = ov.loc[ov.groupby("concept").kl2_weight.idxmax()].set_index("concept") if len(ov) else ov
    first_sub = sb.groupby("concept").first()
    cn = pd.DataFrame({"concept": glob.index, "name": [name(u) for u in glob.index], "ai": glob.index.isin(ai), "papers": totals.round().astype(int).to_numpy(),
                       "takeoff": [takeoff.get(u, "") for u in glob.index]})
    cn["bursty"] = cn.concept.isin(ov.concept)
    cn["bursty_s57"] = cn.concept.isin(ov[ov.kl57_weight > 0].concept)
    cn["n_episodes"] = cn.concept.map(ov.groupby("concept").size()).fillna(0).astype(int)
    cn["first_burst"] = cn.concept.map(ov.groupby("concept").start.first()).fillna("")
    cn["strongest_burst"] = cn.concept.map(strongest.start + "-" + strongest.end).fillna("")
    cn["n_subfields_bursting"] = cn.concept.map(sb.groupby("concept").scope.nunique()).fillna(0).astype(int)
    cn["n_fields_bursting"] = cn.concept.map(sb.groupby("concept").field.nunique()).fillna(0).astype(int)
    cn["first_subfield_burst"] = cn.concept.map(first_sub.scope).fillna("")
    cn["first_subfield_burst_start"] = cn.concept.map(first_sub.start).fillna("")
    if not VARIANT:
        cn.to_parquet(KG / "concepts.parquet", index=False)
        pd.DataFrame([{"subfield": k, "name": sub_name[k], "field": sub_field[k], "field_name": FIELDS[sub_field[k]]} for k in scopes]).to_parquet(KG / "subfields.parquet", index=False)
    print(f"episodes {len(ep)} (overall {len(ov)}, subfield {len(sb)}); concepts {len(cn)}, bursty overall {cn.bursty.sum()}, at s=5.7 {cn.bursty_s57.sum()}")
    print("episodes found by both settings", round((ep.methods == "kl57+kl2").mean(), 3), "with MACD overlap", round(ep.macd_overlap.mean(), 3))
    a = cn[cn.ai]
    print(f"AI concepts {len(a)}: bursty overall {a.bursty.sum()}, bursting in any subfield {(a.n_subfields_bursting > 0).sum()}, "
          f"median subfields {a[a.n_subfields_bursting > 0].n_subfields_bursting.median()}, median fields {a[a.n_fields_bursting > 0].n_fields_bursting.median()}")

    # Layer 2: cascades across fields and subfields for AI concepts.
    sa = sb[sb.ai & (sb.papers >= MIN_EPISODE_PAPERS)]
    print(f"\nCascade episodes: {len(sa)} of {sb.ai.sum()} AI subfield episodes have {MIN_EPISODE_PAPERS}+ papers")
    onset_f = sa.groupby(["concept", "field"]).start_i.min().unstack()
    onset_f = onset_f[onset_f.notna().sum(axis=1) >= 2]
    fields = sorted(onset_f.columns)
    edges = precedence(onset_f[fields].to_numpy(float), fields)
    edges["source_name"] = edges.source.map(FIELDS)
    edges["target_name"] = edges.target.map(FIELDS)
    edges.to_csv(OUT / "field_burst_precedence.csv", index=False)
    sig = edges[edges.q_bh < 0.05]
    bal = (sig.groupby("source").size().reindex(fields, fill_value=0) - sig.groupby("target").size().reindex(fields, fill_value=0))
    print(f"\nField cascades from {len(onset_f)} AI concepts bursting in 2+ fields; significant edges {len(sig)} of {len(edges)}")

    first = onset_f.min(axis=1)
    has_cs = onset_f[CS].notna()
    cs_first = (onset_f[CS] == first) & has_cs
    cs_only_first = cs_first & ((onset_f.eq(first, axis=0)).sum(axis=1) == 1)
    print(f"CS bursts at all: {has_cs.sum()}; CS first or tied {cs_first.sum()}, CS strictly first {cs_only_first.sum()}")
    firsts = onset_f.eq(first, axis=0).sum().sort_values(ascending=False)
    print("Field bursting first (ties count for each):", {FIELDS[k]: int(v) for k, v in firsts.head(8).items()})

    to = pd.Series({u: QI[takeoff[u]] for u in onset_f.index if u in takeoff})
    rel_to = onset_f.loc[to.index].sub(to, axis=0)
    rel_cs = onset_f[has_cs].sub(onset_f[has_cs][CS], axis=0)
    entries = pd.read_csv(RQ2 / "field_entries.csv", dtype={"field": str})
    entry_med = entries.groupby("field").lag.median()
    order = pd.DataFrame({"field_name": [FIELDS[f] for f in fields], "concepts_bursting": onset_f.notna().sum().to_numpy(),
                          "median_lag_from_takeoff": rel_to.median().to_numpy(), "median_lag_from_cs_burst": rel_cs.median().to_numpy(),
                          "net_precedence": bal.to_numpy(), "uptake_median_lag": entry_med.reindex(fields).to_numpy()}, index=fields)
    order = order.sort_values(["median_lag_from_takeoff", "concepts_bursting"], ascending=[True, False])
    order.to_csv(OUT / "field_burst_order.csv")
    print(order.round(1).to_string())
    both = order[(order.concepts_bursting >= 10) & order.uptake_median_lag.notna()]
    rho = spearmanr(both.median_lag_from_takeoff, both.uptake_median_lag)
    print(f"Burst order vs uptake order across {len(both)} fields with 10+ concepts ({COMPARISON_LABEL}): Spearman {rho.correlation:.2f} (p {rho.pvalue:.3f})")

    # Does a field's burst come before or after the concept's sustained uptake in that field?
    entries["entry_q"] = [QI[takeoff[u]] + l if u in takeoff else np.nan for u, l in zip(entries.url, entries.lag)]
    m = entries.merge(sa.groupby(["concept", "field"]).start_i.min().rename("burst_q").reset_index(), left_on=["url", "field"], right_on=["concept", "field"])
    d = m.burst_q - m.entry_q
    print(f"Burst minus uptake in the same field, {len(m)} concept-field pairs: median {d.median():.0f} quarters; "
          f"burst before uptake {(d < 0).mean():.2f}, same quarter {(d == 0).mean():.2f}, after {(d > 0).mean():.2f}")
    no_burst = entries.merge(m[["url", "field"]], how="left", indicator=True)
    print(f"Concept-field uptakes without any burst in that field: {(no_burst._merge == 'left_only').mean():.2f}")
    summary = dict(cascade_concepts=int(len(onset_f)), cs_any=int(has_cs.sum()), cs_first_or_tied=int(cs_first.sum()), cs_strictly_first=int(cs_only_first.sum()),
                   field_sig=int(len(sig)), field_tests=int(len(edges)), rho_burst_uptake=round(float(rho.correlation), 2), rho_fields=int(len(both)),
                   pairs=int(len(m)), burst_before_uptake=round(float((d < 0).mean()), 2), burst_same=round(float((d == 0).mean()), 2), burst_after_uptake=round(float((d > 0).mean()), 2),
                   uptake_without_burst=round(float((no_burst._merge == 'left_only').mean()), 2), min_episode_papers=MIN_EPISODE_PAPERS,
                   subfield_mode=SUBFIELD_MODE, burst_uptake_comparison=COMPARISON_LABEL,
                   rho_burst_uptake_exact=float(rho.correlation), p_burst_uptake_exact=float(rho.pvalue), rho_fields_included=[str(f) for f in both.index],
                   cs_first_strict=int(cs_only_first.sum()), cs_first_tied_not_strict=int((cs_first & ~cs_only_first).sum()),
                   p_value_rule="b/B (legacy)" if LEGACY_PVAL else "(b+1)/(B+1)", n_permutations=N_PERM)

    nf = a.set_index("concept").n_fields_bursting
    noncs_f = (onset_f.drop(columns=[CS], errors="ignore").notna().sum(axis=1)).reindex(nf.index).fillna(0)
    vals = {g: noncs_f[[u for u, t in trajectory.items() if t == g and u in noncs_f.index]] for g in TRAJECTORY.values()}
    if all(len(v) for v in vals.values()):
        mw = mannwhitneyu(*vals.values())
        print("Non-CS fields with a burst, by trajectory type:", {g: f"median {v.median():.0f}, mean {v.mean():.1f}, n {len(v)}" for g, v in vals.items()}, f"Mann-Whitney p {mw.pvalue:.3g}")

    counts = sa.groupby("scope").concept.nunique()
    subs = sorted(counts[counts >= MIN_SUB_CONCEPTS].index)
    onset_s = sa[sa.scope.isin(subs)].groupby(["concept", "scope"]).start_i.min().unstack()
    onset_s = onset_s[onset_s.notna().sum(axis=1) >= 2]
    se = precedence(onset_s[subs].to_numpy(float), subs)
    se["source_name"] = se.source.map(sub_name)
    se["target_name"] = se.target.map(sub_name)
    se.to_csv(OUT / "subfield_burst_precedence.csv", index=False)
    ssig = se[se.q_bh < 0.05]
    summary.update(subfields_tested=len(subs), subfield_concepts=int(len(onset_s)), subfield_sig=int(len(ssig)), subfield_tests=int(len(se)))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    sbal = (ssig.groupby("source").size().reindex(subs, fill_value=0) - ssig.groupby("target").size().reindex(subs, fill_value=0)).sort_values()
    print(f"\nSubfield cascades: {len(subs)} subfields with {MIN_SUB_CONCEPTS}+ bursting AI concepts, {len(onset_s)} concepts; significant edges {len(ssig)} of {len(se)}")
    print("Earliest subfields (net lead):", [(sub_name[s], int(v)) for s, v in sbal.iloc[::-1].head(8).items()])
    print("Latest subfields:", [(sub_name[s], int(v)) for s, v in sbal.head(8).items()])
    print(ssig.head(12)[["source_name", "target_name", "net", "q_bh"]].to_string(index=False))
    if VARIANT:
        return

    # Snapshots: AI concepts surging together each year.
    ova = ov[ov.ai]
    years = range(2011, 2025)
    active = {y: sorted(set(u for u, s, e in zip(ova.concept, ova.start, ova.end) if s[:4] <= str(y) <= e[:4])) for y in years}
    con.register("aic", pd.DataFrame({"c": sorted(ai)}))
    pairs = con.execute(f"""SELECT p.low, p.high, substr(p.quarter, 1, 4) AS year, sum(p.n) AS n FROM '{G}/concept_pair_quarter.parquet' p
        JOIN aic a ON p.low = a.c JOIN aic b ON p.high = b.c GROUP BY 1, 2, 3""").fetchdf()
    yc = con.execute(f"""SELECT concept, substr(quarter, 1, 4) AS year, sum(n) AS n FROM '{G}/concept_quarter.parquet' c JOIN aic a ON c.concept = a.c GROUP BY 1, 2""").fetchdf()
    ysize = {(u, y): n for u, y, n in zip(yc.concept, yc.year, yc.n)}
    pairs = pairs[pairs.n >= MIN_PAIR].copy()
    pairs["w"] = [n / np.sqrt(ysize[(a, y)] * ysize[(b, y)]) for a, b, y, n in zip(pairs.low, pairs.high, pairs.year, pairs.n)]
    rows, stats = [], []
    for y in years:
        act = set(active[y])
        py = pairs[pairs.year == str(y)]
        both_act = py.low.isin(act) & py.high.isin(act)
        rows.append(py[both_act].assign(year=y))
        # Are surging concepts more tightly linked to each other than to other AI concepts active in the data that year?
        one_act = py.low.isin(act) ^ py.high.isin(act)
        n = len(act)
        stats.append(dict(year=y, bursting=n, links=int(both_act.sum()), density=round(both_act.sum() / max(n * (n - 1) / 2, 1), 3),
                          mean_w_within=round(py[both_act].w.mean(), 4) if both_act.any() else np.nan,
                          mean_w_to_others=round(py[one_act].w.mean(), 4) if one_act.any() else np.nan))
    cb = pd.concat(rows)[["year", "low", "high", "n", "w"]]
    st = pd.DataFrame(stats)
    st.to_csv(OUT / "coburst_snapshots.csv", index=False)
    print("\nCo-burst snapshots (AI concepts with an overall episode active that year):")
    print(st.to_string(index=False))
    pd.DataFrame([{"year": y, "concepts": json.dumps([name(u) for u in active[y]])} for y in years]).to_csv(OUT / "bursting_by_year.csv", index=False)


if __name__ == "__main__":
    main()
