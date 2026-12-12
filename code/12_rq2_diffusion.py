"""RQ2: diffusion of emerging AI concepts into other fields, from the quarterly graph tables.

Focal concepts: agreed AI concepts with take-off from 2011. Controls: three non-AI concepts without a
Kleinberg burst, within MATCH_NONCS of the focal concept's overall non-CS share where at least 20 such
concepts exist, nearest on documents in the four quarters before its take-off.
Metrics use trailing 4-quarter windows. Size is handled by analytic rarefaction: expected distinct fields
or neighbours in K documents. Lead-lag compares observed quarterly degree with the degree expected from
paper counts alone (the concept's pooled neighbour distribution rarefied to each quarter's count), because
concave growth would otherwise make every concept look network-first.

Environment settings for robustness runs: RQ2_OUT (subfolder of results/robustness), RQ2_K, RQ2_TAKEOFF,
RQ2_MINPAIR (minimum quarterly co-occurrence), RQ2_OBSERVED (papers with real dates only), RQ2_AI_UNION.

Determinism: control candidates are ranked by (gap, concept URL), every ranked or truncated list has an explicit
secondary key, and each random procedure (DiD bootstrap, precedence permutations, cluster-stability resampling)
has its own generator seeded with SEED. Field entry needs a fully observed persistence window (2023Q4 is the last
entry quarter); later candidates are written as right-censored. Permutation p-values are (b+1)/(B+1).
Legacy switches reproduce the published behaviour: LEGACY_SORT=1 (unstable argsort, one shared generator, input
row order), LEGACY_ENTRY=1 (entries in the last four quarters without a window; early-signal cohort to 2022Q4),
LEGACY_PVAL=1 (p = b/B).
"""
import json
import os
import urllib.parse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parent.parent
CORPUS = os.environ.get("CORPUS", "")
SUFFIX = "_" + CORPUS if CORPUS else ""
G = (ROOT / ("data_processed/graph" + SUFFIX)).as_posix()
RQ1 = ROOT / ("results/rq1" + SUFFIX)
OUT = ROOT / "results/robustness" / os.environ["RQ2_OUT"] if os.environ.get("RQ2_OUT") else ROOT / "results/rq2"
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
QI = {q: i for i, q in enumerate(QUARTERS)}
K = int(os.environ.get("RQ2_K", 10))
TAKEOFF = float(os.environ.get("RQ2_TAKEOFF", 0.10))
MINPAIR = int(os.environ.get("RQ2_MINPAIR", 1))
OBSERVED = os.environ.get("RQ2_OBSERVED") == "1"
AI_UNION = os.environ.get("RQ2_AI_UNION") == "1"
NCOL = "n_observed" if OBSERVED else "n"
DOCCOL = "n_observed" if OBSERVED else "n_docs"
THREADS = int(os.environ.get("RQ2_THREADS", 32))
HUB_SHARE = 0.05
FOREIGN_SHARE = 0.75
FOREIGN_MAJORITY = 0.50
MATCH_NONCS = 0.10
ENTRY_MIN_DOCS, ENTRY_MIN_PREV = 5, 0.001
PRE, POST = 4, 8
CS = "17"
LEGACY_SORT = os.environ.get("LEGACY_SORT") == "1"
LEGACY_ENTRY = os.environ.get("LEGACY_ENTRY") == "1"
LEGACY_PVAL = os.environ.get("LEGACY_PVAL") == "1"
LAST_ENTRY = len(QUARTERS) - 1 - 4          # 2023Q4: the last quarter with a complete 4-quarter persistence window
COHORT_END = "2022Q4" if LEGACY_ENTRY else "2021Q4"   # early-signal cohort: take-off + POST must be <= LAST_ENTRY
SEED = 42
RNG = np.random.default_rng(SEED)           # shared generator, used only with LEGACY_SORT=1
OUTPUTS = ("concept_quarter_metrics.parquet", "event_table.parquet", "did_results.csv", "lead_lag.csv",
           "field_precedence_edges.csv", "field_entries.csv", "field_entries_censored.csv", "cluster_scores.json",
           "focal_concepts_summary.csv", "auroc.json", "matches.csv")


def rng():
    """A fresh generator for one random procedure, so no state is shared (LEGACY_SORT=1: the published shared one)."""
    return RNG if LEGACY_SORT else np.random.default_rng(SEED)


def rarefied(counts, total, k=K):
    """Expected number of distinct items in k of `total` documents."""
    if total < k:
        return np.nan
    c = np.asarray(counts, float)
    c = c[c > 0]
    rest = total - c
    with np.errstate(invalid="ignore"):
        log_p = gammaln(rest + 1) - gammaln(np.maximum(rest - k, 0) + 1) - gammaln(total + 1) + gammaln(total - k + 1)
    p = np.where(rest >= k, np.exp(log_p), 0.0)
    return float((1 - p).sum())


def eff_number(counts):
    """Effective number of categories with the Miller-Madow entropy correction."""
    c = np.asarray(counts, float)
    c = c[c > 0]
    n = c.sum()
    if n == 0:
        return np.nan
    p = c / n
    return float(np.exp(-(p * np.log(p)).sum() + (len(c) - 1) / (2 * n)))


def takeoff(series, share=TAKEOFF):
    s = pd.Series(series).rolling(4, min_periods=1).mean().to_numpy()
    if not np.isfinite(s).any() or np.nanmax(s) <= 0:
        return None
    above = s >= share * np.nanmax(s)
    for t in range(len(s)):
        if above[t] and above[t + 1:t + 5].sum() >= min(3, len(s) - t - 1):
            return t
    return None


def load_series(con):
    if not OBSERVED:
        return pd.read_parquet(RQ1 / "concept_series_vetted.parquet")
    long = con.execute(f"SELECT concept, quarter, n_observed FROM '{G}/concept_quarter.parquet'").fetchdf()
    return long.pivot(index="concept", columns="quarter", values="n_observed").reindex(columns=QUARTERS).fillna(0.0)


def retime(res, series, con):
    """Recompute take-off when a robustness setting changes it."""
    if not OBSERVED and TAKEOFF == 0.10:
        return res
    den = con.execute(f"SELECT quarter, {DOCCOL} AS n FROM '{G}/quarter_docs.parquet'").fetchdf().set_index("quarter").n.reindex(QUARTERS).to_numpy(float)
    prev = series.reindex(res.url).fillna(0.0).to_numpy(float) / den
    res = res.copy()
    res["takeoff"] = [(lambda t: QUARTERS[t] if t is not None else "")(takeoff(p)) for p in prev]
    return res


def select_concepts(res, con, noncs):
    series = load_series(con)
    focal = res[(res.ai_agreed.astype(str) == "True") & res.takeoff.str[:4].between("2011", "2024") & res.url.isin(series.index)].copy()
    pool = res[(res.ai_union.astype(str) != "True") & (res.kl_s2_0_score == 0) & (res.df >= 100) & res.url.isin(series.index)]
    if not LEGACY_SORT:
        focal = focal.sort_values("url", kind="stable")
    if not focal.url.is_unique or not pool.url.is_unique:
        raise RuntimeError("duplicate concept URLs among focal concepts or control candidates")
    pool_series = series.loc[pool.url]
    pool_urls = pool_series.index.to_numpy(str)
    pool_noncs = pool_series.index.map(noncs).to_numpy(float)
    pairs = []
    for r in focal.itertuples():
        t = QI[r.takeoff]
        if t < PRE:
            continue
        focal_pre = series.loc[r.url].to_numpy()[t - PRE:t].sum()
        gap = np.abs(np.log1p(pool_series.iloc[:, t - PRE:t].sum(axis=1).to_numpy()) - np.log1p(focal_pre))
        near = np.abs(pool_noncs - noncs.get(r.url, np.nan)) <= MATCH_NONCS
        if near.sum() >= 20:
            gap = np.where(near, gap, np.inf)
        # Ties in gap are frequent (equal pre-period counts); the URL makes the choice independent of row order.
        best = np.argsort(gap)[:3] if LEGACY_SORT else np.lexsort((pool_urls, gap))[:3]
        for rank, j in enumerate(best, 1):
            pairs.append((r.url, pool_urls[j], t, float(gap[j]), rank))
    matches = pd.DataFrame(pairs, columns=["focal", "control", "t", "gap", "rank"])
    check_matches(focal, matches, set(pool_urls))
    return focal, matches


def check_matches(focal, matches, pool):
    """Every matched focal concept has three distinct eligible controls; raises otherwise."""
    expected = set(focal.url[focal.takeoff.map(QI) >= PRE])
    g = matches.groupby("focal")
    problems = []
    if set(g.groups) != expected:
        problems.append(f"focal concepts without matches: {len(expected - set(g.groups))}, unexpected: {len(set(g.groups) - expected)}")
    if not ((g.size() == 3) & (g.control.nunique() == 3)).all():
        problems.append("focal concepts without 3 distinct controls: " + str(list(g.size()[(g.size() != 3) | (g.control.nunique() != 3)].index[:5])))
    if not np.isfinite(matches.gap).all():
        problems.append(f"ineligible controls (gap not finite): {int((~np.isfinite(matches.gap)).sum())}")
    if not matches.control.isin(pool).all() or matches.control.isin(matches.focal).any():
        problems.append("controls outside the candidate pool or among the focal concepts")
    if problems:
        raise RuntimeError("control matching check failed: " + "; ".join(problems))


def concept_metrics(url, field_rows, pair_rows, field_ids, quarter_docs, field_docs, noncs_base, foreign, majority, hubs):
    n_fields = len(field_ids)
    fmat = np.zeros((60, n_fields))
    for q, f, n in field_rows:
        fmat[q, f] += n
    n_q = fmat.sum(axis=1)
    nb, nq, nn = pair_rows
    keep = ~np.isin(nb, hubs)
    nb, nq, nn = nb[keep], nq[keep], nn[keep]
    uniq, nbi = np.unique(nb, return_inverse=True)
    first_seen = np.full(len(uniq), 99)
    np.minimum.at(first_seen, nbi, nq)
    is_foreign = np.isin(uniq, foreign)
    is_majority = np.isin(uniq, majority)
    pooled = np.bincount(nbi, weights=nn, minlength=len(uniq))
    total_docs = n_q.sum()
    cs_col = field_ids.index(CS)
    rows = []
    for q in range(60):
        lo = max(0, q - 3)
        f = fmat[lo:q + 1].sum(axis=0)
        n = f.sum()
        mask = (nq >= lo) & (nq <= q)
        w = np.bincount(nbi[mask], weights=nn[mask], minlength=len(uniq))
        new = w * (first_seen >= lo)
        mass = w.sum()
        noncs = (n - f[cs_col]) / n if n else np.nan
        one = np.bincount(nbi[nq == q], weights=nn[nq == q], minlength=len(uniq))
        rows.append(dict(url=url, q=q, n_q=n_q[q], n_4q=n, prev=n_q[q] / quarter_docs[q],
                         noncs_share=noncs, excess_noncs=noncs - noncs_base[q] if n else np.nan,
                         eff_fields=eff_number(f), rare_fields=rarefied(f, n),
                         rare_degree=rarefied(w, n), rare_new=rarefied(new, n),
                         foreign_share=(w[is_foreign].sum() / mass) if mass else np.nan,
                         majority_share=(w[is_majority].sum() / mass) if mass else np.nan,
                         degree_q=float((one > 0).sum()),
                         degree_expected=rarefied(pooled, total_docs, int(n_q[q])) if n_q[q] > 0 else 0.0))
    return rows


def field_entries(url, field_rows, field_ids, field_docs):
    """First quarter q in which a non-CS field is active and stays active in at least 2 of the next 4 quarters.

    The persistence window must be observed in full (q + 4 <= 59). A field whose first active quarter without
    a qualifying window falls after LAST_ENTRY is right-censored: returned in `censored` as
    (quarter, active quarters observed after it), apart from fields that never meet the threshold.
    LEGACY_ENTRY=1: the published rule, where an active quarter in the last four quarters counts as an entry.
    """
    fmat = np.zeros((60, len(field_ids)))
    for q, f, n in field_rows:
        fmat[q, f] += n
    out, censored = {}, {}
    for j, fid in enumerate(field_ids):
        if fid == CS:
            continue
        win = np.array([fmat[max(0, q - 3):q + 1, j].sum() for q in range(60)])
        den = np.array([field_docs[max(0, q - 3):q + 1, j].sum() for q in range(60)])
        act = (win >= ENTRY_MIN_DOCS) & (win / np.maximum(den, 1) >= ENTRY_MIN_PREV)
        for q in range(60):
            if not act[q]:
                continue
            if q <= LAST_ENTRY:
                if act[q + 1:q + 5].sum() >= 2:
                    out[fid] = q
                    break
            elif LEGACY_ENTRY:
                out[fid] = q
                break
            else:
                censored[fid] = (q, int(act[q + 1:].sum()))
                break
    return out, censored


def precedence(entries, field_ids, n_perm=1000):
    fields = [f for f in field_ids if f != CS]
    idx = {f: i for i, f in enumerate(fields)}
    columns = ["source", "target", "net", "z", "p", "q_bh"]
    gen = rng()
    rows = []
    for e in entries.values():
        v = np.full(len(fields), np.nan)
        for f, q in e.items():
            v[idx[f]] = q
        if np.isfinite(v).sum() >= 2:
            rows.append(v)
    if not rows:
        return pd.DataFrame(columns=columns), 0
    M = np.array(rows)

    def net(m):
        a = np.zeros((len(fields), len(fields)))
        for v in m:
            d = v[:, None] - v[None, :]
            a += (d < 0).astype(float)
        return a - a.T

    obs = net(M)
    perms = np.zeros((n_perm,) + obs.shape)
    for b in range(n_perm):
        pm = M.copy()
        for i in range(len(pm)):
            ok = np.where(np.isfinite(pm[i]))[0]
            pm[i, ok] = gen.permutation(pm[i, ok])
        perms[b] = net(pm)
    z = (obs - perms.mean(axis=0)) / np.maximum(perms.std(axis=0), 1e-9)
    exceed = (np.abs(perms) >= np.abs(obs)).sum(axis=0)
    p = exceed / n_perm if LEGACY_PVAL else (exceed + 1) / (n_perm + 1)
    edges = []
    for i, a in enumerate(fields):
        for j, b in enumerate(fields):
            if obs[i, j] > 0:
                edges.append(dict(source=a, target=b, net=float(obs[i, j]), z=float(z[i, j]), p=float(p[i, j])))
    if not edges:
        return pd.DataFrame(columns=columns), M.shape[0]
    e = pd.DataFrame(edges)
    e = e.sort_values("p") if LEGACY_SORT else e.sort_values(["p", "source", "target"], kind="stable").reset_index(drop=True)
    m = len(e)
    e["q_bh"] = (e.p * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1)
    return e, M.shape[0]


def event_table(metrics, focal_t, matches, cols):
    idx = metrics.set_index(["url", "q"])
    rows = []
    for url, t in focal_t.items():
        ctrl = matches[matches.focal == url].control.tolist()
        for rel in range(-PRE, POST + 1):
            q = t + rel
            if not 0 <= q < 60:
                continue
            row = {"url": url, "rel": rel}
            for c in cols:
                row[c] = idx[c].get((url, q), np.nan)
                vals = [idx[c].get((x, q), np.nan) for x in ctrl]
                row[c + "_ctrl"] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def did(event, cols, boot=2000):
    out = []
    gen = rng()
    for c in cols:
        d = event.assign(diff=event[c] - event[c + "_ctrl"])
        pre = d[d.rel.between(-PRE, -1)].groupby("url")["diff"].mean()
        post = d[d.rel.between(4, POST)].groupby("url")["diff"].mean()
        x = (post - pre).dropna().to_numpy()
        means = [gen.choice(x, len(x)).mean() for _ in range(boot)] if len(x) else [np.nan]
        out.append(dict(metric=c, n=len(x), did=float(np.mean(x)) if len(x) else np.nan, ci_low=float(np.percentile(means, 2.5)), ci_high=float(np.percentile(means, 97.5))))
    return pd.DataFrame(out)


def cluster(event, focal_t, cols):
    full = [u for u, t in focal_t.items() if t <= QI["2022Q4"]]
    wide = {}
    for c in cols:
        w = event[event.url.isin(full)].pivot(index="url", columns="rel", values=c)
        wide[c] = w.ffill(axis=1).bfill(axis=1)
    X = pd.concat(wide, axis=1).dropna()
    Z = (X - X.mean()) / X.std().replace(0, 1)
    Zp = PCA(n_components=min(8, Z.shape[1]), random_state=1).fit_transform(Z)
    scores = {}
    gen = rng()
    for k in range(2, 8):
        lab = KMeans(k, n_init=20, random_state=1).fit_predict(Zp)
        ari = []
        for b in range(50):
            s = gen.choice(len(Zp), len(Zp))
            lb = KMeans(k, n_init=5, random_state=b).fit(Zp[s]).predict(Zp)
            ari.append(adjusted_rand_score(lab, lb))
        scores[k] = dict(silhouette=float(silhouette_score(Zp, lab)), stability_ari=float(np.mean(ari)))
    best = max(scores, key=lambda k: scores[k]["silhouette"] + scores[k]["stability_ari"])
    km = KMeans(best, n_init=50, random_state=1).fit(Zp)
    dist = np.linalg.norm(Zp - km.cluster_centers_[km.labels_], axis=1)
    return pd.DataFrame({"url": X.index, "cluster": km.labels_, "dist": dist}), scores, best


def trajectory_labels(summary):
    """Semantic names for the k-means ids, from the data: the cluster with the higher mean end-of-trajectory
    non-CS share is `spread`, the lower `close` (with k > 2 the ones in between are `intermediate1`, ...)."""
    m = summary.dropna(subset=["cluster"]).groupby("cluster").end_noncs_share.mean()
    if m.isna().any() or len(m) < 2:
        raise RuntimeError(f"cannot label trajectory clusters: mean end non-CS share per cluster {m.to_dict()}")
    order = sorted(m.index, key=lambda c: (m[c], c))
    names = ["close"] + [f"intermediate{i}" for i in range(1, len(order) - 1)] + ["spread"]
    return dict(zip(order, names)), m


def clear_outputs():
    """Remove this script's own outputs from OUT so a reused directory never keeps stale results."""
    for name in OUTPUTS:
        (OUT / name).unlink(missing_ok=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clear_outputs()
    res = pd.read_csv(RQ1 / "concept_bursts_vetted.csv", keep_default_na=False)
    res["name"] = res.url.map(lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " "))
    con = duckdb.connect()
    con.execute(f"SET threads TO {THREADS}")
    res = retime(res, load_series(con), con)
    if AI_UNION:
        res["ai_agreed"] = res["ai_union"]
    share = con.execute(f"""SELECT concept, sum(CASE WHEN field <> '{CS}' THEN n ELSE 0 END) * 1.0 / sum(n) AS s
        FROM '{G}/concept_subfield_quarter.parquet' GROUP BY 1""").fetchdf()
    focal, matches = select_concepts(res, con, dict(zip(share.concept, share.s)))
    matches.to_csv(OUT / "matches.csv", index=False, encoding="utf8")
    focal_t = {r.url: QI[r.takeoff] for r in focal.itertuples() if QI[r.takeoff] >= PRE}
    study = sorted(set(focal_t) | set(matches.control))
    print("focal", len(focal_t), "match rows", len(matches), "controls", matches.control.nunique(), "study concepts", len(study),
          "| LEGACY_SORT", LEGACY_SORT, "LEGACY_ENTRY", LEGACY_ENTRY, "LEGACY_PVAL", LEGACY_PVAL, flush=True)
    con.register("s", pd.DataFrame({"concept": study}))

    field_ids = sorted(con.execute(f"SELECT DISTINCT field FROM '{G}/subfield_quarter_docs.parquet'").fetchdf().field)
    fi = {f: i for i, f in enumerate(field_ids)}
    fd = con.execute(f"SELECT field, quarter, sum({DOCCOL}) AS n FROM '{G}/subfield_quarter_docs.parquet' GROUP BY 1, 2").fetchdf()
    field_docs = np.zeros((60, len(field_ids)))
    for r in fd.itertuples():
        field_docs[QI[r.quarter], fi[r.field]] = r.n
    quarter_docs = field_docs.sum(axis=1)
    base = [(field_docs[max(0, q - 3):q + 1].sum() - field_docs[max(0, q - 3):q + 1, fi[CS]].sum()) / field_docs[max(0, q - 3):q + 1].sum() for q in range(60)]

    # Neighbour ids follow this order (and with them float summation order in the metrics), so fix it.
    order_by = "" if LEGACY_SORT else " ORDER BY 1"
    totals = con.execute(f"""SELECT concept, sum(n) AS n, sum(CASE WHEN field <> '{CS}' THEN n ELSE 0 END) AS noncs
        FROM '{G}/concept_subfield_quarter.parquet' GROUP BY 1{order_by}""").fetchdf()
    ids = {u: i for i, u in enumerate(totals.concept)}
    hubs = np.array([ids[u] for u in totals[totals.n >= HUB_SHARE * quarter_docs.sum()].concept])
    foreign = np.array([ids[u] for u in totals[(totals.noncs / totals.n >= FOREIGN_SHARE) & (totals.n >= 100)].concept])
    majority = np.array([ids[u] for u in totals[(totals.noncs / totals.n >= FOREIGN_MAJORITY) & (totals.n >= 100)].concept])
    print("majority non-CS neighbours", len(majority), flush=True)
    print("hub neighbours excluded", len(hubs), "field-characteristic neighbours", len(foreign), "corpus non-CS share 2012/2023", round(base[11], 3), round(base[55], 3), flush=True)

    frows = con.execute(f"SELECT c.concept, c.quarter, c.field, sum(c.{NCOL}) AS n FROM '{G}/concept_subfield_quarter.parquet' c JOIN s USING (concept) GROUP BY 1, 2, 3").fetchdf()
    frows["q"] = frows.quarter.map(QI)
    frows["f"] = frows.field.map(fi)
    by_field = {u: list(zip(g.q, g.f, g.n)) for u, g in frows.groupby("concept")}
    prows = con.execute(f"""SELECT p.low AS c, p.high AS nb, p.quarter, p.{NCOL} AS n FROM '{G}/concept_pair_quarter.parquet' p JOIN s ON p.low = s.concept WHERE p.{NCOL} >= {max(MINPAIR, 1)}
        UNION ALL SELECT p.high, p.low, p.quarter, p.{NCOL} FROM '{G}/concept_pair_quarter.parquet' p JOIN s ON p.high = s.concept WHERE p.{NCOL} >= {max(MINPAIR, 1)}""").fetchdf()
    print("pair rows", len(prows), flush=True)
    prows["nbi"] = prows.nb.map(ids).astype(int)
    prows["q"] = prows.quarter.map(QI)
    by_pair = {u: (g.nbi.to_numpy(), g.q.to_numpy(), g.n.to_numpy(float)) for u, g in prows.groupby("c")}

    rows, entries, censored = [], {}, {}
    for i, u in enumerate(study):
        rows.extend(concept_metrics(u, by_field.get(u, []), by_pair.get(u, (np.array([], int), np.array([], int), np.array([], float))), field_ids, quarter_docs, field_docs, base, foreign, majority, hubs))
        if u in focal_t:
            entries[u], censored[u] = field_entries(u, by_field.get(u, []), field_ids, field_docs)
        if i % 200 == 0:
            print("metrics", i, flush=True)
    metrics = pd.DataFrame(rows)
    metrics.to_parquet(OUT / "concept_quarter_metrics.parquet", index=False)

    cols = ["noncs_share", "excess_noncs", "eff_fields", "rare_fields", "rare_degree", "rare_new", "foreign_share", "majority_share"]
    event = event_table(metrics, focal_t, matches, cols)
    event.to_parquet(OUT / "event_table.parquet", index=False)
    d = did(event, cols)
    d.to_csv(OUT / "did_results.csv", index=False)
    print("\nDifference-in-differences, T+4..T+8 vs T-4..T-1, focal minus controls\n", d.round(3).to_string(index=False), flush=True)
    print("\nFocal mean by relative quarter\n", event.groupby("rel")[cols].mean().round(3).to_string(), flush=True)
    print("\nControls mean by relative quarter\n", event.groupby("rel")[[c + "_ctrl" for c in cols]].mean().round(3).to_string(), flush=True)

    last = metrics[metrics.q == 59].set_index("url")
    summary = focal[focal.url.isin(focal_t)][["url", "name", "df", "takeoff", "kl_s5_7_onset", "kl_s2_0_onset"]].copy()
    summary["fields_entered"] = summary.url.map(lambda u: len(entries.get(u, {})))
    summary["fields_by_t8"] = summary.url.map(lambda u: sum(q <= focal_t[u] + POST for q in entries.get(u, {}).values()))
    summary["fields_censored"] = summary.url.map(lambda u: len(censored.get(u, {})))
    summary["t8_followup_complete"] = summary.url.map(lambda u: focal_t[u] <= QI[COHORT_END])
    for c in ("noncs_share", "excess_noncs", "eff_fields", "rare_fields", "foreign_share", "majority_share"):
        summary["end_" + c] = summary.url.map(last[c])

    # Lead-lag. Positive excess means the observed network takes off later than paper counts alone predict.
    ll = []
    for u, t in focal_t.items():
        g = metrics[metrics.url == u].sort_values("q")
        tn, t0 = takeoff(g.degree_q.to_numpy()), takeoff(g.degree_expected.to_numpy())
        if tn is not None and t0 is not None:
            ll.append(dict(url=u, t_freq=t, t_net=tn, t_expected=t0, dt_raw=tn - t, excess=tn - t0))
    ll = pd.DataFrame(ll)
    ll.to_csv(OUT / "lead_lag.csv", index=False)
    cls = lambda x: pd.cut(x, [-99, -2, 1, 99], labels=["earlier", "within 1 quarter", "later"]).value_counts(sort=LEGACY_SORT).to_dict()
    print("\nLead-lag n", len(ll), "raw network vs frequency", cls(ll.dt_raw), "median", ll.dt_raw.median())
    print("observed vs size-expected network", cls(ll.excess), "median", ll.excess.median(), flush=True)

    edges, n_conc = precedence(entries, field_ids)
    edges.to_csv(OUT / "field_precedence_edges.csv", index=False)
    print("\nPrecedence from", n_conc, "concepts; edges with q<0.05:", int((edges.q_bh < .05).sum()), "of", len(edges), flush=True)
    ent = pd.DataFrame([(u, f, q - focal_t[u]) for u, e in entries.items() for f, q in e.items()], columns=["url", "field", "lag"])
    ent.to_csv(OUT / "field_entries.csv", index=False)
    cen = pd.DataFrame([(u, f, QUARTERS[q], q - focal_t[u], n_after, 59 - q) for u, c in censored.items() for f, (q, n_after) in c.items()],
                       columns=["url", "field", "quarter", "lag", "active_quarters_after", "quarters_observed_after"])
    cen.to_csv(OUT / "field_entries_censored.csv", index=False)
    print("Field entries", len(ent), f"(last entry quarter {QUARTERS[59] if LEGACY_ENTRY else QUARTERS[LAST_ENTRY]});",
          "right-censored candidates (active only after it, window incomplete)", len(cen), flush=True)

    tcols = ["excess_noncs", "rare_fields", "rare_new", "majority_share"]
    assign, scores, best = cluster(event, focal_t, tcols)
    summary = summary.merge(assign, on="url", how="left")
    labels, label_means = trajectory_labels(summary)
    summary["trajectory_type"] = summary.cluster.map(labels)
    (OUT / "cluster_scores.json").write_text(json.dumps({"scores": scores, "best": best, "labels": {str(int(c)): v for c, v in labels.items()},
                                                         "mean_end_noncs_share": {str(int(c)): float(v) for c, v in label_means.items()}}))
    print("\nCluster scores", json.dumps(scores, indent=0).replace("\n", " "), "chosen", best, "labels", {int(c): v for c, v in labels.items()}, flush=True)
    print(summary.dropna(subset=["cluster"]).groupby("cluster")[["df", "fields_by_t8", "end_noncs_share", "end_rare_fields", "end_majority_share"]].median().round(2).assign(n=summary.groupby("cluster").size(), type=pd.Series(labels)).to_string())
    for c, g in summary.dropna(subset=["cluster"]).groupby("cluster"):
        top = g.nsmallest(14, "dist") if LEGACY_SORT else g.sort_values(["dist", "url"], kind="stable").head(14)
        print("cluster", int(c), labels[c], list(top.name))

    # Early signals of breadth: broad means top tertile of fields by T+8, from data up to T+2. The cohort needs
    # complete follow-up of entries to T+8, so take-off <= COHORT_END. auroc.json is written in every case.
    cohort = summary[summary.url.map(focal_t) <= QI[COHORT_END]].copy()
    cut = cohort.fields_by_t8.quantile(2 / 3)
    cohort["broad"] = (cohort.fields_by_t8 > cut).astype(int)
    idx = metrics.set_index(["url", "q"])
    fcols = ["n_4q", "excess_noncs", "rare_fields", "rare_new", "majority_share"]
    feats = pd.DataFrame([{**{"url": u}, **{c: idx[c].get((u, focal_t[u] + 2), np.nan) for c in fcols}} for u in cohort.url],
                         columns=["url"] + fcols).merge(cohort[["url", "broad"]], on="url").dropna()
    feats["log_n"] = np.log1p(feats.n_4q)
    n_cv = 5
    aucs = dict(available=False, cohort_takeoff_end=COHORT_END, n_cohort=int(len(cohort)), n=int(len(feats)),
                broad_cut=None if pd.isna(cut) else float(cut), n_broad=int(feats.broad.sum()),
                cv=f"StratifiedKFold({n_cv}), no shuffle, rows in {'input' if LEGACY_SORT else 'URL'} order; standardised on the whole cohort",
                folds={}, sd={})
    if feats.broad.nunique() < 2:
        aucs["reason"] = "only one class in the cohort"
    elif len(feats) < 30:
        aucs["reason"] = f"fewer than 30 concepts with complete features ({len(feats)})"
    elif feats.broad.value_counts().min() < n_cv:
        aucs["reason"] = f"a class has fewer than {n_cv} concepts"
    else:
        for name, x in (("frequency only", ["log_n"]), ("network and field features", ["log_n", "excess_noncs", "rare_fields", "rare_new", "majority_share"])):
            auc = cross_val_score(LogisticRegression(max_iter=2000), (feats[x] - feats[x].mean()) / feats[x].std(), feats.broad, cv=StratifiedKFold(n_cv), scoring="roc_auc")
            print(f"Early breadth AUROC, {name}: {auc.mean():.3f} +/- {auc.std():.3f} (n={len(feats)}, cohort {len(cohort)} with take-off <= {COHORT_END}, cut={cut})")
            aucs[name] = float(auc.mean())
            aucs["folds"][name] = [float(a) for a in auc]
            aucs["sd"][name] = float(auc.std())
        aucs["available"] = True
    if not aucs["available"]:
        print("Early breadth AUROC not available:", aucs["reason"], f"(cohort {len(cohort)}, n={len(feats)})", flush=True)
    (OUT / "auroc.json").write_text(json.dumps(aucs))
    summary.to_csv(OUT / "focal_concepts_summary.csv", index=False, encoding="utf8")
    show = ["name", "df", "takeoff", "end_noncs_share", "fields_entered"]
    big = summary[summary.df >= 1000]
    if LEGACY_SORT:
        top, low = big.nlargest(15, "end_noncs_share"), big.nsmallest(15, "end_noncs_share")
    else:
        top = big.sort_values(["end_noncs_share", "url"], ascending=[False, True], kind="stable").head(15)
        low = big.sort_values(["end_noncs_share", "url"], kind="stable").head(15)
    print("\nTop by end non-CS share:\n", top[show].round(2).to_string(index=False))
    print("\nLowest:\n", low[show].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
