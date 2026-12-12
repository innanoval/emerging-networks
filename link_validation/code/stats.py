"""Statistics for link validation (SPEC v0.2 §5, §7, §8).

Pure functions on pandas DataFrames: no file or network I/O. Every random step uses a numpy Generator built from
an explicit seed, so results are reproducible.

Conventions
- Reference labels: correct / wrong / cannot_tell (config.LABELS). NaN means "no reference label" and is allowed only where
  stated (model_metrics, brier, choose_panel exclude such rows and count them).
- Model outcomes: correct / wrong / cannot_tell / refusal / error. NaN is never accepted: callers must record a
  failed call as 'error'.
- Panel verdicts: correct / wrong / unresolved; in S1 a link without text has the verdict 'no_input'.
- "wrong" is the positive class.
- Unknown values raise ValueError. Nothing is dropped silently; exclusions are counted in the returned dicts.
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats as sps

import config

LABELS = list(config.LABELS)                      # correct, wrong, cannot_tell
OUTCOMES = LABELS + ["refusal", "error"]
DECISIVE = ["correct", "wrong"]
CELLS = ["correct", "wrong", "unresolved"]         # panel verdict strata
NO_INPUT = "no_input"
ALPHA = 0.05


# --------------------------------------------------------------------------- helpers
def _check_values(s, allowed, name, allow_nan=False):
    bad = ~s.isin(allowed)
    if allow_nan:
        bad &= s.notna()
    if bad.any():
        vals = list(pd.unique(s[bad].astype(object)))[:10]
        raise ValueError(f"{name}: {int(bad.sum())} rows with values outside {allowed}: {vals}")


def _ratio(a, b):
    return float(a) / float(b) if b > 0 else float("nan")


def _percentile_ci(draws, alpha=ALPHA):
    """Percentile interval over finite draws; NaN draws (undefined statistic in a resample) are counted."""
    draws = np.asarray(draws, float)
    ok = np.isfinite(draws)
    n_nan = int((~ok).sum())
    if not ok.any():
        return float("nan"), float("nan"), n_nan
    lo, hi = np.percentile(draws[ok], [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), n_nan


def _boot_indices(n, n_boot, rng, strata=None):
    """(n_boot, n) positional indices; resampling within strata keeps each stratum's size fixed."""
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    strata = np.asarray(strata, dtype=object)
    if pd.isna(strata).any():
        raise ValueError("strata column has missing values")
    idx = np.empty((n_boot, n), dtype=np.int64)
    for s in sorted(pd.unique(strata), key=str):
        pos = np.flatnonzero(strata == s)
        idx[:, pos] = pos[rng.integers(0, len(pos), size=(n_boot, len(pos)))]
    return idx


def wilson(k, n, z=1.96):
    """Wilson score interval. Returns (p_hat, lo, hi); NaNs when n == 0."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"wilson: need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(p), float(max(0.0, centre - half)), float(min(1.0, centre + half))


# --------------------------------------------------------------------------- §7.1 model scoring
def model_metrics(df, reference_col, model_col):
    """Metrics of one model against the reference labels, on rows with a reference label.

    Non-coverage (model cannot_tell / refusal / error on a decisive reference label) counts as a miss for recall and
    as a failure for specificity, but never as a false positive. *_covered metrics use covered rows only.
    """
    _check_values(df[reference_col], LABELS, reference_col, allow_nan=True)
    has = df[reference_col].notna().to_numpy()
    h = df[reference_col].to_numpy(object)[has]
    m_s = df[model_col][has]
    _check_values(m_s, OUTCOMES, model_col)
    m = m_s.to_numpy(object)

    hcode = pd.Categorical(h, categories=LABELS).codes
    mcode = pd.Categorical(m, categories=OUTCOMES).codes
    cells = np.bincount(hcode * len(OUTCOMES) + mcode, minlength=len(LABELS) * len(OUTCOMES))
    conf = pd.DataFrame(cells.reshape(len(LABELS), len(OUTCOMES)).astype(np.int64),
                        index=pd.Index(LABELS, name="reference_label"), columns=pd.Index(OUTCOMES, name="model"))

    hw, hc = h == "wrong", h == "correct"
    mw, mc = m == "wrong", m == "correct"
    cov = mw | mc
    n_hw, n_hc = int(hw.sum()), int(hc.sum())
    tp, fp, tn = int((hw & mw).sum()), int((hc & mw).sum()), int((hc & mc).sum())
    n_hw_cov, n_hc_cov = int((hw & cov).sum()), int((hc & cov).sum())

    recall = _ratio(tp, n_hw)
    spec = _ratio(tn, n_hc)
    recall_cov = _ratio(tp, n_hw_cov)
    spec_cov = _ratio(tn, n_hc_cov)
    return {
        "confusion": conf,
        "coverage": _ratio(n_hw_cov + n_hc_cov, n_hw + n_hc),
        "recall_wrong": recall,
        "fpr": _ratio(fp, n_hc),
        "specificity": spec,
        "balanced_accuracy": (recall + spec) / 2,
        "recall_wrong_covered": recall_cov,
        "fpr_covered": _ratio(fp, n_hc_cov),
        "specificity_covered": spec_cov,
        "balanced_accuracy_covered": (recall_cov + spec_cov) / 2,
        "n": {"rows": int(len(df)), "no_reference_label": int((~has).sum()), "reference_labelled": int(has.sum()),
              "decisive": n_hw + n_hc, "reference_wrong": n_hw, "reference_correct": n_hc,
              "reference_cannot_tell": int((h == "cannot_tell").sum()),
              "covered": n_hw_cov + n_hc_cov, "reference_wrong_covered": n_hw_cov, "reference_correct_covered": n_hc_cov,
              "true_pos": tp, "false_pos": fp, "true_neg": tn},
    }


def brier(df, reference_col, prob_wrong_col):
    """Brier score of P(wrong) against reference wrong=1 / correct=0, on decisive rows with a finite probability.

    A probability outside [0, 1] raises. Returns score, n used, n decisive and that coverage.
    """
    _check_values(df[reference_col], LABELS, reference_col, allow_nan=True)
    dec = df[reference_col].isin(DECISIVE).to_numpy()
    p = pd.to_numeric(df[prob_wrong_col], errors="raise").to_numpy(float)
    valid = np.isfinite(p)
    if ((p[valid] < 0) | (p[valid] > 1)).any():
        raise ValueError(f"{prob_wrong_col}: probabilities outside [0, 1]")
    use = dec & valid
    y = (df[reference_col].to_numpy(object)[use] == "wrong").astype(float)
    n_dec = int(dec.sum())
    score = float(np.mean((p[use] - y) ** 2)) if use.any() else float("nan")
    return {"brier": score, "n": int(use.sum()), "n_decisive": n_dec, "coverage": _ratio(use.sum(), n_dec)}


def repeatability(df, run_a, run_b):
    """Share of rows where the two runs gave the same outcome (all five outcome categories count)."""
    _check_values(df[run_a], OUTCOMES, run_a)
    _check_values(df[run_b], OUTCOMES, run_b)
    if len(df) == 0:
        return float("nan")
    return float((df[run_a].to_numpy(object) == df[run_b].to_numpy(object)).mean())


# --------------------------------------------------------------------------- bootstrap
def bootstrap_ci(df, stat_fn, n_boot=config.N_BOOT, seed=config.SEED, strata_col=None, alpha=ALPHA):
    """Percentile CI of stat_fn(df) -> float, resampling rows (within strata if strata_col is given).

    Resamples in which the statistic is undefined (NaN, e.g. no reference-wrong row drawn) are left out of the
    percentiles and counted in n_nan.
    """
    d = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = _boot_indices(len(d), n_boot, rng, None if strata_col is None else d[strata_col].to_numpy())
    draws = np.array([stat_fn(d.iloc[i].reset_index(drop=True)) for i in idx], float)
    lo, hi, n_nan = _percentile_ci(draws, alpha)
    return {"estimate": float(stat_fn(d)), "lo": lo, "hi": hi, "n_boot": int(n_boot), "n_nan": n_nan}


def paired_diff_ci(df, stat_fn_a, stat_fn_b, n_boot=config.N_BOOT, seed=config.SEED, strata_col=None,
                   alpha=ALPHA):
    """Percentile CI of stat_fn_a - stat_fn_b, both evaluated on the SAME resampled rows."""
    d = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = _boot_indices(len(d), n_boot, rng, None if strata_col is None else d[strata_col].to_numpy())
    draws = np.empty(n_boot)
    for b, i in enumerate(idx):
        r = d.iloc[i].reset_index(drop=True)
        draws[b] = stat_fn_a(r) - stat_fn_b(r)
    lo, hi, n_nan = _percentile_ci(draws, alpha)
    return {"estimate": float(stat_fn_a(d) - stat_fn_b(d)), "lo": lo, "hi": hi, "n_boot": int(n_boot),
            "n_nan": n_nan}


# --------------------------------------------------------------------------- §8.1 panel verdict
def panel_verdict(outcomes):
    """Verdict of a 1-3 model panel for one link.

    3 models: a label given by >= 2 models. 2 models: both agree. 1 model: its label if decisive.
    Anything else (cannot_tell, refusal, error, split) is 'unresolved'.
    """
    outs = list(outcomes)
    if len(outs) not in (1, 2, 3):
        raise ValueError(f"panel_verdict needs 1-3 outcomes, got {len(outs)}")
    for o in outs:
        if not isinstance(o, str) or o not in OUTCOMES:
            raise ValueError(f"panel_verdict: invalid outcome {o!r}")
    need = min(2, len(outs))
    if outs.count("correct") >= need:
        return "correct"
    if outs.count("wrong") >= need:
        return "wrong"
    return "unresolved"


def panel_verdicts(df, model_cols):
    """Vectorised panel_verdict over the model columns of a DataFrame; returns a Series aligned with df."""
    model_cols = list(model_cols)
    if len(model_cols) not in (1, 2, 3):
        raise ValueError(f"panel_verdicts needs 1-3 model columns, got {len(model_cols)}")
    for c in model_cols:
        _check_values(df[c], OUTCOMES, c)
    M = df[model_cols].to_numpy(object)
    need = min(2, len(model_cols))
    nc, nw = (M == "correct").sum(1), (M == "wrong").sum(1)
    v = np.where(nc >= need, "correct", np.where(nw >= need, "wrong", "unresolved"))
    return pd.Series(v, index=df.index, name="verdict", dtype=object)


# --------------------------------------------------------------------------- §7.2-7.3 panel choice
def _ba_parts(verdict, is_w, is_c):
    """Per-row hit indicators for balanced accuracy (unresolved = failure)."""
    return is_w & (verdict == "wrong"), is_c & (verdict == "correct")


def choose_panel(s0, reference_col, model_cols, makers, open_weights, costs, gates, rep, n_boot=config.N_BOOT,
                 seed=config.SEED, strata_col=None, alpha=ALPHA):
    """Gates per model, then the best eligible triple from three distinct makers (SPEC §7.2-7.3).

    Balanced accuracy of a triple uses its majority verdict on S0 (unresolved = non-coverage = failure).
    Ties: triples whose paired-bootstrap CI of (BA_triple - BA_best) includes 0, all triples evaluated on the
    same resampled rows (within strata_col if given). Among ties: an open-weight member first, then the lowest
    summed cost (then higher BA, then names, for determinism).

    Returns {"chosen", "fallback", "reason", "gates" (per-model table), "table" (all triples), "best"}.
    fallback is None (a triple was chosen), "one_or_two_models", "no_model", or "undecided" when >= 3 models
    are eligible but they come from fewer than three makers (a case SPEC §7.3 does not cover).
    """
    model_cols = list(model_cols)
    for name, dct in (("makers", makers), ("open_weights", open_weights), ("costs", costs)):
        miss = [m for m in model_cols if m not in dct]
        if miss:
            raise ValueError(f"choose_panel: {name} missing for {miss}")
    for g in ("coverage", "recall_wrong", "fpr", "repeatability"):
        if g not in gates:
            raise ValueError(f"choose_panel: gate {g!r} missing")

    rows = []
    for m in model_cols:
        mm = model_metrics(s0, reference_col, m)
        r = float(rep.get(m, float("nan")))
        checks = {"coverage": mm["coverage"] >= gates["coverage"],
                  "recall_wrong": mm["recall_wrong"] >= gates["recall_wrong"],
                  "fpr": mm["fpr"] <= gates["fpr"],
                  "repeatability": r >= gates["repeatability"]}          # NaN fails every check
        failed = [k for k, ok in checks.items() if not ok]
        rows.append({"model": m, "maker": makers[m], "open_weights": bool(open_weights[m]), "cost": costs[m],
                     "coverage": mm["coverage"], "recall_wrong": mm["recall_wrong"], "fpr": mm["fpr"],
                     "repeatability": r, "balanced_accuracy": mm["balanced_accuracy"],
                     "eligible": not failed, "failed_gates": ",".join(failed)})
    gate_table = pd.DataFrame(rows)
    eligible = gate_table.loc[gate_table["eligible"], "model"].tolist()
    triples = [t for t in itertools.combinations(eligible, 3) if len({makers[x] for x in t}) == 3]

    out = {"gates": gate_table, "table": pd.DataFrame(), "best": None}
    if not triples:
        if 1 <= len(eligible) <= 2:
            out.update(chosen=eligible, fallback="one_or_two_models",
                       reason=f"no eligible triple; {len(eligible)} eligible model(s) used"
                              + (" (a disagreement is unresolved)" if len(eligible) == 2 else ""))
        elif not eligible:
            out.update(chosen=[], fallback="no_model",
                       reason="no eligible model: no model estimate; Q1-Q3 from the reference labellers alone (SPEC §7.3)")
        else:
            out.update(chosen=[], fallback="undecided",
                       reason=f"{len(eligible)} eligible models but only "
                              f"{len({makers[m] for m in eligible})} makers: not covered by SPEC §7.3, needs a decision")
        return out

    lab = s0[s0[reference_col].notna()].reset_index(drop=True)
    h = lab[reference_col].to_numpy(object)
    is_w, is_c = h == "wrong", h == "correct"
    rng = np.random.default_rng(seed)
    idx = _boot_indices(len(lab), n_boot, rng, None if strata_col is None else lab[strata_col].to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        den_w, den_c = is_w[idx].sum(1), is_c[idx].sum(1)
        recs, boots = [], []
        for t in triples:
            v = panel_verdicts(lab, list(t)).to_numpy(object)
            hit_w, hit_c = _ba_parts(v, is_w, is_c)
            rec, spec = _ratio(hit_w.sum(), is_w.sum()), _ratio(hit_c.sum(), is_c.sum())
            boots.append((hit_w[idx].sum(1) / den_w + hit_c[idx].sum(1) / den_c) / 2)
            dec = is_w | is_c
            recs.append({"models": " + ".join(t), "m1": t[0], "m2": t[1], "m3": t[2],
                         "makers": " + ".join(makers[x] for x in t),
                         "has_open_weight": any(bool(open_weights[x]) for x in t),
                         "cost": float(sum(costs[x] for x in t)),
                         "balanced_accuracy": (rec + spec) / 2, "recall_wrong": rec, "specificity": spec,
                         "fpr": _ratio((is_c & (v == "wrong")).sum(), is_c.sum()),
                         "coverage": _ratio((dec & (v != "unresolved")).sum(), dec.sum())})
    tab = pd.DataFrame(recs)
    # best: highest BA; exact ties on the point estimate broken by the same preference order
    order = sorted(range(len(tab)), key=lambda i: (-tab.at[i, "balanced_accuracy"], not tab.at[i, "has_open_weight"],
                                                   tab.at[i, "cost"], tab.at[i, "models"]))
    ib = order[0]
    diffs = []
    for i in range(len(tab)):
        lo, hi, n_nan = _percentile_ci(boots[i] - boots[ib], alpha)
        diffs.append((tab.at[i, "balanced_accuracy"] - tab.at[ib, "balanced_accuracy"], lo, hi, n_nan))
    tab["diff_vs_best"], tab["diff_lo"], tab["diff_hi"], tab["diff_n_nan"] = zip(*diffs)
    tab["is_best"] = np.arange(len(tab)) == ib
    tab["tie"] = (tab["diff_lo"] <= 0) & (tab["diff_hi"] >= 0)
    tab.loc[ib, "tie"] = True
    ties = tab[tab["tie"]].copy()
    ties["_k"] = list(zip(~ties["has_open_weight"], ties["cost"], -ties["balanced_accuracy"], ties["models"]))
    pick = ties.sort_values("_k").index[0]
    tab["chosen"] = tab.index == pick
    tab = tab.sort_values(["balanced_accuracy", "models"], ascending=[False, True]).reset_index(drop=True)
    chosen = [tab.loc[tab["chosen"], c].iloc[0] for c in ("m1", "m2", "m3")]
    best = tab.loc[tab["is_best"], "models"].iloc[0]
    why = ("best triple" if tab.loc[tab["chosen"], "is_best"].iloc[0]
           else f"tied with best ({best}); preferred by open-weight member, then cost")
    out.update(chosen=chosen, fallback=None, table=tab, best=best,
               reason=f"{len(triples)} eligible triples, {int(tab['tie'].sum())} tied with best; chosen: {why}")
    return out


# --------------------------------------------------------------------------- §8.2 two-phase estimator
def _p_cells(ncnt):
    """ncnt (..., 3 cells, 3 labels [correct, wrong, cannot_tell]) -> p_cond, p_low, p_up, a (assessable share),
    each (..., 3)."""
    c, w, ct = ncnt[..., 0], ncnt[..., 1], ncnt[..., 2]
    n = c + w + ct
    with np.errstate(invalid="ignore", divide="ignore"):
        return c / (c + w), c / n, (c + ct) / n, (c + w) / n


def _two_phase_from(W, p_low, p_up, a):
    """W (..., 4: correct, wrong, unresolved, no_input); p_low, p_up, a (..., 3) per cell, where a_h is the share
    of the cell that the reference labellers could assess (correct or wrong).

    Returns (conditional, lower, upper, assessable share). The conditional estimate is the ratio
        sum_h W_h P(correct | h) / sum_h W_h P(assessable | h) = P(correct | assessable, has text),
    i.e. reference cannot_tell is removed from numerator and denominator at the population level. (Averaging the
    per-cell conditional p_h with weights W_h instead is biased when cannot_tell rates differ between cells.)
    """
    Wc = W[..., :3]

    def wsum(p):   # cells with no weight contribute nothing, even if p is undefined there
        return np.where(Wc > 0, Wc * np.nan_to_num(p, nan=0.0), 0.0).sum(-1)

    low, assess = wsum(p_low), wsum(a)
    with np.errstate(invalid="ignore", divide="ignore"):
        cond = np.where(assess > 0, low / np.where(assess > 0, assess, 1.0), np.nan)
    return cond, low, wsum(p_up) + W[..., 3], assess


def _s2_counts(s2, verdict_col, reference_col):
    return np.array([[int(((s2[verdict_col] == h) & (s2[reference_col] == k)).sum()) for k in LABELS] for h in CELLS],
                    dtype=np.int64)


JEFFREYS = 0.5


def _boot_s2(ncnt, n_boot, rng, prior=JEFFREYS):
    """Bayesian bootstrap of S2 within each cell: (n_boot, 3 cells, 3 labels) label probabilities drawn from
    Dirichlet(counts + prior) (Jeffreys prior by default). Unlike multinomial resampling it is never degenerate:
    a cell observed 100/100 correct still varies, so the interval reflects the chance of unseen errors.
    Cells with no S2 links get prior-only draws; they always have zero S1 weight (empty cells with weight raise)."""
    out = np.empty((n_boot, 3, 3))
    for j in range(3):
        out[:, j, :] = rng.dirichlet(ncnt[j].astype(float) + prior, size=n_boot)
    return out


def two_phase_estimate(s1, s2, domain, verdict_col, reference_col, n_boot=config.N_BOOT, seed=config.SEED,
                       domain_col="domain", id_col=None, alpha=ALPHA):
    """Two-phase stratified estimate of precision P(reference correct) for one domain (SPEC §8.2).

    s1: one row per S1 link of the domain(s); verdict_col in {correct, wrong, unresolved, no_input}.
    s2: the reference-labelled S2 rows; verdict_col is the S1 cell (correct/wrong/unresolved), reference_col in LABELS.
    Versions: conditional (reference cannot_tell and no_input excluded: sum_h W_h P(correct|h) / sum_h W_h
    P(assessable|h), see _two_phase_from), lower (both counted wrong), upper (both counted correct).
    CI: nested bootstrap. S1 is resampled within the domain (cell counts are multinomial, which is exactly row
    resampling); each S2 cell's label probabilities are then drawn from Dirichlet(counts + 0.5) (Bayesian
    bootstrap with a Jeffreys prior, never degenerate). Point estimates use the observed counts. If id_col is given, every S2 link must be an S1 link of
    the domain with the same verdict.
    """
    a = s1[s1[domain_col] == domain]
    b = s2[s2[domain_col] == domain]
    if len(a) == 0:
        raise ValueError(f"two_phase_estimate: no S1 links in domain {domain!r}")
    _check_values(a[verdict_col], CELLS + [NO_INPUT], f"S1 {verdict_col}")
    _check_values(b[verdict_col], CELLS, f"S2 {verdict_col} (no_input links are never in S2)")
    _check_values(b[reference_col], LABELS, f"S2 {reference_col} (unlabelled S2 rows are not allowed)")
    if id_col is not None:
        if a[id_col].duplicated().any():
            raise ValueError(f"S1 domain {domain!r}: duplicate {id_col}")
        if b[id_col].duplicated().any():
            raise ValueError(f"S2 domain {domain!r}: duplicate {id_col}")
        vmap = dict(zip(a[id_col], a[verdict_col]))
        notin = [i for i in b[id_col] if i not in vmap]
        if notin:
            raise ValueError(f"S2 domain {domain!r}: {len(notin)} links not in S1, e.g. {notin[:5]}")
        mism = int((b[id_col].map(vmap) != b[verdict_col]).sum())
        if mism:
            raise ValueError(f"S2 domain {domain!r}: {mism} links whose cell differs from their S1 verdict")

    Ncnt = np.array([int((a[verdict_col] == h).sum()) for h in CELLS + [NO_INPUT]], dtype=np.int64)
    ncnt = _s2_counts(b, verdict_col, reference_col)
    n_h = ncnt.sum(1)
    for j, h in enumerate(CELLS):
        if Ncnt[j] > 0 and n_h[j] == 0:
            raise ValueError(f"domain {domain!r}: cell {h!r} has {Ncnt[j]} S1 links but no S2 links; "
                             "a stratum cannot be dropped")
        if n_h[j] > Ncnt[j]:
            raise ValueError(f"domain {domain!r}: cell {h!r} has more S2 links ({n_h[j]}) than S1 links ({Ncnt[j]})")
    N = int(Ncnt.sum())
    W = Ncnt / N
    p_cond, p_low, p_up, a_h = _p_cells(ncnt.astype(float))
    est = _two_phase_from(W, p_low, p_up, a_h)

    rng = np.random.default_rng(seed)
    Wb = rng.multinomial(N, W, size=n_boot) / N
    _, bl, bu, ba = _p_cells(_boot_s2(ncnt, n_boot, rng))
    draws = _two_phase_from(Wb, bl, bu, ba)

    res = {"domain": domain, "n_s1": N, "n_s2": int(n_h.sum()), "n_boot": int(n_boot)}
    warn = []
    for name, e, d in zip(("conditional", "lower", "upper"), est[:3], draws[:3]):
        lo, hi, n_nan = _percentile_ci(d, alpha)
        res[name] = {"estimate": float(e), "lo": lo, "hi": hi, "n_nan": n_nan}
        if n_nan:
            warn.append(f"{name}: {n_nan} bootstrap draws undefined (no assessable link in the resample)")
    res["estimate"] = res["conditional"]["estimate"]
    res["assessable_share"] = float(est[3])          # estimated share of the domain the reference labellers could assess
    res["no_input_share"] = float(W[3])
    res["W_h"] = dict(zip(CELLS + [NO_INPUT], W.tolist()))
    res["N_h"] = dict(zip(CELLS + [NO_INPUT], Ncnt.tolist()))
    res["n_h"] = dict(zip(CELLS, n_h.tolist()))
    res["p_h"] = pd.DataFrame({"conditional": p_cond, "lower": p_low, "upper": p_up, "assessable": a_h},
                              index=CELLS)
    res["s2_label_counts"] = pd.DataFrame(ncnt, index=pd.Index(CELLS, name="cell"), columns=LABELS)
    if np.isnan(est[0]):
        warn.append("conditional estimate undefined (no assessable link)")
    res["warnings"] = warn
    return res


def srs_estimate(df, reference_col, no_input_col=None, z=1.96):
    """No-panel fallback: simple proportion of reference-correct with Wilson CIs, in the same three versions.

    If no_input_col (bool) is given, those rows need no reference label; they are excluded from the conditional
    estimate and counted wrong (lower) / correct (upper). All other rows must have a valid label.
    """
    ni = np.zeros(len(df), bool)
    if no_input_col is not None:
        if df[no_input_col].isna().any():
            raise ValueError(f"{no_input_col} has missing values")
        ni = df[no_input_col].astype(bool).to_numpy()
    lab = df[reference_col][~ni]
    _check_values(lab, LABELS, reference_col)
    kc, kw, kct = (int((lab == x).sum()) for x in LABELS)
    n_ni, N = int(ni.sum()), int(len(df))
    out = {"n": N, "n_correct": kc, "n_wrong": kw, "n_cannot_tell": kct, "n_no_input": n_ni}
    for name, k, n in (("conditional", kc, kc + kw), ("lower", kc, N), ("upper", kc + kct + n_ni, N)):
        p, lo, hi = wilson(k, n, z)
        out[name] = {"estimate": p, "lo": lo, "hi": hi, "k": k, "n": n}
    out["estimate"] = out["conditional"]["estimate"]
    return out


# --------------------------------------------------------------------------- aggregate AI precision
def weighted_ai_precision(per_concept_df, n_boot=config.N_BOOT, seed=config.SEED, s2=None, verdict_col="verdict",
                          reference_col="reference_label", n_links_col="n_links", resample_concepts=False, alpha=ALPHA):
    """Link-weighted precision across concepts: sum_c n_links_c * prec_c / sum_c n_links_c.

    Two modes.
    - s2 is None: per_concept_df has columns n (links sampled) and n_correct; prec_c = n_correct / n; one version.
      Within-concept resampling is binomial(n_c, prec_c) (= resampling the concept's binary outcomes).
    - s2 given (A1's S2 rows, verdict_col and reference_col): per_concept_df has panel-verdict counts per concept in
      columns correct, wrong, unresolved and optionally no_input. prec_c = sum_h W_hc p_h with p_h from s2 (shared
      across concepts), in the three versions of two_phase_estimate. The conditional aggregate is
      P(correct | assessable) over links: each concept weighted by its estimated assessable links. The bootstrap
      also draws S2 cell probabilities (Dirichlet, as in two_phase_estimate). Sharing p_h across concepts assumes that, within a verdict cell, the reference-correct
      rate does not vary with concept size.
    Bootstrap: by default (resample_concepts=False) the concepts are fixed and only link sampling is resampled
    (within each concept, plus S2): A1 includes all 316 AI concepts, so the population of concepts is fixed and
    contributes no sampling variance. resample_concepts=True adds a between-concept (super-population) step,
    drawing concepts with replacement and then a fresh within-concept resample for every drawn concept.
    """
    d = per_concept_df.reset_index(drop=True)
    Nl = pd.to_numeric(d[n_links_col], errors="raise").to_numpy(float)
    if np.isnan(Nl).any() or (Nl < 0).any():
        raise ValueError(f"{n_links_col} must be non-negative and present")
    C = len(d)
    if C == 0:
        raise ValueError("weighted_ai_precision: empty per-concept table")
    rng = np.random.default_rng(seed)
    cidx = rng.integers(0, C, size=(n_boot, C)) if resample_concepts else np.tile(np.arange(C), (n_boot, 1))

    if s2 is None:
        n = d["n"].to_numpy(np.int64)
        k = d["n_correct"].to_numpy(np.int64)
        if ((k < 0) | (k > n)).any() or (n == 0).any() or (n > Nl).any():
            raise ValueError("weighted_ai_precision: need 0 <= n_correct <= n <= n_links and n > 0")
        p = np.divide(k, n, out=np.zeros(C), where=n > 0)
        est = float((Nl * p).sum() / Nl.sum())
        kb = rng.binomial(n[cidx], p[cidx])
        pb = np.divide(kb, n[cidx], out=np.zeros(kb.shape), where=n[cidx] > 0)
        wb = Nl[cidx]
        draws = (wb * pb).sum(1) / wb.sum(1)
        lo, hi, n_nan = _percentile_ci(draws, alpha)
        return {"estimate": est, "lo": lo, "hi": hi, "n_nan": n_nan, "n_concepts": C, "n_links": float(Nl.sum()),
                "n_boot": int(n_boot), "resample_concepts": resample_concepts,
                "per_concept": d.assign(precision=p)}

    cols = CELLS + [NO_INPUT]
    cnt = np.column_stack([d[c].to_numpy(np.int64) if c in d else np.zeros(C, np.int64) for c in cols])
    n = cnt.sum(1)
    if (cnt < 0).any() or (n == 0).any() or (n > Nl).any():
        raise ValueError("weighted_ai_precision: verdict counts must be >= 0, with 0 < n <= n_links")
    _check_values(s2[verdict_col], CELLS, f"S2 {verdict_col}")
    _check_values(s2[reference_col], LABELS, f"S2 {reference_col}")
    ncnt = _s2_counts(s2, verdict_col, reference_col)
    for j, h in enumerate(CELLS):
        if cnt[:, j].sum() > 0 and ncnt[j].sum() == 0:
            raise ValueError(f"cell {h!r} has S1 links but no S2 links; a stratum cannot be dropped")
    W = cnt / n[:, None]

    def aggregate(Wc, Nw, p_low, p_up, a):
        # Wc (..., C, 4), Nw (..., C), p_*/a (..., 3) shared over concepts
        cond, low, up, assess = _two_phase_from(Wc, p_low[..., None, :], p_up[..., None, :], a[..., None, :])
        with np.errstate(invalid="ignore", divide="ignore"):
            agg_cond = (Nw * low).sum(-1) / (Nw * assess).sum(-1)       # P(correct | assessable), link-weighted
            return agg_cond, (Nw * low).sum(-1) / Nw.sum(-1), (Nw * up).sum(-1) / Nw.sum(-1), cond, low, up

    p_cond, p_low, p_up, a_h = _p_cells(ncnt.astype(float))
    e_cond, e_low, e_up, c_cond, c_low, c_up = aggregate(W, Nl, p_low, p_up, a_h)
    Wb = rng.multinomial(n[cidx], W[cidx]) / n[cidx][..., None]
    _, bl, bu, ba = _p_cells(_boot_s2(ncnt, n_boot, rng))
    b_cond, b_low, b_up = aggregate(Wb, Nl[cidx], bl, bu, ba)[:3]
    res = {"n_concepts": C, "n_links": float(Nl.sum()), "n_boot": int(n_boot), "resample_concepts": resample_concepts,
           "p_h": pd.DataFrame({"conditional": p_cond, "lower": p_low, "upper": p_up, "assessable": a_h},
                               index=CELLS),
           "per_concept": d.assign(precision_conditional=c_cond, precision_lower=c_low, precision_upper=c_up)}
    for name, e, b in (("conditional", e_cond, b_cond), ("lower", e_low, b_low), ("upper", e_up, b_up)):
        lo, hi, n_nan = _percentile_ci(b, alpha)
        res[name] = {"estimate": float(e), "lo": lo, "hi": hi, "n_nan": n_nan}
    res["estimate"] = res["conditional"]["estimate"]
    return res


# --------------------------------------------------------------------------- §8.3 concept flags
def concept_flags(df, n_col, wrong_col, h0=config.FLAG_H0_ERROR, q=config.FLAG_BH_Q):
    """One-sided exact binomial test of H0: error <= h0 per concept (p = P(X >= k | n, h0)), then
    Benjamini-Hochberg at q. Flagged concepts are candidates, not findings. Returns a copy of df with
    error_rate, p_value, p_bh, p_rank (1 = smallest p) and flag."""
    n = pd.to_numeric(df[n_col], errors="raise")
    k = pd.to_numeric(df[wrong_col], errors="raise")
    if n.isna().any() or k.isna().any():
        raise ValueError("concept_flags: missing n or wrong counts")
    n, k = n.to_numpy(), k.to_numpy()
    if (n != np.round(n)).any() or (k != np.round(k)).any() or (k < 0).any() or (k > n).any():
        raise ValueError("concept_flags: counts must be integers with 0 <= wrong <= n")
    n, k = n.astype(np.int64), k.astype(np.int64)
    p = sps.binom.sf(k - 1, n, h0)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    p_bh = np.empty(m)
    p_bh[order] = adj
    rank = np.empty(m, np.int64)
    rank[order] = np.arange(1, m + 1)
    out = df.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["error_rate"] = k / n
    out["p_value"] = p
    out["p_bh"] = p_bh
    out["p_rank"] = rank
    out["flag"] = p_bh <= q
    return out
