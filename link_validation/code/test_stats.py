"""Tests of stats.py on synthetic data with known truth. Run: python test_stats.py"""
import math
import time
import warnings

warnings.filterwarnings("ignore", message="A NumPy version")

import numpy as np
import pandas as pd

import config
import stats as st


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


# --------------------------------------------------------------------------- model_metrics / brier / repeatability
def hand_table():
    rows = ([("correct", "correct")] * 6 + [("correct", "wrong"), ("correct", "cannot_tell"),
                                           ("correct", "refusal"), ("correct", "error")]
            + [("wrong", "wrong")] * 3 + [("wrong", "correct"), ("wrong", "refusal")]
            + [("cannot_tell", "correct"), ("cannot_tell", "wrong"), ("cannot_tell", "cannot_tell")]
            + [(None, "correct")])
    return pd.DataFrame(rows, columns=["reference_label", "m"])


def test_model_metrics():
    df = hand_table()
    r = st.model_metrics(df, "reference_label", "m")
    c = r["confusion"]
    assert list(c.index) == ["correct", "wrong", "cannot_tell"]
    assert list(c.columns) == ["correct", "wrong", "cannot_tell", "refusal", "error"]
    assert c.loc["correct"].tolist() == [6, 1, 1, 1, 1]
    assert c.loc["wrong"].tolist() == [1, 3, 0, 1, 0]          # zero cells present
    assert c.loc["cannot_tell"].tolist() == [1, 1, 1, 0, 0]
    assert int(c.values.sum()) == 18                            # NaN-reference row excluded, not lost: counted below
    assert close(r["coverage"], 11 / 15)
    assert close(r["recall_wrong"], 3 / 5)
    assert close(r["fpr"], 1 / 10)
    assert close(r["specificity"], 6 / 10)
    assert close(r["balanced_accuracy"], (0.6 + 0.6) / 2)
    assert close(r["recall_wrong_covered"], 3 / 4)
    assert close(r["fpr_covered"], 1 / 7)
    assert close(r["specificity_covered"], 6 / 7)
    n = r["n"]
    assert (n["rows"], n["no_reference_label"], n["reference_labelled"], n["decisive"], n["reference_wrong"],
            n["reference_correct"], n["reference_cannot_tell"], n["covered"]) == (19, 1, 18, 15, 5, 10, 3, 11)
    assert raises(lambda: st.model_metrics(df.assign(m=df["m"].replace("error", "oops")), "reference_label", "m"))
    assert raises(lambda: st.model_metrics(df.assign(m=df["m"].replace("error", np.nan)), "reference_label", "m"))
    assert raises(lambda: st.model_metrics(df.assign(reference_label=df["reference_label"].replace("wrong", "Wrong")), "reference_label", "m"))
    print("PASS model_metrics (hand-computed 3x5 table, coverage 11/15, recall 3/5, fpr 1/10, BA 0.6, covered 3/4, 1/7)")


def test_brier_repeatability():
    df = pd.DataFrame({"reference_label": ["wrong", "correct", "correct", "cannot_tell", "wrong", None],
                       "p": [0.8, 0.1, np.nan, 0.5, 0.4, 0.9]})
    b = st.brier(df, "reference_label", "p")
    exp = ((0.8 - 1) ** 2 + (0.1 - 0) ** 2 + (0.4 - 1) ** 2) / 3
    assert close(b["brier"], exp) and b["n"] == 3 and b["n_decisive"] == 4 and close(b["coverage"], 0.75)
    assert raises(lambda: st.brier(df.assign(p=[1.2, 0, 0, 0, 0, 0]), "reference_label", "p"))
    r = pd.DataFrame({"a": ["correct", "wrong", "refusal", "error", "cannot_tell"],
                      "b": ["correct", "correct", "refusal", "cannot_tell", "cannot_tell"]})
    assert close(st.repeatability(r, "a", "b"), 3 / 5)
    print(f"PASS brier ({b['brier']:.4f} on 3 of 4 decisive) and repeatability (3/5, refusal=refusal counts)")


# --------------------------------------------------------------------------- bootstrap
def test_bootstrap():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=300), "s": np.repeat(["a", "b", "c"], 100)})
    r1 = st.bootstrap_ci(df, lambda d: d["x"].mean(), 500, 7)
    r2 = st.bootstrap_ci(df, lambda d: d["x"].mean(), 500, 7)
    assert r1 == r2, "not deterministic"
    se = df["x"].std() / math.sqrt(len(df))
    assert abs((r1["hi"] - r1["lo"]) / (2 * 1.96 * se) - 1) < 0.15
    # stratified: per-stratum size fixed -> share of stratum 'a' is exactly 1/3 in every resample
    r3 = st.bootstrap_ci(df, lambda d: (d["s"] == "a").mean(), 200, 3, strata_col="s")
    assert close(r3["lo"], 1 / 3) and close(r3["hi"], 1 / 3)
    p = st.paired_diff_ci(df, lambda d: d["x"].mean(), lambda d: d["x"].mean() - 0.5, 300, 7)
    assert close(p["lo"], 0.5) and close(p["hi"], 0.5) and close(p["estimate"], 0.5)
    print("PASS bootstrap_ci / paired_diff_ci (deterministic, width ~ normal theory, strata fixed, pairing exact)")


# --------------------------------------------------------------------------- panel verdict
def test_panel_verdict():
    T = {("correct", "correct", "correct"): "correct", ("correct", "correct", "wrong"): "correct",
         ("correct", "correct", "error"): "correct", ("wrong", "refusal", "wrong"): "wrong",
         ("wrong", "wrong", "correct"): "wrong", ("correct", "wrong", "cannot_tell"): "unresolved",
         ("correct", "refusal", "error"): "unresolved", ("cannot_tell", "cannot_tell", "cannot_tell"): "unresolved",
         ("error", "error", "wrong"): "unresolved",
         ("correct", "correct"): "correct", ("wrong", "wrong"): "wrong", ("correct", "wrong"): "unresolved",
         ("correct", "error"): "unresolved", ("refusal", "refusal"): "unresolved",
         ("correct",): "correct", ("wrong",): "wrong", ("cannot_tell",): "unresolved", ("error",): "unresolved",
         ("refusal",): "unresolved"}
    for outs, exp in T.items():
        assert st.panel_verdict(outs) == exp, (outs, st.panel_verdict(outs))
    for k in (1, 2, 3):
        keys = [o for o in T if len(o) == k]
        df = pd.DataFrame(keys, columns=[f"m{i}" for i in range(k)], index=range(100, 100 + len(keys)))
        v = st.panel_verdicts(df, list(df.columns))
        assert list(v.index) == list(df.index) and v.tolist() == [T[o] for o in keys]
    assert raises(lambda: st.panel_verdict([]))
    assert raises(lambda: st.panel_verdict(["correct"] * 4))
    assert raises(lambda: st.panel_verdict(["correct", None, "wrong"]))
    assert raises(lambda: st.panel_verdicts(pd.DataFrame({"a": ["correct", np.nan]}), ["a"]))
    print(f"PASS panel_verdict truth table ({len(T)} cases incl. 2- and 1-model panels; scalar = vectorised)")


# --------------------------------------------------------------------------- two-phase
def test_two_phase_hand():
    s1 = pd.DataFrame({"domain": "R1", "verdict": ["correct"] * 10 + ["wrong"] * 5 + ["unresolved"] * 3
                       + ["no_input"] * 2, "id": range(20)})
    s1 = pd.concat([s1, pd.DataFrame({"domain": "A1", "verdict": ["wrong"] * 4, "id": range(4)})])
    s2 = pd.DataFrame({"domain": "R1", "id": [0, 1, 2, 3, 10, 11, 15, 16],
                       "verdict": ["correct"] * 4 + ["wrong"] * 2 + ["unresolved"] * 2,
                       "reference_label": ["correct", "correct", "correct", "cannot_tell", "wrong", "correct", "correct", "wrong"]})
    r = st.two_phase_estimate(s1, s2, "R1", "verdict", "reference_label", 400, 5, id_col="id")
    assert close(r["lower"]["estimate"], 0.5 * 0.75 + 0.25 * 0.5 + 0.15 * 0.5)          # 0.575
    assert close(r["upper"]["estimate"], 0.5 * 1.0 + 0.25 * 0.5 + 0.15 * 0.5 + 0.10)    # 0.8
    # conditional = P(correct) / P(assessable) over cells: 0.575 / (0.5*0.75 + 0.25*1 + 0.15*1) = 0.7419
    assert close(r["conditional"]["estimate"], 0.575 / 0.775)
    assert close(r["assessable_share"], 0.775)
    assert close(r["no_input_share"], 0.1) and r["n_h"] == {"correct": 4, "wrong": 2, "unresolved": 2}
    assert r["W_h"]["correct"] == 0.5
    for v in ("conditional", "lower", "upper"):
        assert r[v]["lo"] <= r[v]["estimate"] <= r[v]["hi"]
    # a cell with S1 links but no S2 links must raise, never be dropped
    assert raises(lambda: st.two_phase_estimate(s1, s2[s2["verdict"] != "unresolved"], "R1", "verdict", "reference_label", 50, 1))
    # S2 link not in S1, wrong cell, unlabelled S2 row, no_input in S2
    assert raises(lambda: st.two_phase_estimate(s1, s2.assign(id=[0, 1, 2, 99, 10, 11, 15, 16]), "R1", "verdict",
                                                "reference_label", 50, 1, id_col="id"))
    assert raises(lambda: st.two_phase_estimate(s1, s2.assign(id=[0, 1, 2, 12, 10, 11, 15, 16]), "R1", "verdict",
                                                "reference_label", 50, 1, id_col="id"))
    assert raises(lambda: st.two_phase_estimate(s1, s2.assign(reference_label=s2["reference_label"].replace("wrong", np.nan)), "R1",
                                                "verdict", "reference_label", 50, 1))
    print(f"PASS two_phase_estimate hand case (lower 0.575, upper 0.800, conditional 0.7419, no_input 0.10); "
          f"empty-cell / foreign-link / unlabelled rows raise")


def simulate_two_phase(n_rep, n_boot, seed, p_correct_panel=(0.92, 0.03, 0.05), verbose=True):
    """Population 200,000 links, P(correct | assessable) = 0.9, 3% reference cannot_tell, 1% no_input.
    Panel verdict probabilities depend on the true label. S1 = 2,000 SRS; S2 per cell as config.S2_CELLS['R1']."""
    rng = np.random.default_rng(seed)
    N = 200_000
    u = rng.random(N)
    lab = np.where(u < 0.01, "no_input", np.where(u < 0.04, "cannot_tell",
                   np.where(rng.random(N) < 0.9, "correct", "wrong")))
    probs = {"correct": p_correct_panel, "wrong": (0.15, 0.75, 0.10), "cannot_tell": (0.40, 0.20, 0.40)}
    verdict = np.empty(N, dtype=object)
    verdict[lab == "no_input"] = "no_input"
    for k, p in probs.items():
        m = lab == k
        verdict[m] = rng.choice(st.CELLS, size=m.sum(), p=p)
    truth = {"conditional": (lab == "correct").sum() / np.isin(lab, ["correct", "wrong"]).sum(),
             "lower": (lab == "correct").mean(),
             "upper": np.isin(lab, ["correct", "cannot_tell", "no_input"]).mean()}
    targets = config.S2_CELLS["R1"]
    est = {k: [] for k in truth}
    cover = {k: [] for k in truth}
    width = []
    t0 = time.time()
    for rep in range(n_rep):
        i1 = rng.choice(N, 2000, replace=False)
        s1 = pd.DataFrame({"domain": "R1", "id": i1, "verdict": verdict[i1]})
        parts = []
        for cell, n_t in targets.items():
            pool = i1[verdict[i1] == cell]
            take = pool if len(pool) <= n_t else rng.choice(pool, n_t, replace=False)
            parts.append(pd.DataFrame({"domain": "R1", "id": take, "verdict": cell, "reference_label": lab[take]}))
        s2 = pd.concat(parts, ignore_index=True)
        r = st.two_phase_estimate(s1, s2, "R1", "verdict", "reference_label", n_boot, seed * 1000 + rep, id_col="id")
        for k in truth:
            est[k].append(r[k]["estimate"])
            cover[k].append(r[k]["lo"] <= truth[k] <= r[k]["hi"])
        width.append(r["conditional"]["hi"] - r["conditional"]["lo"])
    dt = time.time() - t0
    out = {k: (float(np.mean(est[k]) - truth[k]), float(np.mean(cover[k]))) for k in truth}
    if verbose:
        for k in truth:
            print(f"    {k:11s} truth {truth[k]:.4f}  bias {out[k][0]:+.4f}  95% CI coverage {out[k][1]:.3f}")
        print(f"    mean CI width (conditional) {np.mean(width):.4f}; {n_rep} reps x {n_boot} boot in {dt:.1f} s")
    return out, dt


def test_two_phase_simulation():
    # 1,000 repetitions: the Monte Carlo SE of a 95% coverage estimate is about 0.007 (0.015 with 200 reps,
    # which was too noisy to judge). S2 cells use the Dirichlet(counts + 0.5) Bayesian bootstrap.
    cases = [("ordinary panel: true-correct -> c/w/u .92/.03/.05, true-wrong -> .15/.75/.10", 11, (0.92, 0.03, 0.05)),
             ("near-perfect panel: true-correct -> .995/.003/.002 (panel-correct S2 cell often 100/100)", 12,
              (0.995, 0.003, 0.002))]
    total = 0.0
    for name, seed, pc in cases:
        print(f"  two-phase simulation, {name}:")
        out, dt = simulate_two_phase(n_rep=1000, n_boot=300, seed=seed, p_correct_panel=pc)
        total += dt
        for k, (bias, cov) in out.items():
            assert abs(bias) < 0.01, (name, k, bias)
            assert 0.925 <= cov <= 0.99, (name, k, cov)      # target >= 0.93, allowing ~1 MC SE
    print(f"PASS two_phase_estimate simulation: |bias| < 0.01 and coverage in [0.925, 0.99] for all three versions, "
          f"both panels ({total:.1f} s)")


# --------------------------------------------------------------------------- srs / wilson / weighted
def test_srs_wilson():
    p, lo, hi = st.wilson(81, 263)
    assert close(p, 81 / 263) and close(lo, 0.2553, 1e-4) and close(hi, 0.3662, 1e-4)   # Wikipedia-style check
    p, lo, hi = st.wilson(0, 10)
    assert p == 0 and lo == 0 and close(hi, 0.2775, 1e-4)
    assert all(math.isnan(x) for x in st.wilson(0, 0))
    df = pd.DataFrame({"reference_label": ["correct"] * 7 + ["wrong"] * 2 + ["cannot_tell"] + [None],
                       "ni": [False] * 10 + [True]})
    r = st.srs_estimate(df, "reference_label", no_input_col="ni")
    assert close(r["conditional"]["estimate"], 7 / 9) and close(r["lower"]["estimate"], 7 / 11)
    assert close(r["upper"]["estimate"], 9 / 11) and r["n_no_input"] == 1
    assert raises(lambda: st.srs_estimate(df, "reference_label"))          # unlabelled row without no_input flag
    print("PASS wilson (81/263 -> [0.2553, 0.3662]) and srs_estimate (7/9, 7/11, 9/11)")


def test_weighted_ai_precision():
    pc = pd.DataFrame({"concept": ["a", "b", "c"], "n_links": [1000, 100, 10], "n": [30, 30, 10],
                       "n_correct": [27, 15, 10]})
    r = st.weighted_ai_precision(pc, 500, 3)
    assert r["resample_concepts"] is False                      # default: concepts fixed (all 316 included)
    exp = (1000 * 0.9 + 100 * 0.5 + 10 * 1.0) / 1110
    assert close(r["estimate"], exp) and r["lo"] <= exp <= r["hi"]
    assert raises(lambda: st.weighted_ai_precision(pc.assign(n=[30, 30, 0]), 10, 1))
    # two-phase mode: shared p_h; hand value
    pv = pd.DataFrame({"concept": ["a", "b"], "n_links": [300, 100], "correct": [20, 10], "wrong": [5, 10],
                       "unresolved": [5, 5], "no_input": [0, 5]})
    s2 = pd.DataFrame({"verdict": ["correct"] * 4 + ["wrong"] * 2 + ["unresolved"] * 2,
                       "reference_label": ["correct"] * 3 + ["cannot_tell"] + ["wrong", "correct"] + ["correct", "wrong"]})
    r2 = st.weighted_ai_precision(pv, 300, 4, s2=s2)
    # p_low = (.75, .5, .5); p_up = (1, .5, .5); p_cond = (1, .5, .5)
    low_a = (20 * .75 + 5 * .5 + 5 * .5) / 30
    low_b = (10 * .75 + 10 * .5 + 5 * .5) / 30
    up_b = (10 * 1 + 10 * .5 + 5 * .5 + 5) / 30
    ass_a = (20 * .75 + 5 + 5) / 30
    ass_b = (10 * .75 + 10 + 5) / 30
    assert close(r2["lower"]["estimate"], (300 * low_a + 100 * low_b) / 400)
    assert close(r2["upper"]["estimate"], (300 * (25 / 30) + 100 * up_b) / 400)
    assert close(r2["conditional"]["estimate"], (300 * low_a + 100 * low_b) / (300 * ass_a + 100 * ass_b))
    assert close(r2["per_concept"]["precision_conditional"][0], low_a / ass_a)
    assert raises(lambda: st.weighted_ai_precision(pv, 10, 1, s2=s2[s2["verdict"] != "wrong"]))
    print(f"PASS weighted_ai_precision (simple {exp:.4f}; two-phase mode hand values for all three versions)")


# --------------------------------------------------------------------------- concept flags
def test_concept_flags():
    # BH by hand on a tiny example
    df = pd.DataFrame({"n": [30, 30, 30, 30], "k": [3, 12, 9, 0]})
    r = st.concept_flags(df, "n", "k")
    from scipy.stats import binom
    p = [binom.sf(k - 1, 30, 0.1) for k in df["k"]]
    assert np.allclose(r["p_value"], p)
    o = np.argsort(p)
    adj = np.minimum.accumulate((np.array(p)[o] * 4 / np.arange(1, 5))[::-1])[::-1]
    assert np.allclose(r["p_bh"].to_numpy()[o], np.minimum(adj, 1))
    assert r["flag"].tolist() == [False, True, True, False] and r["p_rank"].tolist()[1] == 1

    rng = np.random.default_rng(3)
    n_sim, C = 500, 316
    null_flags, bad_hits = [], []
    bad = np.arange(5)
    for _ in range(n_sim):
        k = rng.binomial(30, 0.10, size=C)
        null_flags.append(st.concept_flags(pd.DataFrame({"n": 30, "k": k}), "n", "k")["flag"].sum())
        k2 = k.copy()
        k2[bad] = rng.binomial(30, 0.40, size=len(bad))
        f = st.concept_flags(pd.DataFrame({"n": 30, "k": k2}), "n", "k")["flag"].to_numpy()
        bad_hits.append(f[bad].mean())
    mean_null = float(np.mean(null_flags))
    power = float(np.mean(bad_hits))
    assert mean_null < 3, mean_null
    assert power > 0.6, power
    print(f"PASS concept_flags: all 316 at 10% -> mean {mean_null:.3f} flags (any flag in "
          f"{np.mean(np.array(null_flags) > 0):.3f} of sims); 5 concepts at 40% flagged {power:.3f} of the time")


# --------------------------------------------------------------------------- choose_panel
def make_s0(seed=21):
    rng = np.random.default_rng(seed)
    reference_label = np.array(["correct"] * 300 + ["wrong"] * 80 + ["cannot_tell"] * 20, dtype=object)
    s0 = pd.DataFrame({"reference_label": reference_label, "stratum": np.where(np.arange(400) % 2 == 0, "R0", "H")})
    spec = {"A": (0.92, 0.02, 0.02), "B": (0.85, 0.04, 0.03), "C": (0.70, 0.05, 0.03),
            "E": (0.88, 0.03, 0.02), "F": (0.90, 0.25, 0.02)}          # (recall, fpr, non-coverage)
    for m, (rec, fpr, nc) in spec.items():
        u = rng.random(400)
        noncov = rng.choice(["cannot_tell", "refusal", "error"], 400)
        out = np.empty(400, dtype=object)
        w, c = reference_label == "wrong", reference_label == "correct"
        out[w] = np.where(u[w] < rec, "wrong", np.where(u[w] < rec + nc, noncov[w], "correct"))
        out[c] = np.where(u[c] < fpr, "wrong", np.where(u[c] < fpr + nc, noncov[c], "correct"))
        ct = reference_label == "cannot_tell"
        out[ct] = rng.choice(["correct", "wrong", "cannot_tell"], ct.sum())
        s0[m] = out
    s0["D"] = s0["C"]                         # D is C's twin (same outputs) from another maker, open weights
    return s0


def test_choose_panel():
    s0 = make_s0()
    models = ["A", "B", "C", "D", "E", "F"]
    makers = {"A": "MA", "B": "MB", "C": "MC", "D": "MD", "E": "MA", "F": "MF"}
    openw = {"A": False, "B": False, "C": False, "D": True, "E": False, "F": False}
    costs = {"A": 0.04, "B": 0.04, "C": 0.04, "D": 0.19, "E": 0.02, "F": 0.02}
    rep = {m: 0.95 for m in models}
    g = config.GATES
    r = st.choose_panel(s0, "reference_label", models, makers, openw, costs, g, rep, n_boot=1000, seed=5, strata_col="stratum")
    gt = r["gates"].set_index("model")
    assert gt.loc["F", "failed_gates"] == "fpr" and not gt.loc["F", "eligible"]
    assert gt.loc[["A", "B", "C", "D", "E"], "eligible"].all()
    tab = r["table"]
    trip = [set(t) for t in zip(tab["m1"], tab["m2"], tab["m3"])]
    assert len(tab) == 7, len(tab)                                   # 4 makers among 5 eligible, A/E share MA
    assert not any({"A", "E"} <= t for t in trip) and not any("F" in t for t in trip)
    best = tab[tab["is_best"]].iloc[0]
    assert best["balanced_accuracy"] == tab["balanced_accuracy"].max()
    bset = {best["m1"], best["m2"], best["m3"]}
    assert len(bset & {"C", "D"}) == 1, "test design: best triple should contain exactly one of the twins"
    twin = (bset - {"C"}) | {"D"} if "C" in bset else (bset - {"D"}) | {"C"}
    trow = tab[[t == twin for t in trip]].iloc[0]
    assert trow["tie"] and trow["diff_lo"] == 0 and trow["diff_hi"] == 0
    assert (~tab["tie"]).any(), "expected at least one clearly worse triple"
    ch = tab[tab["chosen"]].iloc[0]
    ties = tab[tab["tie"]]
    assert ch["tie"] and ch["has_open_weight"]
    assert ch["cost"] == ties.loc[ties["has_open_weight"], "cost"].min()
    assert set(r["chosen"]) == {ch["m1"], ch["m2"], ch["m3"]} and r["fallback"] is None
    print(f"    best {best['models']} BA {best['balanced_accuracy']:.3f}; ties {int(tab['tie'].sum())}/7; "
          f"chosen {ch['models']} (open weight, cost {ch['cost']:.2f})")

    # no open-weight model anywhere: cheapest tie wins, so C (0.04) beats its twin D (0.19)
    r2 = st.choose_panel(s0, "reference_label", models, makers, {m: False for m in models}, costs, g, rep, 1000, 5,
                         strata_col="stratum")
    t2 = r2["table"]
    c2 = t2[t2["chosen"]].iloc[0]
    assert c2["cost"] == t2.loc[t2["tie"], "cost"].min() and "D" not in r2["chosen"]
    # determinism
    r3 = st.choose_panel(s0, "reference_label", models, makers, openw, costs, g, rep, n_boot=1000, seed=5, strata_col="stratum")
    assert r3["chosen"] == r["chosen"] and r3["table"].equals(r["table"])

    # fallback: only A and B pass (others fail repeatability)
    rep2 = {m: (0.95 if m in ("A", "B") else 0.5) for m in models}
    f1 = st.choose_panel(s0, "reference_label", models, makers, openw, costs, g, rep2, 200, 5)
    assert f1["chosen"] == ["A", "B"] and f1["fallback"] == "one_or_two_models"
    assert set(f1["gates"].set_index("model").loc[["C", "D", "E"], "failed_gates"]) == {"repeatability"}
    # fallback: only A passes
    rep1 = {"A": 0.95}                                               # missing repeatability fails the gate
    f1b = st.choose_panel(s0, "reference_label", models, makers, openw, costs, g, rep1, 200, 5)
    assert f1b["chosen"] == ["A"] and f1b["fallback"] == "one_or_two_models"
    # fallback: none passes
    f0 = st.choose_panel(s0, "reference_label", models, makers, openw, costs, dict(g, coverage=1.01), rep, 200, 5)
    assert f0["chosen"] == [] and f0["fallback"] == "no_model" and "no model" in f0["reason"]
    # >= 3 eligible but < 3 makers: not covered by SPEC, reported, nothing chosen
    fu = st.choose_panel(s0, "reference_label", models, {m: "M" + str(i % 2) for i, m in enumerate(models)}, openw, costs,
                         g, rep, 200, 5)
    assert fu["chosen"] == [] and fu["fallback"] == "undecided"
    print("PASS choose_panel (gate failure, maker constraint, open-weight then cost tie-break, "
          "1-2 model and no-model fallbacks)")


if __name__ == "__main__":
    t0 = time.time()
    test_model_metrics()
    test_brier_repeatability()
    test_bootstrap()
    test_panel_verdict()
    test_two_phase_hand()
    test_two_phase_simulation()
    test_srs_wilson()
    test_weighted_ai_precision()
    test_concept_flags()
    test_choose_panel()
    print(f"ALL PASS ({time.time() - t0:.1f} s)")
