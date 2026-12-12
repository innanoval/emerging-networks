"""Per-concept verdicts of the confirmation round (sample_confirm.py) from the reference judges' final labels.

    python confirm_analyze.py      # needs reference_labels/C_final.parquet and reference_labels/CL_final.parquet (judges.py adjudicate)

Writes confirm/confirm.md, confirm/per_concept.csv and confirm/confirmed.csv (column `concept`: the confirmed
problem concepts, input for the sensitivity analysis). The decision rule is the one fixed in confirm/C_design.json.
"""
import json

import pandas as pd

import config as C
from phases import _md
from stats import wilson

CONFIRM = C.ROOT / "confirm"
THRESH = 0.20


def per_concept(final, sample, tag):
    d = final.merge(sample[["item", "concept"]], on="item", how="left", validate="one_to_one")
    if d["concept"].isna().any() or len(d) != len(sample) or set(d["item"]) != set(sample["item"]):
        raise RuntimeError(f"{tag}: final labels do not match the C sample item-for-item")
    rows = []
    for c, g in d.groupby("concept"):
        k, n_c = int((g.final_label == "wrong").sum()), int((g.final_label == "correct").sum())
        p, lo, hi = wilson(k, k + n_c)
        rows.append({"concept": c, f"{tag}_n": len(g), f"{tag}_wrong": k, f"{tag}_cannot_tell": len(g) - k - n_c,
                     f"{tag}_rate": p, f"{tag}_lo": lo, f"{tag}_hi": hi,
                     f"{tag}_adjudicated": int(g.adjudicated.sum())})
    return pd.DataFrame(rows), d


def kappa(final):
    from sklearn.metrics import cohen_kappa_score
    return float((final.label_1 == final.label_2).mean()), float(cohen_kappa_score(final.label_1, final.label_2))


def main():
    design = json.loads((CONFIRM / "C_design.json").read_text(encoding="utf8"))
    sample = pd.read_parquet(C.SAMPLES / "C.parquet")
    t = pd.read_csv(CONFIRM / "targets.csv")
    fs, fl = pd.read_parquet(C.REFERENCE_LABELS / "C_final.parquet"), pd.read_parquet(C.REFERENCE_LABELS / "CL_final.parquet")
    s, _ = per_concept(fs, sample, "strict")
    l, _ = per_concept(fl, sample, "lenient")
    d = t.merge(s, on="concept", how="left", validate="one_to_one").merge(l, on="concept", how="left",
                                                                          validate="one_to_one")
    if d[["strict_n", "lenient_n"]].isna().any().any() or len(d) != len(t):
        raise RuntimeError("a target concept has no judged links")
    d["confirmed"] = d["strict_lo"] > THRESH
    d["off_topic"] = d["confirmed"] & (d["lenient_lo"] > THRESH)
    d["verdict"] = d.apply(lambda r: "off-topic (wrong under both questions)" if r.off_topic else
                           ("confirmed (strict only: related but not the concept)" if r.confirmed else
                            "not confirmed"), axis=1)
    d = d.sort_values("strict_rate", ascending=False)
    d.to_csv(CONFIRM / "per_concept.csv", index=False)
    d.loc[d.confirmed, ["concept", "name"]].to_csv(CONFIRM / "confirmed.csv", index=False)
    d.loc[d.off_topic, ["concept", "name"]].to_csv(CONFIRM / "off_topic.csv", index=False)
    a_s, k_s = kappa(fs)
    a_l, k_l = kappa(fl)
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    show = pd.DataFrame({
        "concept": d["name"], "links in graph": d["n_links"],
        "S1 panel wrong (of 30)": d["wrong"].astype(int).astype(str) + " (" + d["error_rate"].map(pct) + ")",
        "strict wrong": d["strict_wrong"].astype(int).astype(str) + "/" + d["strict_n"].astype(int).astype(str)
        + " = " + d["strict_rate"].map(pct) + " [" + d["strict_lo"].map(pct) + "–" + d["strict_hi"].map(pct) + "]",
        "lenient wrong": d["lenient_wrong"].astype(int).astype(str) + "/" + d["lenient_n"].astype(int).astype(str)
        + " = " + d["lenient_rate"].map(pct) + " [" + d["lenient_lo"].map(pct) + "–" + d["lenient_hi"].map(pct) + "]",
        "verdict": d["verdict"]})
    md = (f"# Confirmation of flagged focal AI concepts\n\n"
          f"{len(sample)} fresh links ({design['rule']['n_per_concept']} per concept, none from S0/P/S1) judged by "
          f"GPT-6.2-Sol and Opus 5.5, disagreements adjudicated by Fable 5.2.\n\n"
          f"Judge agreement: strict {a_s:.3f} (κ {k_s:.3f}); lenient {a_l:.3f} (κ {k_l:.3f}).\n\n"
          f"**Rule (fixed before judging):** confirmed if the Wilson 95% lower bound of the strict wrong rate > "
          f"{THRESH:.2f}; off-topic if the lenient lower bound is also > {THRESH:.2f}. Rates exclude cannot_tell.\n\n"
          f"Confirmed: **{int(d.confirmed.sum())}** of {len(d)}; of these off-topic: **{int(d.off_topic.sum())}**.\n\n"
          + _md(show) + "\n\nIntervals are Wilson 95%. `confirmed.csv` is the exclusion list for the sensitivity "
          "analysis; `off_topic.csv` is the stricter subset.\n")
    (CONFIRM / "confirm.md").write_text(md, encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
