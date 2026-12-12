"""Confirmation set C (SPEC §8.3): fresh links for the flagged focal AI concepts, judged by the reference judges.

Why fresh links: the 30 S1 links per concept are the ones that triggered the flag, so re-judging only them would
carry the selection bias of the flag (winner's curse). C draws N_PER new links per concept (hash order, same seed
logic as the other samples), excluding every link already in S0, P, S1 (S2 is a subset of S1).

    python sample_confirm.py            # writes samples/C.parquet, confirm/targets.csv, confirm/C_design.md

Decision rule, fixed BEFORE any judging (confirm/C_design.md):
  strict wrong rate p = wrong / (correct + wrong) over the final (adjudicated) labels;
  CONFIRMED problem concept: Wilson 95% lower bound of p > 0.20;
  OFF-TOPIC (severe): the same rule holds under the lenient question as well.
"""
import json
from pathlib import Path

import duckdb
import pandas as pd

import config as C
import sample_s0 as S
from phases import _md

N_PER = 40
CONFIRM = C.ROOT / "confirm"
RULE = {"metric": "strict wrong rate over decisive final labels", "confirmed": "Wilson 95% lower bound > 0.20",
        "off_topic": "lenient wrong rate Wilson 95% lower bound > 0.20", "n_per_concept": N_PER}


def targets():
    f = pd.read_csv(C.RESULTS / "flags_per_concept.csv")
    n = pd.read_parquet(C.PROJECT / "data_processed/kg/nodes_concepts.parquet")[["concept", "rq2_focal"]]
    d = f.merge(n, on="concept", how="left", validate="one_to_one")
    if d["rq2_focal"].isna().any():
        raise RuntimeError(f"{int(d['rq2_focal'].isna().sum())} flagged concepts missing from nodes_concepts")
    t = d[(d["flag"]) & (d["rq2_focal"] == True)].sort_values("p_rank")  # noqa: E712
    if len(t) != 19:
        raise RuntimeError(f"expected 19 flagged focal concepts, found {len(t)}")
    return t[["concept", "name", "n_links", "n", "wrong", "error_rate", "p_bh"]]


def main():
    CONFIRM.mkdir(parents=True, exist_ok=True)
    t = targets()
    taken = set()
    for name in ("S0", "P", "S1"):
        taken |= set(pd.read_parquet(C.SAMPLES / f"{name}.parquet")["item"])
    con = duckdb.connect()
    parts, design = [], []
    for c, nm, nl in zip(t["concept"], t["name"], t["n_links"]):
        links = con.execute(f"SELECT doc, concept FROM '{C.EDGES}' WHERE concept = ?", [c]).df()
        if len(links) != nl:
            raise RuntimeError(f"{nm}: edges table has {len(links)} links, flags table says {nl}")
        pick, n_avail = S.draw_links(links, "C", N_PER, taken)
        if len(pick) < min(N_PER, n_avail):
            raise RuntimeError(f"{nm}: drew {len(pick)} of {n_avail}")
        pick = pick.assign(stratum="C", incl_prob=len(pick) / n_avail)
        parts.append(pick.drop(columns="k"))
        design.append({"concept": c, "name": nm, "n_links": int(nl), "available_fresh": int(n_avail),
                       "drawn": int(len(pick))})
        print(f"[C] {nm}: {len(pick)} fresh links of {n_avail} available")
    df = pd.concat(parts, ignore_index=True)
    if df.duplicated(["doc", "concept"]).any() or (df["doc"] + "|" + df["concept"]).isin(taken).any():
        raise RuntimeError("C overlaps itself or earlier samples")
    S.build_and_save(con, "C", df)
    out = pd.read_parquet(C.SAMPLES / "C.parquet")
    if len(out) != len(df) or set(out["item"]) != set(df["doc"] + "|" + df["concept"]):
        raise RuntimeError("C.parquet does not round-trip")
    t.to_csv(CONFIRM / "targets.csv", index=False)
    dz = pd.DataFrame(design)
    (CONFIRM / "C_design.json").write_text(json.dumps({"rule": RULE, "seed": C.SEED, "concepts": design}, indent=1),
                                           encoding="utf8")
    (CONFIRM / "C_design.md").write_text(
        "# Confirmation set C\n\nFresh links (not in S0, P or S1) for the 19 flagged focal AI concepts, "
        f"{N_PER} per concept, hash order with seed {C.SEED}. Judged by GPT-6.2-Sol and Opus 5.5 with the strict "
        "and the lenient question; disagreements adjudicated by Fable 5.2.\n\n"
        "**Decision rule (fixed before judging):** a concept is a *confirmed problem* if the Wilson 95% lower bound "
        "of its strict wrong rate is above 0.20; it is *off-topic* if the same holds for the lenient question.\n\n"
        + _md(dz) + f"\n\nTotal links: {len(out)}; no_input: {int(out['no_input'].sum())}\n",
        encoding="utf8")
    print(f"[C] saved {len(out)} links for {len(t)} concepts")


if __name__ == "__main__":
    main()
