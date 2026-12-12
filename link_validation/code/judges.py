"""Strong-LLM reference judges (SPEC v0.3 §5.4).

Judges fill the SAME blind sheets the reference labellers would, so phases.reference_labels / estimate import them with the same strict
checks. Two independent judges label each set; a third model adjudicates disagreements.

  python judges.py prepare S0 fable          # export blind sheet S0_fable.xlsx and batches for the judge
  python judges.py prepare S0adj opus        # batches from the adjudication sheet made by `run.py reference_labels`
  python judges.py collect S0 fable          # validate the judge's answers and write them into the sheet

Batch files:  reference_labels/judges/<set>_<judge>/batch_NN.json      rows shown to the judge
Answers:      reference_labels/judges/<set>_<judge>/batch_NN.out.json  [{"row": int, "answer": ..., "supporting_phrase": ...,
                                                               "note": ...}, ...]  (exactly the batch's rows)
The judge prompt is protocol/JUDGE_PROMPT.md; its sha256 is stored with every batch.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

import config as C
import sheets

PROMPTS = {"strict": C.ROOT / "protocol" / "JUDGE_PROMPT.md",
           "lenient": C.ROOT / "protocol" / "JUDGE_PROMPT_LENIENT.md"}
BATCH = {"strict": 25, "lenient": 50}
ADJ_EXTRA = ["answer_A", "phrase_A", "note_A", "answer_B", "phrase_B", "note_B"]
# Set names: S0 (strict), S0adj (strict adjudication), S0L (lenient question on the S0 links), S0Ladj.


def _variant(set_name):
    base = set_name[:-3] if set_name.endswith("adj") else set_name
    return ("lenient", base[:-1]) if base.endswith("L") else ("strict", base)


def _dir(set_name, judge):
    return C.REFERENCE_LABELS / "judges" / f"{set_name}_{judge}"


def _prompt_sha(set_name):
    return hashlib.sha256(PROMPTS[_variant(set_name)[0]].read_bytes()).hexdigest()


def _read_sheet(x):
    wb = load_workbook(x, read_only=True)
    try:
        rows = list(wb.active.iter_rows(values_only=True))
    finally:
        wb.close()
    return pd.DataFrame(rows[1:], columns=rows[0]).dropna(how="all")


def prepare(set_name, judge):
    x = C.REFERENCE_LABELS / f"{set_name}_{judge}.xlsx"
    if not x.exists():
        if set_name.endswith("adj"):
            sys.exit(f"{x} not found: run `python run.py reference_labels S0 --annotators <j1>,<j2> --adjudicator {judge}` first")
        df = pd.read_parquet(C.SAMPLES / f"{_variant(set_name)[1]}.parquet")
        df = df[df["state"].notna()]
        sheets.export(df[["item", "state"]], set_name, judge, C.REFERENCE_LABELS, C.SEED)
    df = _read_sheet(x)
    if df["ANSWER"].notna().any():
        sys.exit(f"{x.name} already has answers; refusing to prepare it again")
    cols = ["row", "paper_title", "paper_abstract", "concept", "concept_label", "concept_aliases",
            "concept_description", "wikipedia"] + [c for c in ADJ_EXTRA if c in df.columns]
    d = _dir(set_name, judge)
    d.mkdir(parents=True, exist_ok=True)
    rows = df[cols].astype(object).where(df[cols].notna(), None).to_dict("records")
    n = 0
    bs = BATCH[_variant(set_name)[0]]
    for i in range(0, len(rows), bs):
        n += 1
        (d / f"batch_{n:02d}.json").write_text(json.dumps(
            {"set": set_name, "judge": judge, "prompt_sha256": _prompt_sha(set_name), "prompt": PROMPTS[_variant(set_name)[0]].name, "adjudication": set_name.endswith("adj"),
             "rows": rows[i:i + bs]}, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"[judges] {set_name}/{judge}: {len(rows)} rows in {n} batches -> {d}")


def _parse_answers(text):
    """Accept a JSON array, possibly wrapped in prose or ``` fences; return the list."""
    m = re.search(r"\[\s*\{.*\}\s*\]", text, re.S)
    if not m:
        raise ValueError("no JSON array of answers found")
    return json.loads(m.group(0))


def collect(set_name, judge):
    d = _dir(set_name, judge)
    x = C.REFERENCE_LABELS / f"{set_name}_{judge}.xlsx"
    batches = sorted(d.glob("batch_[0-9][0-9].json"))
    if not batches:
        sys.exit(f"no batches in {d}")
    problems, answers = [], {}
    for b in batches:
        spec = json.loads(b.read_text(encoding="utf8"))
        if spec["prompt_sha256"] != _prompt_sha(set_name):
            problems.append(f"{b.name}: judge prompt changed since the batch was prepared")
        out = b.with_suffix(".out.json")
        if not out.exists():
            problems.append(f"{out.name}: missing (judge has not answered this batch)")
            continue
        try:
            got = _parse_answers(out.read_text(encoding="utf8"))
        except (ValueError, json.JSONDecodeError) as e:
            problems.append(f"{out.name}: unreadable ({e})")
            continue
        want = {int(r["row"]) for r in spec["rows"]}
        seen = [int(a.get("row", -1)) for a in got]
        if sorted(seen) != sorted(want):
            problems.append(f"{out.name}: rows {sorted(set(seen) ^ want)[:10]} missing or unexpected; "
                            f"duplicates {[r for r in set(seen) if seen.count(r) > 1][:10]}")
        for a in got:
            ans = str(a.get("answer", "")).strip().lower()
            if ans not in C.LABELS:
                problems.append(f"{out.name}: row {a.get('row')} has invalid answer {a.get('answer')!r}")
            answers[int(a.get("row", -1))] = (ans, a.get("supporting_phrase"), a.get("note"))
    if problems:
        raise ValueError(f"{set_name}/{judge}: judge answers do not reconcile: " + "; ".join(problems[:20]))
    wb = load_workbook(x)
    ws = wb.active
    hdr = [c.value for c in ws[1]]
    ci = {h: hdr.index(h) + 1 for h in ("row", "ANSWER", "supporting_phrase", "note")}
    filled = 0
    for r in range(2, ws.max_row + 1):
        row = ws.cell(r, ci["row"]).value
        if row is None:
            continue
        ans, phrase, note = answers[int(row)]
        ws.cell(r, ci["ANSWER"]).value = ans
        ws.cell(r, ci["supporting_phrase"]).value = phrase
        ws.cell(r, ci["note"]).value = note
        filled += 1
    wb.save(x)
    assert filled == len(answers), (filled, len(answers))
    key = C.REFERENCE_LABELS / "_keys" / f"{set_name}_{judge}_key.csv"
    lab = sheets.import_labels(x, key)          # strict round trip: every row once, valid answers
    print(f"[judges] {set_name}/{judge}: {filled} answers written and re-imported: "
          f"{lab['answer'].value_counts().to_dict()}")


def _labels(set_name, judge):
    return sheets.import_labels(C.REFERENCE_LABELS / f"{set_name}_{judge}.xlsx",
                                C.REFERENCE_LABELS / "_keys" / f"{set_name}_{judge}_key.csv").set_index("item")


def adjudicate(set_name, judges, adjudicator):
    """Agreement of two judges on set_name and, for disagreements, an adjudication sheet <set>adj_<adjudicator>.
    Once that sheet is collected, writes reference_labels/<set>_final.parquet (one final label per item)."""
    a, b = judges.split(",")
    la, lb = _labels(set_name, a), _labels(set_name, b)
    if set(la.index) != set(lb.index):
        raise ValueError(f"{set_name}: the two judges labelled different items")
    m = la[["answer", "supporting_phrase", "note"]].join(lb[["answer", "supporting_phrase", "note"]], lsuffix="_1", rsuffix="_2")
    from sklearn.metrics import cohen_kappa_score
    agree = (m.answer_1 == m.answer_2)
    print(f"[judges] {set_name}: {a} vs {b}: raw agreement {agree.mean():.3f}, kappa "
          f"{cohen_kappa_score(m.answer_1, m.answer_2):.3f}, disagreements {int((~agree).sum())}")
    print(pd.crosstab(m.answer_1, m.answer_2).to_string())
    dis = m[~agree]
    adj_set = f"{set_name}adj"
    x = C.REFERENCE_LABELS / f"{adj_set}_{adjudicator}.xlsx"
    if len(dis) and not x.exists():
        df = pd.read_parquet(C.SAMPLES / f"{_variant(set_name)[1]}.parquet").set_index("item")
        xx, k = sheets.export(df.loc[dis.index, ["state"]].reset_index(), adj_set, adjudicator, C.REFERENCE_LABELS, C.SEED)
        key = pd.read_csv(k)
        wb = load_workbook(xx)
        ws = wb.active
        c0 = len(sheets.COLS) + 1
        for j, h in enumerate(ADJ_EXTRA):
            ws.cell(1, c0 + j).value = h
        for row, item in zip(key["row"], key["item"]):
            r = dis.loc[item]
            for j, v in enumerate([r.answer_1, r.supporting_phrase_1, r.note_1, r.answer_2, r.supporting_phrase_2, r.note_2]):
                ws.cell(int(row) + 1, c0 + j).value = None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
        wb.save(xx)
        print(f"[judges] adjudication sheet {xx.name} ({len(dis)} rows); next: prepare {adj_set} {adjudicator}")
        return
    final = m.answer_1.copy()
    if len(dis):
        lc = _labels(adj_set, adjudicator)
        if set(lc.index) != set(dis.index):
            raise ValueError(f"{adj_set}: adjudicated items differ from the disagreements")
        final.loc[dis.index] = lc.loc[dis.index, "answer"]
    out = pd.DataFrame({"item": final.index, "final_label": final.values, "label_1": m.answer_1.values,
                        "label_2": m.answer_2.values, "adjudicated": (~agree).values})
    out.to_parquet(C.REFERENCE_LABELS / f"{set_name}_final.parquet", index=False)
    print(f"[judges] {set_name}_final.parquet: {len(out)} items, {out.final_label.value_counts().to_dict()}")


if __name__ == "__main__":
    cmd, set_name = sys.argv[1:3]
    if cmd == "adjudicate":
        adjudicate(set_name, sys.argv[3], sys.argv[4])
    else:
        {"prepare": prepare, "collect": collect}[cmd](set_name, sys.argv[3])
