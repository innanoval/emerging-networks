"""Blind annotation sheets (Excel) out, and strict import back (SPEC §5.4, §10.4).

Export: one workbook per annotator. Rows are shuffled per annotator. The sheet shows only the frozen input and
holds no model output, stratum or machine label. The row -> item key is kept in a separate file that
annotators never see.
Import: every exported row must come back exactly once, with a valid answer; anything else fails loudly.
"""
import hashlib
import json
import random
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ANSWERS = ["correct", "wrong", "cannot_tell"]
COLS = [("row", 6), ("paper_title", 45), ("paper_abstract", 90), ("concept", 24), ("concept_label", 20),
        ("concept_aliases", 30), ("concept_description", 40), ("wikipedia", 30),
        ("ANSWER", 13), ("supporting_phrase", 30), ("note", 30)]


def export(sample: pd.DataFrame, set_name: str, annotator: str, out_dir, seed: int):
    """sample needs columns: item (unique), state (dict or JSON string, from textsource.prepare_input)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if sample["item"].duplicated().any():
        raise ValueError("duplicate items in sample")
    if sample["state"].isna().any():
        raise ValueError("sample contains no_input links; they are counted separately and must not be sent to annotators")
    rows = sample[["item", "state"]].copy()
    rows["state"] = rows["state"].map(lambda s: s if isinstance(s, dict) else json.loads(s))
    order = list(range(len(rows)))
    random.Random(f"{seed}-{set_name}-{annotator}").shuffle(order)
    rows = rows.iloc[order].reset_index(drop=True)
    rows["row"] = range(1, len(rows) + 1)

    wb = Workbook()
    ws = wb.active
    ws.title = "links"
    ws.append([c for c, _ in COLS])
    for c in ws[1]:
        c.font = Font(bold=True)
    for i, (_, w) in enumerate(COLS, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for r in rows.itertuples():
        s = r.state
        ws.append([r.row, s["paper_title"], s["paper_abstract"], s["concept"], s["concept_label"],
                   s["concept_aliases"], s["concept_description"], s["concept_wikipedia_url"], None, None, None])
        ws.cell(ws.max_row, 8).hyperlink = s["concept_wikipedia_url"]
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ans_col = [c for c, _ in COLS].index("ANSWER") + 1
    letter = ws.cell(1, ans_col).column_letter
    dv = DataValidation(type="list", formula1='"' + ",".join(ANSWERS) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Invalid answer", error="Choose correct, wrong or cannot_tell")
    ws.add_data_validation(dv)
    dv.add(f"{letter}2:{letter}{len(rows) + 1}")
    fill = PatternFill("solid", fgColor="FFF2CC")
    for i in range(2, len(rows) + 2):
        ws.cell(i, ans_col).fill = fill
    ws.freeze_panes = "B2"
    xlsx = out_dir / f"{set_name}_{annotator}.xlsx"
    wb.save(xlsx)

    key = rows[["row", "item"]].copy()
    key["sha"] = rows["state"].map(lambda s: hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:16])
    key_path = out_dir / "_keys" / f"{set_name}_{annotator}_key.csv"
    key_path.parent.mkdir(exist_ok=True)
    key.to_csv(key_path, index=False)
    print(f"[sheets] {xlsx.name}: {len(rows)} rows; key -> {key_path}")
    return xlsx, key_path


def import_labels(xlsx, key_path, allow_incomplete=False):
    """Read a filled sheet back. Returns DataFrame item, answer, supporting_phrase, note. Fails on any mismatch."""
    key = pd.read_csv(key_path)
    wb = load_workbook(xlsx, read_only=True)
    try:
        rows = list(wb.active.iter_rows(values_only=True))
    finally:
        wb.close()   # read-only workbooks keep the file open on Windows until closed
    header = list(rows[0])
    if header[:len(COLS)] != [c for c, _ in COLS]:
        raise ValueError(f"{xlsx}: header changed: {header}")
    df = pd.DataFrame(rows[1:], columns=header).dropna(how="all")
    problems = []
    if df["row"].duplicated().any():
        problems.append(f"duplicate row numbers: {sorted(df.loc[df['row'].duplicated(), 'row'])[:10]}")
    missing = sorted(set(key["row"]) - set(df["row"]))
    extra = sorted(set(df["row"]) - set(key["row"]))
    if missing:
        problems.append(f"{len(missing)} rows deleted from the sheet: {missing[:10]}")
    if extra:
        problems.append(f"{len(extra)} unknown rows: {extra[:10]}")
    df["ANSWER"] = df["ANSWER"].map(lambda v: str(v).strip().lower() if v is not None else None)
    bad = df[df["ANSWER"].notna() & ~df["ANSWER"].isin(ANSWERS)]
    if len(bad):
        problems.append(f"{len(bad)} invalid answers, e.g. rows {bad['row'].tolist()[:10]}")
    blank = df[df["ANSWER"].isna()]
    if len(blank) and not allow_incomplete:
        problems.append(f"{len(blank)} rows without an answer, e.g. rows {blank['row'].tolist()[:10]}")
    if problems:
        raise ValueError(f"{Path(xlsx).name}: " + "; ".join(problems))
    out = key.merge(df[["row", "ANSWER", "supporting_phrase", "note"]], on="row", how="left", validate="one_to_one")
    assert len(out) == len(key)
    out = out.rename(columns={"ANSWER": "answer"})
    print(f"[sheets] imported {Path(xlsx).name}: {len(out)} rows, answers {out['answer'].value_counts(dropna=False).to_dict()}")
    return out[["item", "answer", "supporting_phrase", "note"]]


if __name__ == "__main__":
    # self-test: round trip with a fake sample, then tampering must be detected
    import shutil
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    st = {"paper_title": "T", "paper_abstract": "A", "concept": "Markov chain", "concept_label": "Markov chain",
          "concept_aliases": "Markov process", "concept_description": "d",
          "concept_wikipedia_url": "https://en.wikipedia.org/wiki/Markov_chain"}
    s = pd.DataFrame({"item": [f"W{i}|C" for i in range(5)], "state": [st] * 5})
    x, k = export(s, "S0", "test", tmp, 1)
    wb = load_workbook(x)
    ws = wb.active
    for i, a in zip(range(2, 7), ["correct", "wrong", "Cannot_tell ", "correct", "wrong"]):
        ws.cell(i, 9).value = a
    wb.save(x)
    got = import_labels(x, k)
    assert sorted(got["item"]) == sorted(s["item"]) and got["answer"].isin(ANSWERS).all()
    ws.delete_rows(3)
    wb.save(x)
    try:
        import_labels(x, k)
        raise AssertionError("deleted row not detected")
    except ValueError as e:
        print("detected:", e)
    shutil.rmtree(tmp)
    print("sheets self-test passed")
