"""RQ1 validation: open LLMs as judges of burstiness, run locally through Ollama.

Three tasks on the agreed AI concepts:
  names   pairwise: which of two named concepts had the more pronounced burst in research, 2010-2024
          (uses the model's own knowledge of the field);
  series  pairwise: the same question for two anonymous yearly series (papers per 10,000 AI papers), so the
          judgement rests on the curve alone, with no name recognition or knowledge leakage;
  onset   per concept: the year research attention began to rise sharply.
Each pair is asked in both orders; a judge's vote counts only when both orders agree. Answers are constrained
to JSON with a schema, temperature 0. Responses are cached in results/rq1_judge/responses.jsonl, so the run
can be resumed. 26_judge_analysis.py compares the votes with the burst scores.
Settings: JUDGE_MODELS (comma-separated), JUDGE_PAIRS (default 200), JUDGE_TASKS (default names,series,onset).
"""
import json
import os
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/rq1_judge"
URL = "http://localhost:11434/api/chat"
MODELS = os.environ.get("JUDGE_MODELS", "gemma4:26b-a4b-it-q4_K_M,gpt-oss:20b,qwen2.5:7b,llama3:8b").split(",")
N_PAIRS = int(os.environ.get("JUDGE_PAIRS", 200))
TASKS = os.environ.get("JUDGE_TASKS", "names,series,onset").split(",")
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]
YEARS = list(range(2010, 2025))
name = lambda u: urllib.parse.unquote(u.rsplit("/", 1)[-1]).replace("_", " ")

BURST = ("A burst means a sudden, sharp rise in research attention over a short period, relative to the concept's "
         "own earlier level. It is not the same as overall popularity or total size: a concept that was always "
         "large and grew steadily is less bursty than one that went from little attention to a lot quickly.")
CHOICE = {"type": "object", "properties": {"choice": {"type": "string", "enum": ["A", "B"]}}, "required": ["choice"]}
ONSET = {"type": "object", "properties": {"year": {"type": "integer", "minimum": 2000, "maximum": 2024}}, "required": ["year"]}


def prompt_names(a, b):
    return (f"You are an expert on the history of artificial intelligence research.\n{BURST}\n\n"
            f"Consider scientific publications from 2010 to 2024. Which of these two concepts had the more pronounced burst?\n"
            f"A: {a}\nB: {b}\n\nAnswer with JSON: {{\"choice\": \"A\"}} or {{\"choice\": \"B\"}}.")


def prompt_series(sa, sb):
    fmt = lambda s: ", ".join(f"{y}: {v:g}" for y, v in zip(YEARS, s))
    return (f"{BURST}\n\nBelow are two anonymous concepts from AI research. For each year, the number is the papers "
            f"mentioning the concept per 10,000 AI papers that year.\n"
            f"A: {fmt(sa)}\nB: {fmt(sb)}\n\nWhich concept shows the more pronounced burst? "
            f"Answer with JSON: {{\"choice\": \"A\"}} or {{\"choice\": \"B\"}}.")


def prompt_onset(a):
    return (f"You are an expert on the history of artificial intelligence research.\n"
            f"In which year did research attention to the concept \"{a}\" begin to rise sharply in scientific publications? "
            f"If it was already established before 2010, give the year its strongest rise began. "
            f"Answer with JSON: {{\"year\": <four-digit year>}}.")


def ask(model, text, schema):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "stream": False, "format": schema,
            "options": {"temperature": 0, "num_predict": 400, "seed": 7}, "keep_alive": "10m"}
    if model.startswith(("gemma4", "qwen3")):
        body["think"] = False
    if model.startswith("gpt-oss"):
        body["think"] = "low"
    for attempt in range(3):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=900).read())
            return r["message"]["content"]
        except Exception as e:
            err = str(e)
            time.sleep(5)
    return "ERROR " + err


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(ROOT / "results/rq1/concept_bursts_vetted.csv", usecols=["url", "ai_agreed"], keep_default_na=False)
    ai = sorted(lab[lab.ai_agreed.astype(str) == "True"].url)
    glob = pd.read_parquet(ROOT / "results/rq1/concept_series_vetted.parquet")[QUARTERS].loc[ai]
    qd = duckdb.sql(f"SELECT quarter, n_docs FROM '{(ROOT / 'data_processed/graph/quarter_docs.parquet').as_posix()}'").df().set_index("quarter").n_docs.reindex(QUARTERS)
    yearly = glob.T.groupby(lambda q: int(q[:4])).sum().T
    ydocs = qd.groupby(lambda q: int(q[:4])).sum()
    share = (yearly / ydocs * 1e4).round(1)
    share.to_csv(OUT / "series_per10k.csv")

    pairs_file = OUT / "pairs.csv"
    if pairs_file.exists():
        pairs = pd.read_csv(pairs_file)
    else:
        rng = random.Random(42)
        seen, rows = set(), []
        while len(rows) < N_PAIRS:
            a, b = sorted(rng.sample(ai, 2))
            if (a, b) not in seen:
                seen.add((a, b))
                rows.append({"pair": len(rows), "a": a, "b": b})
        pairs = pd.DataFrame(rows)
        pairs.to_csv(pairs_file, index=False)

    cache_file = OUT / "responses.jsonl"
    done = set()
    if cache_file.exists():
        for line in cache_file.open(encoding="utf8"):
            r = json.loads(line)
            done.add((r["model"], r["task"], r["item"], r["order"]))
    jobs = []
    for model in MODELS:
        if "names" in TASKS or "series" in TASKS:
            for r in pairs.itertuples():
                for order in ("ab", "ba"):
                    x, y = (r.a, r.b) if order == "ab" else (r.b, r.a)
                    if "names" in TASKS:
                        jobs.append((model, "names", r.pair, order, prompt_names(name(x), name(y)), CHOICE))
                    if "series" in TASKS:
                        jobs.append((model, "series", r.pair, order, prompt_series(share.loc[x].tolist(), share.loc[y].tolist()), CHOICE))
        if "onset" in TASKS:
            for i, u in enumerate(ai):
                jobs.append((model, "onset", i, "-", prompt_onset(name(u)), ONSET))
    todo = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
    print(f"jobs {len(jobs)}, cached {len(jobs) - len(todo)}, to run {len(todo)}", flush=True)
    t0 = time.time()
    with cache_file.open("a", encoding="utf8") as f:
        for k, (model, task, item, order, text, schema) in enumerate(todo):
            out = ask(model, text, schema)
            f.write(json.dumps({"model": model, "task": task, "item": item, "order": order, "answer": out}, ensure_ascii=False) + "\n")
            f.flush()
            if k % 50 == 0:
                print(f"{k}/{len(todo)} {model} {task} {(time.time() - t0) / 60:.1f} min", flush=True)
    (OUT / "concepts.json").write_text(json.dumps(ai))
    print("done", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    main()
