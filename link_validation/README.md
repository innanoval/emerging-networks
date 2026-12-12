# Link assessment: precision of the paper–concept links

This folder holds the study that estimates how many paper–concept links of the temporal knowledge graph are correct (Sections 3.2 and 4.1 of the article, Table A2). The per-concept link-quality estimates and the rank of every link are released with the knowledge graph on Zenodo (https://doi.org/10.5281/zenodo.24928063).

## Design in brief

- **Samples.** Random links (R1), links of the AI concepts (A1) and links created by remapping mislinked concepts (M1) are drawn from the graph (`samples/`, design files `*_design.*`).
- **Screening.** A panel of three decision models, offered through OpenRouter for single-choice classification, judges every sampled link as correct or wrong; the panel was chosen on a selection set S0 (`results/selection.md`, `runs/panel_frozen.json`). The verdicts are in `samples/S1_verdicts.parquet`.
- **Reference labels.** A stratified second-phase sample (S2) received reference labels from two large language models of different makers (GPT-6.2-Sol and Claude Opus 5.5), with disagreements adjudicated by a third model. The instructions and prompts are in `protocol/`; the labels are in `reference_labels/`.
- **Estimates.** Two-phase estimators combine panel verdicts and reference labels into link precision with bootstrap intervals (`results/estimates.md`, `results/estimates.json`; code in `code/stats.py` and `code/phases.py`).
- **Flagged concepts.** Concepts whose screening sample shows significantly more than 10% wrong links are flagged (`results/flags.md`, `results/flags_per_concept.csv`). The flagged focal concepts were checked again on 40 new links each (`confirm/`): `confirm/confirmed.csv` lists the 12 concepts with confirmed low link precision and `confirm/off_topic.csv` the 9 off-topic ones (Table A2).
- **Rank.** Precision by the rank of a concept within its paper is in `rank_analysis/`.

## Contents

| Folder | What it holds |
|---|---|
| `protocol/` | annotation guideline and the prompts of the reference labellers (strict and lenient definitions) |
| `code/` | sampling, model calls with a spending cap, estimators, confirmation and release tables, with tests |
| `samples/` | sampled links (identifiers and metadata only) and panel verdicts |
| `reference_labels/` | final reference labels and their agreement |
| `runs/` | summaries of the panel runs and the frozen panel |
| `confirm/` | design and results of the second check of the flagged focal concepts |
| `results/` | precision estimates, flags, selection of the panel, integrity checks |
| `rank_analysis/` | precision by the rank of the concept within its paper |
| `frames/` | reports on the sampling frames |
| `figures/` | comparison of the decision models |

## Not included

The titles and abstracts shown to the models (they are read from the OpenAlex records by `code/textsource.py`), the raw model responses, the labelling sheets, intermediate run journals and logs. Rerunning the paid steps needs an OpenRouter key in the environment variable `OPENROUTER_API_KEY`; the code never prints or stores it, and `code/keyguard.py` stops a run before a set spending cap is exceeded. `code/run_sol_judge.sh` shows how the GPT-6.2-Sol reference labels were collected with the Codex command-line tool. The code reads the corpus and the graph (`data_processed/` of the main pipeline) from the paths set at the top of `code/config.py`, `code/frames.py`, `code/textsource.py`, `code/release_link_ranks.py` and `rank_analysis/rank_analysis.py`; they point to the original machine and must be adjusted before a rerun.
