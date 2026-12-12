# Networks of Emerging Science

Code, results and web application for *Networks of Emerging Science: How AI Concepts Burst and Diffuse across Disciplines*
(I. Novalija, O. Topal, J. Brank, J. Šturm, D. Roman), submitted to *Applied Network Science*, collection "Temporal Networks".

The 3,974,066 OpenAlex works of 2010–2024 with at least one topic in the Artificial Intelligence subfield are annotated with
Wikipedia concepts (20,124 concepts) and assembled into a quarterly temporal knowledge graph of papers, concepts, concept
co-occurrences, concept–subfield use and burst episodes.

- **RQ1**: when AI concepts burst (Kleinberg's model at the strict setting s = 5.7 and the sensitive setting s = 2, compared
  with MACD and with judgements by four open language models), and whether concepts that burst in the same year are more
  strongly connected in the yearly co-occurrence network than randomised networks predict (random labels, size-stratified
  labels, degree-preserving rewiring).
- **RQ2**: how the disciplinary distribution of emerging AI concepts changes around take-off compared with matched non-AI
  concepts (effective number of fields, size-adjusted breadth, non-CS share, neighbourhood), and how the sustained uptake of
  a concept by a field aligns with the concept's first burst in that field (field order of uptake, burst cascades).

## Layout

| Folder | Contents |
|---|---|
| `code/` | the pipeline, numbered in run order (`01_` … `31_`); `burst_algorithm.py` is the Kleinberg implementation; step 27 (n-gram comparison) belongs to an analysis the article does not report |
| `code/run_clean_pipeline.sh` | rebuilds the cleaned corpus, graph tables and main results |
| `code/run_robustness.sh`, `code/run_burst_robustness.sh` | robustness variants |
| `results/` | result files of the final run (see below) |
| `webapp/` | the web application (see below) |
| `logs/` | run logs |

## Results

The result files of the reported analyses, among them:

- `results/rq1/`: burst indices of all concepts in the whole corpus and in each subfield, vetted AI concepts and take-off dates;
- `results/rq1_judge/`: language-model judgements of burstiness and their agreement with the detectors (`agreement.csv`);
- `results/rq2_burst/coburst_null.csv`: co-burst null models for every year and setting;
- `results/rq2/`: before–after comparisons, trajectory types and confirmed uptakes (`field_entries.csv`);
- `results/robustness/summary.csv`, `results/robustness_burst/summary.csv`: robustness variants of the RQ2 analyses and of the burst cascades;
- `results/vetting/`: vetting of the AI vocabulary and of mislinked concepts;
- `link_validation/`: the link assessment (samples, prompts, reference labels, precision estimates and flagged concepts; see its README);
- `results/corpus/quarter_weights.csv`: quarter weights π<sub>Y,j</sub> with which papers dated to year Y only are spread over the four quarters of the year (spread counts).

The link-quality estimates of every concept are released with the knowledge graph on Zenodo (see Data).

`results/rq1_ngram/` and the `*_precleaning/` folders hold analyses the article does not report.

## Web application

`webapp/index.html` is a single self-contained HTML file with all data embedded. Download it and open it in a browser; no
server or internet connection is needed (offline, the page falls back to standard fonts). It shows the bursts of each
concept, the concept network of each year with its bursting concepts, the burst cascades of single concepts across fields
and subfields, the field orderings and the robustness of the burst results. It is built from `webapp/template.html` by
steps 13, 14, 20, 22 and 15.

## Data

`data/` and `data_processed/` (about 19 GB) are not in this repository. The temporal knowledge graph (RDF with an OWL
ontology, Parquet tables and yearly GraphML networks) is deposited on Zenodo: https://doi.org/10.5281/zenodo.24928063
(CC BY 4.0). OpenAlex data are openly available.

## Figures

Figures are written by `code/28_paper_figures.py` into `paper/Networks_of_Emerging_Science/figures/`, a folder that is not
part of the repository; the article's figures are not distributed here.
