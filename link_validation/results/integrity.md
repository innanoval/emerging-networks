# Integrity: reconciliation by key at every hand-off (2026-12-12T15:44:45+00:00)

Every reconciliation below passed (on any missing, extra or duplicated key the pipeline stops instead). A snapshot not seen in selection is reported as DRIFT and is not fatal.

| hand-off | check | value |
|---|---|---|
| frame → sample | R1: frame 39,191,409, drawn 2000 | ok |
| frame → sample | A1: frame 2,382,016, drawn 9480 | ok |
| frame → sample | M1: frame 12,309, drawn 2000 | ok |
| frame → sample | unique links 13429, overlaps {'R1&A1': 1, 'R1&M1': 1, 'A1&M1': 49, 'S0 links in A1 or M1 (allowed)': 7} | ok |
| frame → sample | S0 links excluded from R1: 200 | ok |
| sample → text | R1: no_input 0, no abstract 174 | ok |
| sample → text | A1: no_input 0, no abstract 727 | ok |
| sample → text | M1: no_input 0, no abstract 280 | ok |
| sample → model outcomes | liquid/d1.3-ultra: 13429 sendable links, 13429 outcomes {'correct': 11912, 'wrong': 1507, 'cannot_tell': 10} | ok |
| sample → model outcomes | microsoft/microsoft-decision-1.1: 13429 sendable links, 13429 outcomes {'correct': 11580, 'wrong': 1848, 'cannot_tell': 1} | ok |
| sample → model outcomes | perplexity/pplx-decider-v1.2: 13429 sendable links, 13429 outcomes {'correct': 11795, 'wrong': 1577, 'cannot_tell': 57} | ok |
| sample → model outcomes | main status counts {'ok': 40287}; errors replaced by the re-run 0; errors left (no vote) 0; journal cross-checked: True | ok |
| model outcomes → verdicts | 13429 links, verdicts {'correct': 11832, 'wrong': 1572, 'unresolved': 25} | ok |
| model outcomes → verdicts | snapshots not seen in selection: none | ok |
| verdicts → S2 | R1/correct: N_h 1232, target 100, drawn 100 | ok |
| verdicts → S2 | R1/wrong: N_h 764, target 30, drawn 30 | ok |
| verdicts → S2 | R1/unresolved: N_h 4, target 10, drawn 4 | ok |
| verdicts → S2 | A1/correct: N_h 8693, target 50, drawn 50 | ok |
| verdicts → S2 | A1/wrong: N_h 766, target 20, drawn 20 | ok |
| verdicts → S2 | A1/unresolved: N_h 21, target 10, drawn 10 | ok |
| verdicts → S2 | M1/correct: N_h 1958, target 50, drawn 50 | ok |
| verdicts → S2 | M1/wrong: N_h 42, target 20, drawn 20 | ok |
| verdicts → S2 | M1/unresolved: N_h 0, target 10, drawn 0 | ok |
| S2 → labels | S2_final.parquet: 284 links, 284 final labels {'correct': 196, 'wrong': 88}; adjudicated 16 | ok |
| labels → estimates | R1: n S1 2000, n S2 134 | ok |
| labels → estimates | M1: n S1 2000, n S2 70 | ok |
| labels → estimates | A1: 316 concepts, 9480 S1 links, 80 S2 links | ok |
| estimates | flags: 36 flagged, 10 candidates | ok |

S0: 200 items with exactly one final label {'correct': 114, 'wrong': 85, 'cannot_tell': 1}; panel frozen from selection results sha256 5a9a58a7bffd.
