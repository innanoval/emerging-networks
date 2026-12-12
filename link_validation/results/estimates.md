# Estimates (2026-12-12T15:44:45+00:00)

Panel: liquid/d1.3-ultra, microsoft/microsoft-decision-1.1, perplexity/pplx-decider-v1.2 (fallback None). Bootstrap 2000 resamples, 95% percentile intervals (nested: S1 within the domain, then S2 within each cell).
**Conditional** = precision among links whose text the reference labellers could assess (reference cannot_tell and no_input removed). **Lower / upper (full frame)** = reference cannot_tell and no_input counted as wrong / as correct.
Rows split by abstract are domain estimates within the subgroup (S2 within a cell is a simple random sample, so its subgroup part is one of the subgroup's cell).

| set | n S1 | n S2 | conditional | lower (full frame) | upper (full frame) | assessable share | no_input share |
|---|---|---|---|---|---|---|---|
| R1 | 2000 | 134 | 0.592 [0.545, 0.654] | 0.592 [0.540, 0.647] | 0.592 [0.549, 0.659] | 1.000 | 0.000 |
| R1, with abstract | 1826 | 119 | 0.590 [0.545, 0.655] | 0.590 [0.539, 0.648] | 0.590 [0.549, 0.660] | 1.000 | 0.000 |
| R1, without abstract | 174 | 15 | 0.616 [0.471, 0.846] | 0.616 [0.428, 0.794] | 0.616 [0.500, 0.866] | 1.000 | 0.000 |
| M1 | 2000 | 70 | 0.979 [0.937, 0.984] | 0.979 [0.912, 0.981] | 0.979 [0.937, 0.984] | 1.000 | 0.000 |
| M1, with abstract | 1720 | 61 | 0.977 [0.928, 0.983] | 0.977 [0.900, 0.979] | 0.977 [0.929, 0.983] | 1.000 | 0.000 |
| M1, without abstract | 280 | 9 | 0.989 [0.708, 0.996] | 0.989 [0.605, 0.988] | 0.989 [0.726, 0.997] | 1.000 | 0.000 |
| A1 aggregate (link-weighted; design-based) | 9480 | 80 | 0.718 [0.635, 0.794] | 0.718 [0.625, 0.787] | 0.718 [0.639, 0.796] |  |  |
| A1 aggregate (link-weighted; concepts resampled, super-population) | 9480 | 80 | 0.718 [0.588, 0.886] | 0.718 [0.577, 0.879] | 0.718 [0.594, 0.888] |  |  |

## Two-phase details

**R1**

| cell | N_h | W_h | n_h |
|---|---|---|---|
| correct | 1232 | 0.616 | 100 |
| wrong | 764 | 0.382 | 30 |
| unresolved | 4 | 0.002 | 4 |
| no_input | 0 | 0.000 | – |

| index | conditional | lower | upper | assessable |
|---|---|---|---|---|
| correct | 0.920 | 0.920 | 0.920 | 1.000 |
| wrong | 0.067 | 0.067 | 0.067 | 1.000 |
| unresolved | 0.000 | 0.000 | 0.000 | 1.000 |

| cell | correct | wrong | cannot_tell |
|---|---|---|---|
| correct | 92 | 8 | 0 |
| wrong | 2 | 28 | 0 |
| unresolved | 0 | 4 | 0 |


**M1**

| cell | N_h | W_h | n_h |
|---|---|---|---|
| correct | 1958 | 0.979 | 50 |
| wrong | 42 | 0.021 | 20 |
| unresolved | 0 | 0.000 | 0 |
| no_input | 0 | 0.000 | – |

| index | conditional | lower | upper | assessable |
|---|---|---|---|---|
| correct | 1.000 | 1.000 | 1.000 | 1.000 |
| wrong | 0.000 | 0.000 | 0.000 | 1.000 |
| unresolved | – | – | – | – |

| cell | correct | wrong | cannot_tell |
|---|---|---|---|
| correct | 50 | 0 | 0 |
| wrong | 0 | 20 | 0 |
| unresolved | 0 | 0 | 0 |


**A1** cell proportions (shared across concepts):

| index | conditional | lower | upper | assessable |
|---|---|---|---|---|
| correct | 0.940 | 0.940 | 0.940 | 1.000 |
| wrong | 0.150 | 0.150 | 0.150 | 1.000 |
| unresolved | 0.200 | 0.200 | 0.200 | 1.000 |

## Agreement of the two reference judges on all of S2 (before adjudication)

## S2 double labels

| Set | n | raw % | Cohen's κ | agree. correct | agree. wrong | agree. cannot_tell |
|---|---:|---:|---:|---:|---:|---:|
| S2 double | 284 | 94.4 | 0.871 | 0.961 | 0.911 | 0.000 |

Confusion (S2 double; rows first annotator, columns second):

| first \ second | correct | wrong | cannot_tell |
|---|---|---|---|
| correct | 186 | 9 | 0 |
| wrong | 6 | 82 | 0 |
| cannot_tell | 0 | 1 | 0 |

The estimates use the final reference labels: two judges on every S2 link, disagreements adjudicated by a third (S2_final.parquet).
