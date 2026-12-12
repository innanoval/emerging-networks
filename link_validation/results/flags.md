# Per-concept flags (exploratory, SPEC §8.3) (2026-12-12T15:44:45+00:00)

Panel-wrong links out of n per AI concept (n = sampled links with text; no_input listed separately). One-sided exact binomial test of H0: error <= 0.1, Benjamini–Hochberg at q = 0.1 across 316 concepts. Flagged concepts are **candidates**, not findings.

Flagged: 36. Candidates for confirmation (up to 10, by p-value): 10.

## Candidates for confirmation

| p_rank | concept | name | n | wrong | error_rate | p_value | p_bh |
|---|---|---|---|---|---|---|---|
| 1 | http://en.wikipedia.org/wiki/Types_of_artificial_neural_networks | Types of artificial neural networks | 30 | 30 | 1.000 | 0.000 | 0.000 |
| 2 | http://en.wikipedia.org/wiki/AI_art | AI art | 30 | 29 | 0.967 | 0.000 | 0.000 |
| 3 | http://en.wikipedia.org/wiki/Knowledge_Graph_(Google) | Knowledge Graph (Google) | 30 | 29 | 0.967 | 0.000 | 0.000 |
| 4 | http://en.wikipedia.org/wiki/Synthetic_media | Synthetic media | 30 | 26 | 0.867 | 0.000 | 0.000 |
| 5 | http://en.wikipedia.org/wiki/Feature_engineering | Feature engineering | 30 | 23 | 0.767 | 0.000 | 0.000 |
| 6 | http://en.wikipedia.org/wiki/Similarity_learning | Similarity learning | 30 | 23 | 0.767 | 0.000 | 0.000 |
| 7 | http://en.wikipedia.org/wiki/3D_pose_estimation | 3D pose estimation | 30 | 21 | 0.700 | 0.000 | 0.000 |
| 8 | http://en.wikipedia.org/wiki/Computer_vision | Computer vision | 30 | 20 | 0.667 | 0.000 | 0.000 |
| 9 | http://en.wikipedia.org/wiki/Frame_(artificial_intelligence) | Frame (artificial intelligence) | 30 | 20 | 0.667 | 0.000 | 0.000 |
| 10 | http://en.wikipedia.org/wiki/Reasoning_model | Reasoning model | 30 | 20 | 0.667 | 0.000 | 0.000 |

All concepts: results/flags_per_concept.csv. Top 30 by p-value:

| name | n_links | n_sampled | n | correct | wrong | unresolved | no_input | error_rate | p_value | p_bh | p_rank | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Types of artificial neural networks | 535 | 30 | 30 | 0 | 30 | 0 | 0 | 1.000 | 0.000 | 0.000 | 1 | True |
| AI art | 453 | 30 | 30 | 1 | 29 | 0 | 0 | 0.967 | 0.000 | 0.000 | 2 | True |
| Knowledge Graph (Google) | 2113 | 30 | 30 | 0 | 29 | 1 | 0 | 0.967 | 0.000 | 0.000 | 3 | True |
| Synthetic media | 2209 | 30 | 30 | 4 | 26 | 0 | 0 | 0.867 | 0.000 | 0.000 | 4 | True |
| Feature engineering | 27631 | 30 | 30 | 7 | 23 | 0 | 0 | 0.767 | 0.000 | 0.000 | 5 | True |
| Similarity learning | 2173 | 30 | 30 | 7 | 23 | 0 | 0 | 0.767 | 0.000 | 0.000 | 6 | True |
| 3D pose estimation | 1248 | 30 | 30 | 6 | 21 | 3 | 0 | 0.700 | 0.000 | 0.000 | 7 | True |
| Computer vision | 105271 | 30 | 30 | 10 | 20 | 0 | 0 | 0.667 | 0.000 | 0.000 | 8 | True |
| Frame (artificial intelligence) | 265 | 30 | 30 | 10 | 20 | 0 | 0 | 0.667 | 0.000 | 0.000 | 9 | True |
| Reasoning model | 482 | 30 | 30 | 9 | 20 | 1 | 0 | 0.667 | 0.000 | 0.000 | 10 | True |
| AI alignment | 315 | 30 | 30 | 11 | 19 | 0 | 0 | 0.633 | 0.000 | 0.000 | 11 | True |
| Inpainting | 575 | 30 | 30 | 12 | 18 | 0 | 0 | 0.600 | 0.000 | 0.000 | 12 | True |
| Machine learning | 671205 | 30 | 30 | 12 | 18 | 0 | 0 | 0.600 | 0.000 | 0.000 | 13 | True |
| GPT-3 | 2464 | 30 | 30 | 14 | 16 | 0 | 0 | 0.533 | 0.000 | 0.000 | 14 | True |
| Inception (deep learning architecture) | 1288 | 30 | 30 | 14 | 16 | 0 | 0 | 0.533 | 0.000 | 0.000 | 15 | True |
| Self-supervised learning | 11260 | 30 | 30 | 14 | 16 | 0 | 0 | 0.533 | 0.000 | 0.000 | 16 | True |
| Vanishing gradient problem | 503 | 30 | 30 | 14 | 16 | 0 | 0 | 0.533 | 0.000 | 0.000 | 17 | True |
| Visual temporal attention | 282 | 30 | 30 | 14 | 16 | 0 | 0 | 0.533 | 0.000 | 0.000 | 18 | True |
| Neural style transfer | 548 | 30 | 30 | 16 | 14 | 0 | 0 | 0.467 | 0.000 | 0.000 | 19 | True |
| Prompt engineering | 4723 | 30 | 30 | 16 | 14 | 0 | 0 | 0.467 | 0.000 | 0.000 | 20 | True |
| Artificial neuron | 915 | 30 | 30 | 18 | 12 | 0 | 0 | 0.400 | 0.000 | 0.000 | 21 | True |
| Computational linguistics | 6156 | 30 | 30 | 18 | 12 | 0 | 0 | 0.400 | 0.000 | 0.000 | 22 | True |
| StarCraft (video game) | 729 | 30 | 30 | 19 | 11 | 0 | 0 | 0.367 | 0.000 | 0.001 | 23 | True |
| Symbolic artificial intelligence | 354 | 30 | 30 | 19 | 11 | 0 | 0 | 0.367 | 0.000 | 0.001 | 24 | True |
| Algorithmic bias | 854 | 30 | 30 | 20 | 10 | 0 | 0 | 0.333 | 0.000 | 0.005 | 25 | True |
| Artificial intelligence | 205819 | 30 | 30 | 20 | 10 | 0 | 0 | 0.333 | 0.000 | 0.005 | 26 | True |
| Incremental learning | 4167 | 30 | 30 | 20 | 10 | 0 | 0 | 0.333 | 0.000 | 0.005 | 27 | True |
| Natural language generation | 7060 | 30 | 30 | 20 | 10 | 0 | 0 | 0.333 | 0.000 | 0.005 | 28 | True |
| Object detection | 14897 | 30 | 30 | 19 | 10 | 1 | 0 | 0.333 | 0.000 | 0.005 | 29 | True |
| Gradient descent | 14133 | 30 | 30 | 21 | 9 | 0 | 0 | 0.300 | 0.002 | 0.019 | 30 | True |
