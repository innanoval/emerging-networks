# Confirmation of flagged focal AI concepts

760 fresh links (40 per concept, none from S0/P/S1) judged by GPT-6.2-Sol and Opus 5.5, disagreements adjudicated by Fable 5.2.

Judge agreement: strict 0.918 (κ 0.839); lenient 0.901 (κ 0.794).

**Rule (fixed before judging):** confirmed if the Wilson 95% lower bound of the strict wrong rate > 0.20; off-topic if the lenient lower bound is also > 0.20. Rates exclude cannot_tell.

Confirmed: **12** of 19; of these off-topic: **9**.

| concept | links in graph | S1 panel wrong (of 30) | strict wrong | lenient wrong | verdict |
|---|---|---|---|---|---|
| Knowledge Graph (Google) | 2113 | 29 (97%) | 40/40 = 100% [91%–100%] | 40/40 = 100% [91%–100%] | off-topic (wrong under both questions) |
| Synthetic media | 2209 | 26 (87%) | 38/40 = 95% [83%–99%] | 25/40 = 62% [47%–76%] | off-topic (wrong under both questions) |
| AI art | 453 | 29 (97%) | 30/40 = 75% [60%–86%] | 21/40 = 54% [39%–68%] | off-topic (wrong under both questions) |
| AI alignment | 315 | 19 (63%) | 27/40 = 68% [52%–80%] | 28/40 = 70% [55%–82%] | off-topic (wrong under both questions) |
| StarCraft (video game) | 729 | 11 (37%) | 23/40 = 59% [43%–73%] | 25/40 = 62% [47%–76%] | off-topic (wrong under both questions) |
| Visual temporal attention | 282 | 16 (53%) | 23/40 = 59% [43%–73%] | 24/40 = 60% [45%–74%] | off-topic (wrong under both questions) |
| Neural style transfer | 548 | 14 (47%) | 23/40 = 57% [42%–71%] | 22/40 = 55% [40%–69%] | off-topic (wrong under both questions) |
| Prompt engineering | 4723 | 14 (47%) | 23/40 = 57% [42%–71%] | 9/40 = 22% [12%–38%] | confirmed (strict only: related but not the concept) |
| GPT-3 | 2464 | 16 (53%) | 20/40 = 50% [35%–65%] | 3/40 = 8% [3%–20%] | confirmed (strict only: related but not the concept) |
| Self-supervised learning | 11260 | 16 (53%) | 18/40 = 45% [31%–60%] | 5/40 = 12% [5%–26%] | confirmed (strict only: related but not the concept) |
| Context window | 313 | 8 (27%) | 18/40 = 45% [31%–60%] | 17/40 = 42% [29%–58%] | off-topic (wrong under both questions) |
| Object detection | 14897 | 10 (33%) | 14/40 = 35% [22%–50%] | 15/40 = 38% [24%–53%] | off-topic (wrong under both questions) |
| Inception (deep learning architecture) | 1288 | 16 (53%) | 12/40 = 30% [18%–45%] | 5/40 = 12% [5%–26%] | not confirmed |
| Vanishing gradient problem | 503 | 16 (53%) | 12/40 = 30% [18%–45%] | 14/40 = 35% [22%–50%] | not confirmed |
| Google Assistant | 623 | 8 (27%) | 12/40 = 30% [18%–45%] | 13/40 = 35% [22%–51%] | not confirmed |
| Reinforcement learning from human feedback | 699 | 8 (27%) | 10/40 = 25% [14%–40%] | 8/40 = 20% [10%–35%] | not confirmed |
| Algorithmic bias | 854 | 10 (33%) | 7/40 = 18% [9%–32%] | 10/40 = 25% [14%–40%] | not confirmed |
| Inpainting | 575 | 18 (60%) | 5/40 = 12% [5%–26%] | 6/40 = 15% [7%–29%] | not confirmed |
| Sparse dictionary learning | 904 | 9 (30%) | 1/40 = 2% [0%–13%] | 2/40 = 5% [1%–17%] | not confirmed |

Intervals are Wilson 95%. `confirmed.csv` is the exclusion list for the sensitivity analysis; `off_topic.csv` is the stricter subset.
