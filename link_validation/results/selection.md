# Model selection on S0 (2026-12-01T20:27:00+00:00)

Scored links: 200 (no_input set aside: 0). Reference final labels: {'correct': 114, 'wrong': 85, 'cannot_tell': 1}. Strata: {'R0': 100, 'H1': 30, 'H3': 20, 'H4': 20, 'H2a': 15, 'H2b': 15}.
Size rule (SPEC §5.1): reference wrong 85 (>= 30), links where candidate models disagree correct-vs-wrong on run 0: 64 (>= 20); any outcome difference: 73.
Bootstrap: 2000 resamples, percentile 95% intervals, resampling within strata for pooled groups. Metrics use run 0; repeatability = run 0 vs run 1; order agreement = run 0 vs run 2 (permuted options; order sensitivity only, SPEC §6.4). Brier uses P(wrong) on decisive links with valid probabilities.
R0 is a probability sample; the challenge set is not representative and is never pooled with R0 as such.

## Gates (whole S0) and panel

| model | maker | open_weights | coverage | recall_wrong | fpr | repeatability | balanced_accuracy | eligible | failed_gates | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseten/bison-1 | Baseten | True | 1.000 | 0.694 | 0.009 | 1.000 | 0.843 | True |  | 0.071 |
| cloudflare/clef | Cloudflare | True | 0.879 | 0.612 | 0.044 | 0.990 | 0.753 | False | coverage | 0.141 |
| google/gemini-decision-1 | Google | False | 0.995 | 0.776 | 0.061 | 1.000 | 0.858 | True |  | 0.070 |
| liquid/d1.3-ultra | Liquid AI | False | 0.995 | 0.753 | 0.018 | 1.000 | 0.868 | True |  | 0.028 |
| microsoft/microsoft-decision-1.1 | Microsoft | False | 1.000 | 0.824 | 0.026 | 1.000 | 0.899 | True |  | 0.028 |
| openai/gpt-6-luna-decisions | OpenAI | False | 1.000 | 0.788 | 0.184 | 1.000 | 0.802 | False | fpr | 0.071 |
| perplexity/pplx-decider-v1.2 | Perplexity | True | 0.995 | 0.788 | 0.026 | 1.000 | 0.881 | True |  | 0.014 |
| typesafe/jev-1.14 | TypeSafe | False | 1.000 | 0.753 | 0.035 | 0.970 | 0.859 | True |  | 0.041 |

**Panel:** liquid/d1.3-ultra, microsoft/microsoft-decision-1.1, perplexity/pplx-decider-v1.2; fallback: None; 20 eligible triples, 10 tied with best; chosen: tied with best (google/gemini-decision-1 + microsoft/microsoft-decision-1.1 + perplexity/pplx-decider-v1.2); preferred by open-weight member, then cost

Triples (20; top 20 by balanced accuracy):

| models | makers | has_open_weight | cost | balanced_accuracy | recall_wrong | fpr | coverage | diff_vs_best | diff_lo | diff_hi | tie | chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| google/gemini-decision-1 + microsoft/microsoft-decision-1.1 + perplexity/pplx-decider-v1.2 | Google + Microsoft + Perplexity | True | 0.112 | 0.907 | 0.824 | 0.009 | 0.995 | 0.000 | 0.000 | 0.000 | True | False |
| google/gemini-decision-1 + liquid/d1.3-ultra + microsoft/microsoft-decision-1.1 | Google + Liquid AI + Microsoft | False | 0.126 | 0.901 | 0.812 | 0.009 | 0.995 | -0.006 | -0.024 | 0.009 | True | False |
| baseten/bison-1 + microsoft/microsoft-decision-1.1 + perplexity/pplx-decider-v1.2 | Baseten + Microsoft + Perplexity | True | 0.113 | 0.900 | 0.800 | 0.000 | 1.000 | -0.007 | -0.033 | 0.016 | True | False |
| baseten/bison-1 + google/gemini-decision-1 + microsoft/microsoft-decision-1.1 | Baseten + Google + Microsoft | True | 0.169 | 0.894 | 0.788 | 0.000 | 1.000 | -0.013 | -0.040 | 0.010 | True | False |
| baseten/bison-1 + liquid/d1.3-ultra + microsoft/microsoft-decision-1.1 | Baseten + Liquid AI + Microsoft | True | 0.127 | 0.894 | 0.788 | 0.000 | 1.000 | -0.013 | -0.041 | 0.013 | True | False |
| liquid/d1.3-ultra + microsoft/microsoft-decision-1.1 + typesafe/jev-1.14 | Liquid AI + Microsoft + TypeSafe | False | 0.097 | 0.894 | 0.788 | 0.000 | 1.000 | -0.013 | -0.041 | 0.012 | True | False |
| microsoft/microsoft-decision-1.1 + perplexity/pplx-decider-v1.2 + typesafe/jev-1.14 | Microsoft + Perplexity + TypeSafe | True | 0.083 | 0.891 | 0.800 | 0.018 | 1.000 | -0.016 | -0.042 | 0.006 | True | False |
| liquid/d1.3-ultra + microsoft/microsoft-decision-1.1 + perplexity/pplx-decider-v1.2 | Liquid AI + Microsoft + Perplexity | True | 0.070 | 0.888 | 0.776 | 0.000 | 0.995 | -0.019 | -0.045 | 0.004 | True | True |
| google/gemini-decision-1 + liquid/d1.3-ultra + perplexity/pplx-decider-v1.2 | Google + Liquid AI + Perplexity | True | 0.112 | 0.885 | 0.788 | 0.018 | 0.995 | -0.022 | -0.046 | -0.004 | False | False |
| baseten/bison-1 + liquid/d1.3-ultra + perplexity/pplx-decider-v1.2 | Baseten + Liquid AI + Perplexity | True | 0.113 | 0.882 | 0.765 | 0.000 | 0.995 | -0.025 | -0.054 | 0.000 | True | False |
| baseten/bison-1 + google/gemini-decision-1 + perplexity/pplx-decider-v1.2 | Baseten + Google + Perplexity | True | 0.155 | 0.878 | 0.765 | 0.009 | 0.995 | -0.029 | -0.056 | -0.006 | False | False |
| baseten/bison-1 + liquid/d1.3-ultra + typesafe/jev-1.14 | Baseten + Liquid AI + TypeSafe | True | 0.140 | 0.876 | 0.753 | 0.000 | 1.000 | -0.031 | -0.065 | 0.001 | True | False |
| baseten/bison-1 + microsoft/microsoft-decision-1.1 + typesafe/jev-1.14 | Baseten + Microsoft + TypeSafe | True | 0.140 | 0.876 | 0.753 | 0.000 | 1.000 | -0.031 | -0.065 | -0.001 | False | False |
| liquid/d1.3-ultra + perplexity/pplx-decider-v1.2 + typesafe/jev-1.14 | Liquid AI + Perplexity + TypeSafe | True | 0.083 | 0.874 | 0.765 | 0.018 | 0.995 | -0.034 | -0.062 | -0.010 | False | False |
| baseten/bison-1 + google/gemini-decision-1 + typesafe/jev-1.14 | Baseten + Google + TypeSafe | True | 0.182 | 0.869 | 0.765 | 0.026 | 1.000 | -0.038 | -0.071 | -0.010 | False | False |
| baseten/bison-1 + perplexity/pplx-decider-v1.2 + typesafe/jev-1.14 | Baseten + Perplexity + TypeSafe | True | 0.126 | 0.868 | 0.753 | 0.018 | 1.000 | -0.040 | -0.073 | -0.009 | False | False |
| baseten/bison-1 + google/gemini-decision-1 + liquid/d1.3-ultra | Baseten + Google + Liquid AI | True | 0.169 | 0.866 | 0.741 | 0.009 | 0.995 | -0.041 | -0.075 | -0.012 | False | False |
| google/gemini-decision-1 + microsoft/microsoft-decision-1.1 + typesafe/jev-1.14 | Google + Microsoft + TypeSafe | False | 0.139 | 0.863 | 0.753 | 0.026 | 1.000 | -0.044 | -0.081 | -0.015 | False | False |
| google/gemini-decision-1 + liquid/d1.3-ultra + typesafe/jev-1.14 | Google + Liquid AI + TypeSafe | False | 0.139 | 0.859 | 0.753 | 0.035 | 0.995 | -0.048 | -0.081 | -0.021 | False | False |
| google/gemini-decision-1 + perplexity/pplx-decider-v1.2 + typesafe/jev-1.14 | Google + Perplexity + TypeSafe | True | 0.125 | 0.859 | 0.753 | 0.035 | 0.995 | -0.048 | -0.081 | -0.020 | False | False |

## Metrics per model and group (estimate [95% CI])

| model | group | n | reference_wrong | reference_correct | reference_cannot_tell | coverage | recall_wrong | fpr | balanced_accuracy | brier | repeatability | order_agreement | brier coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseten/bison-1 | all S0 | 200 | 85 | 114 | 1 | 1.000 [1.000, 1.000] | 0.694 [0.593, 0.785] | 0.009 [0.000, 0.029] | 0.843 [0.790, 0.889] | 0.100 [0.074, 0.132] | 1.000 [1.000, 1.000] | 0.965 [0.935, 0.985] | 1.000 |
| baseten/bison-1 | R0 | 100 | 46 | 54 | 0 | 1.000 [1.000, 1.000] | 0.609 [0.465, 0.750] | 0.019 [0.000, 0.061] | 0.795 [0.724, 0.867] | 0.131 [0.086, 0.183] | 1.000 [1.000, 1.000] | 0.980 [0.950, 1.000] | 1.000 |
| baseten/bison-1 | challenge (H1–H4) | 100 | 39 | 60 | 1 | 1.000 [1.000, 1.000] | 0.795 [0.667, 0.909] | 0.000 [0.000, 0.000] | 0.897 [0.833, 0.955] | 0.069 [0.038, 0.104] | 1.000 [1.000, 1.000] | 0.950 [0.910, 0.990] | 1.000 |
| baseten/bison-1 | H1 | 30 | 1 | 29 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.003 [0.001, 0.007] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| baseten/bison-1 | H2a | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.019 [0.003, 0.041] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| baseten/bison-1 | H2b | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 0.750 [0.400, 1.000] | 0.000 [0.000, 0.000] | 0.875 [0.700, 1.000] | 0.137 [0.025, 0.278] | 1.000 [1.000, 1.000] | 0.933 [0.800, 1.000] | 1.000 |
| baseten/bison-1 | H3 | 20 | 13 | 6 | 1 | 1.000 [1.000, 1.000] | 0.769 [0.538, 1.000] | 0.000 [0.000, 0.000] | 0.885 [0.769, 1.000] | 0.093 [0.007, 0.193] | 1.000 [1.000, 1.000] | 0.950 [0.850, 1.000] | 1.000 |
| baseten/bison-1 | H4 | 20 | 9 | 11 | 0 | 1.000 [1.000, 1.000] | 0.667 [0.333, 1.000] | 0.000 [0.000, 0.000] | 0.833 [0.667, 1.000] | 0.131 [0.031, 0.253] | 1.000 [1.000, 1.000] | 0.850 [0.700, 1.000] | 1.000 |
| cloudflare/clef | all S0 | 200 | 85 | 114 | 1 | 0.879 [0.833, 0.920] | 0.612 [0.500, 0.713] | 0.044 [0.009, 0.083] | 0.753 [0.692, 0.809] | 0.168 [0.144, 0.194] | 0.990 [0.975, 1.000] | 0.995 [0.985, 1.000] | 1.000 |
| cloudflare/clef | R0 | 100 | 46 | 54 | 0 | 0.850 [0.770, 0.910] | 0.587 [0.437, 0.717] | 0.093 [0.020, 0.173] | 0.692 [0.600, 0.773] | 0.185 [0.151, 0.222] | 0.990 [0.970, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| cloudflare/clef | challenge (H1–H4) | 100 | 39 | 60 | 1 | 0.909 [0.850, 0.960] | 0.641 [0.486, 0.778] | 0.000 [0.000, 0.000] | 0.812 [0.735, 0.882] | 0.151 [0.117, 0.186] | 0.990 [0.970, 1.000] | 0.990 [0.970, 1.000] | 1.000 |
| cloudflare/clef | H1 | 30 | 1 | 29 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.016 [0.005, 0.036] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| cloudflare/clef | H2a | 15 | 8 | 7 | 0 | 0.867 [0.667, 1.000] | 0.625 [0.250, 1.000] | 0.000 [0.000, 0.000] | 0.812 [0.625, 1.000] | 0.191 [0.089, 0.304] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| cloudflare/clef | H2b | 15 | 8 | 7 | 0 | 0.800 [0.600, 1.000] | 0.625 [0.286, 1.000] | 0.000 [0.000, 0.000] | 0.741 [0.527, 0.944] | 0.196 [0.107, 0.287] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| cloudflare/clef | H3 | 20 | 13 | 6 | 1 | 0.789 [0.579, 0.950] | 0.538 [0.250, 0.818] | 0.000 [0.000, 0.000] | 0.769 [0.625, 0.909] | 0.266 [0.168, 0.360] | 0.950 [0.850, 1.000] | 0.950 [0.850, 1.000] | 1.000 |
| cloudflare/clef | H4 | 20 | 9 | 11 | 0 | 1.000 [1.000, 1.000] | 0.778 [0.500, 1.000] | 0.000 [0.000, 0.000] | 0.889 [0.750, 1.000] | 0.181 [0.087, 0.287] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| google/gemini-decision-1 | all S0 | 200 | 85 | 114 | 1 | 0.995 [0.985, 1.000] | 0.776 [0.682, 0.856] | 0.061 [0.025, 0.110] | 0.858 [0.805, 0.903] | 0.084 [0.063, 0.108] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| google/gemini-decision-1 | R0 | 100 | 46 | 54 | 0 | 1.000 [1.000, 1.000] | 0.739 [0.604, 0.860] | 0.111 [0.036, 0.196] | 0.814 [0.735, 0.886] | 0.104 [0.074, 0.136] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| google/gemini-decision-1 | challenge (H1–H4) | 100 | 39 | 60 | 1 | 0.990 [0.969, 1.000] | 0.821 [0.692, 0.929] | 0.017 [0.000, 0.054] | 0.902 [0.837, 0.958] | 0.064 [0.037, 0.096] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| google/gemini-decision-1 | H1 | 30 | 1 | 29 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.015 [0.003, 0.033] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| google/gemini-decision-1 | H2a | 15 | 8 | 7 | 0 | 0.933 [0.800, 1.000] | 0.875 [0.600, 1.000] | 0.000 [0.000, 0.000] | 0.938 [0.800, 1.000] | 0.057 [0.001, 0.148] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| google/gemini-decision-1 | H2b | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 0.875 [0.600, 1.000] | 0.143 [0.000, 0.429] | 0.866 [0.667, 1.000] | 0.062 [0.010, 0.130] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| google/gemini-decision-1 | H3 | 20 | 13 | 6 | 1 | 1.000 [1.000, 1.000] | 0.923 [0.750, 1.000] | 0.000 [0.000, 0.000] | 0.962 [0.875, 1.000] | 0.070 [0.015, 0.147] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| google/gemini-decision-1 | H4 | 20 | 9 | 11 | 0 | 1.000 [1.000, 1.000] | 0.556 [0.200, 0.889] | 0.000 [0.000, 0.000] | 0.778 [0.600, 0.944] | 0.138 [0.035, 0.263] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| liquid/d1.3-ultra | all S0 | 200 | 85 | 114 | 1 | 0.995 [0.985, 1.000] | 0.753 [0.658, 0.838] | 0.018 [0.000, 0.046] | 0.868 [0.818, 0.913] | 0.087 [0.069, 0.110] | 1.000 [1.000, 1.000] | 0.980 [0.960, 0.995] | 1.000 |
| liquid/d1.3-ultra | R0 | 100 | 46 | 54 | 0 | 1.000 [1.000, 1.000] | 0.761 [0.627, 0.878] | 0.037 [0.000, 0.094] | 0.862 [0.793, 0.927] | 0.099 [0.074, 0.128] | 1.000 [1.000, 1.000] | 0.960 [0.920, 0.990] | 1.000 |
| liquid/d1.3-ultra | challenge (H1–H4) | 100 | 39 | 60 | 1 | 0.990 [0.969, 1.000] | 0.744 [0.605, 0.867] | 0.000 [0.000, 0.000] | 0.872 [0.803, 0.933] | 0.075 [0.048, 0.107] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| liquid/d1.3-ultra | H1 | 30 | 1 | 29 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.013 [0.003, 0.034] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| liquid/d1.3-ultra | H2a | 15 | 8 | 7 | 0 | 0.933 [0.800, 1.000] | 0.750 [0.429, 1.000] | 0.000 [0.000, 0.000] | 0.875 [0.714, 1.000] | 0.100 [0.016, 0.213] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| liquid/d1.3-ultra | H2b | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 0.625 [0.286, 1.000] | 0.000 [0.000, 0.000] | 0.812 [0.643, 1.000] | 0.124 [0.037, 0.230] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| liquid/d1.3-ultra | H3 | 20 | 13 | 6 | 1 | 1.000 [1.000, 1.000] | 0.769 [0.538, 1.000] | 0.000 [0.000, 0.000] | 0.885 [0.769, 1.000] | 0.115 [0.039, 0.198] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| liquid/d1.3-ultra | H4 | 20 | 9 | 11 | 0 | 1.000 [1.000, 1.000] | 0.778 [0.500, 1.000] | 0.000 [0.000, 0.000] | 0.889 [0.750, 1.000] | 0.075 [0.014, 0.161] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| microsoft/microsoft-decision-1.1 | all S0 | 200 | 85 | 114 | 1 | 1.000 [1.000, 1.000] | 0.824 [0.741, 0.899] | 0.026 [0.000, 0.058] | 0.899 [0.853, 0.940] | 0.069 [0.048, 0.092] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| microsoft/microsoft-decision-1.1 | R0 | 100 | 46 | 54 | 0 | 1.000 [1.000, 1.000] | 0.804 [0.681, 0.913] | 0.056 [0.000, 0.125] | 0.874 [0.808, 0.936] | 0.092 [0.058, 0.130] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| microsoft/microsoft-decision-1.1 | challenge (H1–H4) | 100 | 39 | 60 | 1 | 1.000 [1.000, 1.000] | 0.846 [0.732, 0.944] | 0.000 [0.000, 0.000] | 0.923 [0.866, 0.972] | 0.045 [0.024, 0.069] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| microsoft/microsoft-decision-1.1 | H1 | 30 | 1 | 29 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.003 [0.000, 0.006] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| microsoft/microsoft-decision-1.1 | H2a | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.024 [0.003, 0.057] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| microsoft/microsoft-decision-1.1 | H2b | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 0.625 [0.286, 1.000] | 0.000 [0.000, 0.000] | 0.812 [0.643, 1.000] | 0.133 [0.037, 0.241] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| microsoft/microsoft-decision-1.1 | H3 | 20 | 13 | 6 | 1 | 1.000 [1.000, 1.000] | 0.846 [0.615, 1.000] | 0.000 [0.000, 0.000] | 0.923 [0.808, 1.000] | 0.055 [0.008, 0.116] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| microsoft/microsoft-decision-1.1 | H4 | 20 | 9 | 11 | 0 | 1.000 [1.000, 1.000] | 0.889 [0.667, 1.000] | 0.000 [0.000, 0.000] | 0.944 [0.833, 1.000] | 0.050 [0.007, 0.122] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| openai/gpt-6-luna-decisions | all S0 | 200 | 85 | 114 | 1 | 1.000 [1.000, 1.000] | 0.788 [0.704, 0.868] | 0.184 [0.120, 0.259] | 0.802 [0.748, 0.853] | 0.138 [0.109, 0.171] | 1.000 [1.000, 1.000] | 0.895 [0.850, 0.935] | 1.000 |
| openai/gpt-6-luna-decisions | R0 | 100 | 46 | 54 | 0 | 1.000 [1.000, 1.000] | 0.717 [0.581, 0.841] | 0.241 [0.135, 0.364] | 0.738 [0.649, 0.819] | 0.167 [0.122, 0.218] | 1.000 [1.000, 1.000] | 0.870 [0.800, 0.930] | 1.000 |
| openai/gpt-6-luna-decisions | challenge (H1–H4) | 100 | 39 | 60 | 1 | 1.000 [1.000, 1.000] | 0.872 [0.767, 0.960] | 0.133 [0.055, 0.224] | 0.869 [0.805, 0.930] | 0.109 [0.066, 0.157] | 1.000 [1.000, 1.000] | 0.920 [0.860, 0.970] | 1.000 |
| openai/gpt-6-luna-decisions | H1 | 30 | 1 | 29 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.103 [0.000, 0.233] | 0.948 [0.893, 1.000] | 0.069 [0.016, 0.146] | 1.000 [1.000, 1.000] | 0.900 [0.800, 1.000] | 1.000 |
| openai/gpt-6-luna-decisions | H2a | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.019 [0.002, 0.045] | 1.000 [1.000, 1.000] | 0.933 [0.800, 1.000] | 1.000 |
| openai/gpt-6-luna-decisions | H2b | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 0.875 [0.600, 1.000] | 0.429 [0.000, 0.800] | 0.723 [0.491, 0.938] | 0.221 [0.060, 0.412] | 1.000 [1.000, 1.000] | 0.867 [0.667, 1.000] | 1.000 |
| openai/gpt-6-luna-decisions | H3 | 20 | 13 | 6 | 1 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.333 [0.000, 0.750] | 0.833 [0.625, 1.000] | 0.087 [0.033, 0.160] | 1.000 [1.000, 1.000] | 0.900 [0.750, 1.000] | 1.000 |
| openai/gpt-6-luna-decisions | H4 | 20 | 9 | 11 | 0 | 1.000 [1.000, 1.000] | 0.556 [0.222, 0.889] | 0.000 [0.000, 0.000] | 0.778 [0.611, 0.944] | 0.171 [0.034, 0.331] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| perplexity/pplx-decider-v1.2 | all S0 | 200 | 85 | 114 | 1 | 0.995 [0.985, 1.000] | 0.788 [0.692, 0.872] | 0.026 [0.000, 0.059] | 0.881 [0.831, 0.924] | 0.080 [0.059, 0.107] | 1.000 [1.000, 1.000] | 0.980 [0.960, 0.995] | 1.000 |
| perplexity/pplx-decider-v1.2 | R0 | 100 | 46 | 54 | 0 | 1.000 [1.000, 1.000] | 0.761 [0.627, 0.882] | 0.056 [0.000, 0.125] | 0.853 [0.781, 0.917] | 0.103 [0.069, 0.143] | 1.000 [1.000, 1.000] | 0.960 [0.920, 0.990] | 1.000 |
| perplexity/pplx-decider-v1.2 | challenge (H1–H4) | 100 | 39 | 60 | 1 | 0.990 [0.969, 1.000] | 0.821 [0.697, 0.927] | 0.000 [0.000, 0.000] | 0.910 [0.848, 0.963] | 0.057 [0.029, 0.090] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| perplexity/pplx-decider-v1.2 | H1 | 30 | 1 | 29 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.005 [0.001, 0.013] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| perplexity/pplx-decider-v1.2 | H2a | 15 | 8 | 7 | 0 | 0.933 [0.800, 1.000] | 0.875 [0.600, 1.000] | 0.000 [0.000, 0.000] | 0.938 [0.800, 1.000] | 0.065 [0.001, 0.172] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| perplexity/pplx-decider-v1.2 | H2b | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 0.875 [0.600, 1.000] | 0.000 [0.000, 0.000] | 0.938 [0.800, 1.000] | 0.068 [0.005, 0.166] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| perplexity/pplx-decider-v1.2 | H3 | 20 | 13 | 6 | 1 | 1.000 [1.000, 1.000] | 0.846 [0.615, 1.000] | 0.000 [0.000, 0.000] | 0.923 [0.808, 1.000] | 0.082 [0.006, 0.179] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| perplexity/pplx-decider-v1.2 | H4 | 20 | 9 | 11 | 0 | 1.000 [1.000, 1.000] | 0.667 [0.333, 1.000] | 0.000 [0.000, 0.000] | 0.833 [0.667, 1.000] | 0.100 [0.023, 0.195] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| typesafe/jev-1.14 | all S0 | 200 | 85 | 114 | 1 | 1.000 [1.000, 1.000] | 0.753 [0.667, 0.840] | 0.035 [0.008, 0.073] | 0.859 [0.810, 0.904] | 0.086 [0.063, 0.114] | 0.970 [0.945, 0.990] | 0.965 [0.940, 0.985] | 1.000 |
| typesafe/jev-1.14 | R0 | 100 | 46 | 54 | 0 | 1.000 [1.000, 1.000] | 0.739 [0.604, 0.857] | 0.056 [0.000, 0.122] | 0.842 [0.767, 0.911] | 0.114 [0.074, 0.158] | 0.970 [0.930, 1.000] | 0.950 [0.900, 0.990] | 1.000 |
| typesafe/jev-1.14 | challenge (H1–H4) | 100 | 39 | 60 | 1 | 1.000 [1.000, 1.000] | 0.769 [0.643, 0.892] | 0.017 [0.000, 0.054] | 0.876 [0.809, 0.938] | 0.058 [0.030, 0.089] | 0.970 [0.930, 1.000] | 0.980 [0.950, 1.000] | 1.000 |
| typesafe/jev-1.14 | H1 | 30 | 1 | 29 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.004 [0.001, 0.009] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| typesafe/jev-1.14 | H2a | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.005 [0.001, 0.011] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| typesafe/jev-1.14 | H2b | 15 | 8 | 7 | 0 | 1.000 [1.000, 1.000] | 0.750 [0.429, 1.000] | 0.143 [0.000, 0.429] | 0.804 [0.600, 1.000] | 0.097 [0.009, 0.204] | 0.933 [0.800, 1.000] | 0.933 [0.800, 1.000] | 1.000 |
| typesafe/jev-1.14 | H3 | 20 | 13 | 6 | 1 | 1.000 [1.000, 1.000] | 0.846 [0.625, 1.000] | 0.000 [0.000, 0.000] | 0.923 [0.812, 1.000] | 0.057 [0.003, 0.130] | 0.950 [0.850, 1.000] | 1.000 [1.000, 1.000] | 1.000 |
| typesafe/jev-1.14 | H4 | 20 | 9 | 11 | 0 | 1.000 [1.000, 1.000] | 0.444 [0.125, 0.800] | 0.000 [0.000, 0.000] | 0.722 [0.562, 0.900] | 0.150 [0.047, 0.269] | 0.950 [0.850, 1.000] | 0.950 [0.850, 1.000] | 1.000 |

Covered links only (model gave correct/wrong):

| model | group | balanced_accuracy_covered | recall_wrong_covered | fpr_covered |
|---|---|---|---|---|
| baseten/bison-1 | all S0 | 0.843 | 0.694 | 0.009 |
| baseten/bison-1 | R0 | 0.795 | 0.609 | 0.019 |
| baseten/bison-1 | challenge (H1–H4) | 0.897 | 0.795 | 0.000 |
| baseten/bison-1 | H1 | 1.000 | 1.000 | 0.000 |
| baseten/bison-1 | H2a | 1.000 | 1.000 | 0.000 |
| baseten/bison-1 | H2b | 0.875 | 0.750 | 0.000 |
| baseten/bison-1 | H3 | 0.885 | 0.769 | 0.000 |
| baseten/bison-1 | H4 | 0.833 | 0.667 | 0.000 |
| cloudflare/clef | all S0 | 0.859 | 0.765 | 0.047 |
| cloudflare/clef | R0 | 0.813 | 0.730 | 0.104 |
| cloudflare/clef | challenge (H1–H4) | 0.903 | 0.806 | 0.000 |
| cloudflare/clef | H1 | 1.000 | 1.000 | 0.000 |
| cloudflare/clef | H2a | 0.917 | 0.833 | 0.000 |
| cloudflare/clef | H2b | 0.917 | 0.833 | 0.000 |
| cloudflare/clef | H3 | 0.889 | 0.778 | 0.000 |
| cloudflare/clef | H4 | 0.889 | 0.778 | 0.000 |
| google/gemini-decision-1 | all S0 | 0.862 | 0.786 | 0.061 |
| google/gemini-decision-1 | R0 | 0.814 | 0.739 | 0.111 |
| google/gemini-decision-1 | challenge (H1–H4) | 0.913 | 0.842 | 0.017 |
| google/gemini-decision-1 | H1 | 1.000 | 1.000 | 0.000 |
| google/gemini-decision-1 | H2a | 1.000 | 1.000 | 0.000 |
| google/gemini-decision-1 | H2b | 0.866 | 0.875 | 0.143 |
| google/gemini-decision-1 | H3 | 0.962 | 0.923 | 0.000 |
| google/gemini-decision-1 | H4 | 0.778 | 0.556 | 0.000 |
| liquid/d1.3-ultra | all S0 | 0.872 | 0.762 | 0.018 |
| liquid/d1.3-ultra | R0 | 0.862 | 0.761 | 0.037 |
| liquid/d1.3-ultra | challenge (H1–H4) | 0.882 | 0.763 | 0.000 |
| liquid/d1.3-ultra | H1 | 1.000 | 1.000 | 0.000 |
| liquid/d1.3-ultra | H2a | 0.929 | 0.857 | 0.000 |
| liquid/d1.3-ultra | H2b | 0.812 | 0.625 | 0.000 |
| liquid/d1.3-ultra | H3 | 0.885 | 0.769 | 0.000 |
| liquid/d1.3-ultra | H4 | 0.889 | 0.778 | 0.000 |
| microsoft/microsoft-decision-1.1 | all S0 | 0.899 | 0.824 | 0.026 |
| microsoft/microsoft-decision-1.1 | R0 | 0.874 | 0.804 | 0.056 |
| microsoft/microsoft-decision-1.1 | challenge (H1–H4) | 0.923 | 0.846 | 0.000 |
| microsoft/microsoft-decision-1.1 | H1 | 1.000 | 1.000 | 0.000 |
| microsoft/microsoft-decision-1.1 | H2a | 1.000 | 1.000 | 0.000 |
| microsoft/microsoft-decision-1.1 | H2b | 0.812 | 0.625 | 0.000 |
| microsoft/microsoft-decision-1.1 | H3 | 0.923 | 0.846 | 0.000 |
| microsoft/microsoft-decision-1.1 | H4 | 0.944 | 0.889 | 0.000 |
| openai/gpt-6-luna-decisions | all S0 | 0.802 | 0.788 | 0.184 |
| openai/gpt-6-luna-decisions | R0 | 0.738 | 0.717 | 0.241 |
| openai/gpt-6-luna-decisions | challenge (H1–H4) | 0.869 | 0.872 | 0.133 |
| openai/gpt-6-luna-decisions | H1 | 0.948 | 1.000 | 0.103 |
| openai/gpt-6-luna-decisions | H2a | 1.000 | 1.000 | 0.000 |
| openai/gpt-6-luna-decisions | H2b | 0.723 | 0.875 | 0.429 |
| openai/gpt-6-luna-decisions | H3 | 0.833 | 1.000 | 0.333 |
| openai/gpt-6-luna-decisions | H4 | 0.778 | 0.556 | 0.000 |
| perplexity/pplx-decider-v1.2 | all S0 | 0.886 | 0.798 | 0.026 |
| perplexity/pplx-decider-v1.2 | R0 | 0.853 | 0.761 | 0.056 |
| perplexity/pplx-decider-v1.2 | challenge (H1–H4) | 0.921 | 0.842 | 0.000 |
| perplexity/pplx-decider-v1.2 | H1 | 1.000 | 1.000 | 0.000 |
| perplexity/pplx-decider-v1.2 | H2a | 1.000 | 1.000 | 0.000 |
| perplexity/pplx-decider-v1.2 | H2b | 0.938 | 0.875 | 0.000 |
| perplexity/pplx-decider-v1.2 | H3 | 0.923 | 0.846 | 0.000 |
| perplexity/pplx-decider-v1.2 | H4 | 0.833 | 0.667 | 0.000 |
| typesafe/jev-1.14 | all S0 | 0.859 | 0.753 | 0.035 |
| typesafe/jev-1.14 | R0 | 0.842 | 0.739 | 0.056 |
| typesafe/jev-1.14 | challenge (H1–H4) | 0.876 | 0.769 | 0.017 |
| typesafe/jev-1.14 | H1 | 1.000 | 1.000 | 0.000 |
| typesafe/jev-1.14 | H2a | 1.000 | 1.000 | 0.000 |
| typesafe/jev-1.14 | H2b | 0.804 | 0.750 | 0.143 |
| typesafe/jev-1.14 | H3 | 0.923 | 0.846 | 0.000 |
| typesafe/jev-1.14 | H4 | 0.722 | 0.444 | 0.000 |

## Paired bootstrap differences in balanced accuracy vs the best model on all S0 (microsoft/microsoft-decision-1.1)

| group | model | vs | BA difference |
|---|---|---|---|
| all S0 | baseten/bison-1 | microsoft/microsoft-decision-1.1 | -0.056 [-0.102, -0.012] |
| all S0 | cloudflare/clef | microsoft/microsoft-decision-1.1 | -0.145 [-0.201, -0.098] |
| all S0 | google/gemini-decision-1 | microsoft/microsoft-decision-1.1 | -0.041 [-0.089, 0.004] |
| all S0 | liquid/d1.3-ultra | microsoft/microsoft-decision-1.1 | -0.031 [-0.074, 0.010] |
| all S0 | openai/gpt-6-luna-decisions | microsoft/microsoft-decision-1.1 | -0.097 [-0.159, -0.034] |
| all S0 | perplexity/pplx-decider-v1.2 | microsoft/microsoft-decision-1.1 | -0.018 [-0.062, 0.025] |
| all S0 | typesafe/jev-1.14 | microsoft/microsoft-decision-1.1 | -0.040 [-0.084, 0.006] |
| R0 | baseten/bison-1 | microsoft/microsoft-decision-1.1 | -0.079 [-0.153, -0.008] |
| R0 | cloudflare/clef | microsoft/microsoft-decision-1.1 | -0.183 [-0.274, -0.100] |
| R0 | google/gemini-decision-1 | microsoft/microsoft-decision-1.1 | -0.060 [-0.136, 0.010] |
| R0 | liquid/d1.3-ultra | microsoft/microsoft-decision-1.1 | -0.012 [-0.079, 0.050] |
| R0 | openai/gpt-6-luna-decisions | microsoft/microsoft-decision-1.1 | -0.136 [-0.237, -0.042] |
| R0 | perplexity/pplx-decider-v1.2 | microsoft/microsoft-decision-1.1 | -0.022 [-0.091, 0.041] |
| R0 | typesafe/jev-1.14 | microsoft/microsoft-decision-1.1 | -0.033 [-0.100, 0.031] |
| challenge (H1–H4) | baseten/bison-1 | microsoft/microsoft-decision-1.1 | -0.026 [-0.077, 0.015] |
| challenge (H1–H4) | cloudflare/clef | microsoft/microsoft-decision-1.1 | -0.111 [-0.179, -0.054] |
| challenge (H1–H4) | google/gemini-decision-1 | microsoft/microsoft-decision-1.1 | -0.021 [-0.087, 0.041] |
| challenge (H1–H4) | liquid/d1.3-ultra | microsoft/microsoft-decision-1.1 | -0.051 [-0.111, 0.000] |
| challenge (H1–H4) | openai/gpt-6-luna-decisions | microsoft/microsoft-decision-1.1 | -0.054 [-0.133, 0.022] |
| challenge (H1–H4) | perplexity/pplx-decider-v1.2 | microsoft/microsoft-decision-1.1 | -0.013 [-0.071, 0.038] |
| challenge (H1–H4) | typesafe/jev-1.14 | microsoft/microsoft-decision-1.1 | -0.047 [-0.111, 0.014] |

## Confusion tables (reference x model outcome, run 0)

**baseten/bison-1 — all S0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 113 | 1 | 0 | 0 | 0 |
| wrong | 26 | 59 | 0 | 0 | 0 |
| cannot_tell | 1 | 0 | 0 | 0 | 0 |

**baseten/bison-1 — R0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 53 | 1 | 0 | 0 | 0 |
| wrong | 18 | 28 | 0 | 0 | 0 |
| cannot_tell | 0 | 0 | 0 | 0 | 0 |

**baseten/bison-1 — challenge (H1–H4)**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 60 | 0 | 0 | 0 | 0 |
| wrong | 8 | 31 | 0 | 0 | 0 |
| cannot_tell | 1 | 0 | 0 | 0 | 0 |

**cloudflare/clef — all S0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 102 | 5 | 7 | 0 | 0 |
| wrong | 16 | 52 | 17 | 0 | 0 |
| cannot_tell | 0 | 0 | 1 | 0 | 0 |

**cloudflare/clef — R0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 43 | 5 | 6 | 0 | 0 |
| wrong | 10 | 27 | 9 | 0 | 0 |
| cannot_tell | 0 | 0 | 0 | 0 | 0 |

**cloudflare/clef — challenge (H1–H4)**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 59 | 0 | 1 | 0 | 0 |
| wrong | 6 | 25 | 8 | 0 | 0 |
| cannot_tell | 0 | 0 | 1 | 0 | 0 |

**google/gemini-decision-1 — all S0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 107 | 7 | 0 | 0 | 0 |
| wrong | 18 | 66 | 1 | 0 | 0 |
| cannot_tell | 0 | 1 | 0 | 0 | 0 |

**google/gemini-decision-1 — R0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 48 | 6 | 0 | 0 | 0 |
| wrong | 12 | 34 | 0 | 0 | 0 |
| cannot_tell | 0 | 0 | 0 | 0 | 0 |

**google/gemini-decision-1 — challenge (H1–H4)**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 59 | 1 | 0 | 0 | 0 |
| wrong | 6 | 32 | 1 | 0 | 0 |
| cannot_tell | 0 | 1 | 0 | 0 | 0 |

**liquid/d1.3-ultra — all S0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 112 | 2 | 0 | 0 | 0 |
| wrong | 20 | 64 | 1 | 0 | 0 |
| cannot_tell | 1 | 0 | 0 | 0 | 0 |

**liquid/d1.3-ultra — R0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 52 | 2 | 0 | 0 | 0 |
| wrong | 11 | 35 | 0 | 0 | 0 |
| cannot_tell | 0 | 0 | 0 | 0 | 0 |

**liquid/d1.3-ultra — challenge (H1–H4)**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 60 | 0 | 0 | 0 | 0 |
| wrong | 9 | 29 | 1 | 0 | 0 |
| cannot_tell | 1 | 0 | 0 | 0 | 0 |

**microsoft/microsoft-decision-1.1 — all S0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 111 | 3 | 0 | 0 | 0 |
| wrong | 15 | 70 | 0 | 0 | 0 |
| cannot_tell | 0 | 1 | 0 | 0 | 0 |

**microsoft/microsoft-decision-1.1 — R0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 51 | 3 | 0 | 0 | 0 |
| wrong | 9 | 37 | 0 | 0 | 0 |
| cannot_tell | 0 | 0 | 0 | 0 | 0 |

**microsoft/microsoft-decision-1.1 — challenge (H1–H4)**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 60 | 0 | 0 | 0 | 0 |
| wrong | 6 | 33 | 0 | 0 | 0 |
| cannot_tell | 0 | 1 | 0 | 0 | 0 |

**openai/gpt-6-luna-decisions — all S0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 93 | 21 | 0 | 0 | 0 |
| wrong | 18 | 67 | 0 | 0 | 0 |
| cannot_tell | 0 | 1 | 0 | 0 | 0 |

**openai/gpt-6-luna-decisions — R0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 41 | 13 | 0 | 0 | 0 |
| wrong | 13 | 33 | 0 | 0 | 0 |
| cannot_tell | 0 | 0 | 0 | 0 | 0 |

**openai/gpt-6-luna-decisions — challenge (H1–H4)**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 52 | 8 | 0 | 0 | 0 |
| wrong | 5 | 34 | 0 | 0 | 0 |
| cannot_tell | 0 | 1 | 0 | 0 | 0 |

**perplexity/pplx-decider-v1.2 — all S0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 111 | 3 | 0 | 0 | 0 |
| wrong | 17 | 67 | 1 | 0 | 0 |
| cannot_tell | 0 | 1 | 0 | 0 | 0 |

**perplexity/pplx-decider-v1.2 — R0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 51 | 3 | 0 | 0 | 0 |
| wrong | 11 | 35 | 0 | 0 | 0 |
| cannot_tell | 0 | 0 | 0 | 0 | 0 |

**perplexity/pplx-decider-v1.2 — challenge (H1–H4)**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 60 | 0 | 0 | 0 | 0 |
| wrong | 6 | 32 | 1 | 0 | 0 |
| cannot_tell | 0 | 1 | 0 | 0 | 0 |

**typesafe/jev-1.14 — all S0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 110 | 4 | 0 | 0 | 0 |
| wrong | 21 | 64 | 0 | 0 | 0 |
| cannot_tell | 1 | 0 | 0 | 0 | 0 |

**typesafe/jev-1.14 — R0**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 51 | 3 | 0 | 0 | 0 |
| wrong | 12 | 34 | 0 | 0 | 0 |
| cannot_tell | 0 | 0 | 0 | 0 | 0 |

**typesafe/jev-1.14 — challenge (H1–H4)**

| reference | correct | wrong | cannot_tell | refusal | error |
|---|---|---|---|---|---|
| correct | 59 | 1 | 0 | 0 | 0 |
| wrong | 9 | 30 | 0 | 0 | 0 |
| cannot_tell | 1 | 0 | 0 | 0 | 0 |

## Cost basis (from the price list)

- baseten/bison-1: $0.07109 per 1,000 links (observed tokens: in 711, out 1.0, web searches 0)
- cloudflare/clef: $0.14128 per 1,000 links (observed tokens: in 736, out 0.0, web searches 0)
- google/gemini-decision-1: $0.06972 per 1,000 links (observed tokens: in 697, out 0.0, web searches 0)
- liquid/d1.3-ultra: $0.02820 per 1,000 links (observed tokens: in 671, out 0.0, web searches 0)
- microsoft/microsoft-decision-1.1: $0.02796 per 1,000 links (observed tokens: in 666, out 1.0, web searches 0)
- openai/gpt-6-luna-decisions: $0.07114 per 1,000 links (observed tokens: in 711, out 0.0, web searches 0)
- perplexity/pplx-decider-v1.2: $0.01395 per 1,000 links (observed tokens: in 698, out 1.0, web searches 0)
- typesafe/jev-1.14: $0.04088 per 1,000 links (observed tokens: in 973, out 40.0, web searches 0)

## Snapshots and providers seen in selection

- baseten/bison-1: snapshots {'baseten/bison-1-20261120': 600}; providers {'BaseTen': 600}
- cloudflare/clef: snapshots {'cloudflare/clef': 600}; providers {'DeepInfra': 600}
- google/gemini-decision-1: snapshots {'google/gemini-decision-1-20261111': 600}; providers {'Google AI Studio': 600}
- liquid/d1.3-ultra: snapshots {'liquid/d1.3-ultra-20261130': 600}; providers {'Liquid': 600}
- microsoft/microsoft-decision-1.1: snapshots {'microsoft/microsoft-decision-1.1-20261117': 600}; providers {'Azure': 600}
- openai/gpt-6-luna-decisions: snapshots {'openai/gpt-6-luna-decisions-20261006': 600}; providers {'OpenAI': 600}
- perplexity/pplx-decider-v1.2: snapshots {'perplexity/pplx-decider-v1.2-20261016': 600}; providers {'Perplexity': 600}
- typesafe/jev-1.14: snapshots {'typesafe/jev-1.14-20261014': 600}; providers {'TypeSafe': 600}

## Outcome counts per model and run

| model | run | cannot_tell | correct | wrong |
|---|---|---|---|---|
| baseten/bison-1 | 0 | 0 | 140 | 60 |
| baseten/bison-1 | 1 | 0 | 140 | 60 |
| baseten/bison-1 | 2 | 0 | 143 | 57 |
| cloudflare/clef | 0 | 25 | 118 | 57 |
| cloudflare/clef | 1 | 23 | 119 | 58 |
| cloudflare/clef | 2 | 24 | 119 | 57 |
| google/gemini-decision-1 | 0 | 1 | 125 | 74 |
| google/gemini-decision-1 | 1 | 1 | 125 | 74 |
| google/gemini-decision-1 | 2 | 1 | 125 | 74 |
| liquid/d1.3-ultra | 0 | 1 | 133 | 66 |
| liquid/d1.3-ultra | 1 | 1 | 133 | 66 |
| liquid/d1.3-ultra | 2 | 1 | 135 | 64 |
| microsoft/microsoft-decision-1.1 | 0 | 0 | 126 | 74 |
| microsoft/microsoft-decision-1.1 | 1 | 0 | 126 | 74 |
| microsoft/microsoft-decision-1.1 | 2 | 0 | 126 | 74 |
| openai/gpt-6-luna-decisions | 0 | 0 | 111 | 89 |
| openai/gpt-6-luna-decisions | 1 | 0 | 111 | 89 |
| openai/gpt-6-luna-decisions | 2 | 0 | 102 | 98 |
| perplexity/pplx-decider-v1.2 | 0 | 1 | 128 | 71 |
| perplexity/pplx-decider-v1.2 | 1 | 1 | 128 | 71 |
| perplexity/pplx-decider-v1.2 | 2 | 1 | 126 | 73 |
| typesafe/jev-1.14 | 0 | 0 | 132 | 68 |
| typesafe/jev-1.14 | 1 | 0 | 136 | 64 |
| typesafe/jev-1.14 | 2 | 0 | 139 | 61 |
