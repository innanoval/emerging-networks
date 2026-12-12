# S0 design as drawn (2026-12-01, seed 20261201)

| Stratum | n | Catchment | Rule |
|---|---:|---:|---|
| R0 | 100 | 39,191,609 | simple random sample of all links |
| H1 | 30 | 12,309 | links created only by the mislink remap |
| H2a | 15 | 446 | acronym-like concept names; concept-first (catchment = concepts) |
| H2b | 15 | 1,365 | short (<=5 chars) common-word names; concept-first (catchment = concepts) |
| H3 | 20 | 1,672 | parenthetical (disambiguated) Wikipedia titles; concept-first |
| H4 | 20 | 340 | pool of 600 random AI-concept links; eligible = concept QID absent from paper's OpenAlex concepts; pool status {'disagrees': 340, 'agrees': 260} |

Strata were drawn in this order, each without replacement from links not drawn before.
Concept-first strata: catchment counts concepts; inclusion probability per link = (n / concepts) x (1 / links of the concept).

Concepts in the concept-first strata:

- **H2a**: QAP, V, MSTAR, ABB, BB84, HL7, CBS, U (kana), WTMC, ML-KEM, ASEAN, BRCA1, PATH (rail system), BMW, ASP.NET
- **H2b**: Beer, Porto, Atlas (topology), List (abstract data type), Tonga, Oasis, Flow (video game), Tort, Fat, Dumai, Skarn, Flow (brand), Vedas, Sun, Sky
- **H3**: Minimal polynomial (field theory), Texas Rangers (baseball), International Network for Contemporary Performing Arts (IETM), Glomerulus (kidney), Overtime (sports), Systematic (band), Inversion (video game), Leakage (electronics), Normal form (abstract rewriting), Suture (geology), Ray tracing (graphics), Eddy (fluid dynamics), Flask (web framework), Focused (band), Similarity (psychology), Series (mathematics), Bash (Unix shell), Air gap (networking), Antecedent (grammar), Projection (mathematics)
