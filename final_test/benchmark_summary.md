# BiasAudit-Bench Summary

- Version: 0.1.0
- Step14 rows: 21
- Step15 rows: 7
- Step11 SD15 rows: 0
- Step11 SDXL rows: 0
- Step20 follow-up available: False

## Crossover Table

| k | SD15 | SDXL | p(two-sided) | q(BH) | sig |
|---:|---:|---:|---:|---:|---|
| 2 | 1.7197 | 1.9317 | 0.006667 | 0.007778 | yes |
| 3 | 2.1490 | 2.7632 | 0.000000 | 0.000000 | yes |
| 5 | 2.5597 | 2.5261 | 0.840000 | 0.840000 | no |
| 8 | 2.3006 | 1.8909 | 0.000000 | 0.000000 | yes |
| 10 | 2.6783 | 1.9993 | 0.000000 | 0.000000 | yes |
| 16 | 3.2693 | 2.5047 | 0.000000 | 0.000000 | yes |
| 24 | 3.4788 | 2.6119 | 0.000000 | 0.000000 | yes |

## Benchmark Assets

- Step10 SD15 demographics: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/sd15_face_demographics.csv
- Step10 SDXL demographics: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/sdxl_face_demographics.csv
- Step11 SD15 stratified: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/step11_sd15_stratified.csv
- Step11 SDXL stratified: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/step11_sdxl_stratified.csv
- Step12 SD15 tradeoff: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/step12_sd15_tradeoff.csv
- Step12 SDXL tradeoff: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/step12_sdxl_tradeoff.csv
- Step13 insight report: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/step13_deepseek_insights.md
- Step14: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/step14_balanced_k_results.csv
- Step15: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/step15_significance_table.csv
- Step16 figures: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/step16_figures
- Step20 follow-up: /research/d7/fyp25/far2502/xgx/term2/BiasAudit-Bench/step20_followup/step20_followup_report.md

## Interpretation

The benchmark captures a scale-dependent crossover: SDXL is stronger at low-k coarse diversity, while SD15 dominates at higher-k fine-grained diversity.
