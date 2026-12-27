# Month-label sensitivity: GBRT+H on a month-demeaned target against v2

Pre-committed in CLAUDE.md (2026-12-27); written by `src/21_gkx_month_label_check.py`. Only measures that do not depend on the month's level. LW p: Ledoit–Wolf test of equal Sharpe ratios (06's block bootstrap).

| period | sample | measure | v2 | demeaned target | difference | tolerance | within | LW p |
|---|---|---|---|---|---|---|---|---|
| 1987-2016 | all | r2_cs (%) | 0.38 | 0.72 | +0.35 | ±0.05 | no |  |
| 1987-2016 | all | rank IC | 0.0669 | 0.0806 | +0.0137 | ±0.005 | no |  |
| 1987-2016 | all | H-L Sharpe, EW | 2.76 | 3.40 | +0.64 | ±0.1 | no | 0.01 |
| 1987-2016 | all | H-L Sharpe, VW | 0.70 | 1.37 | +0.67 | ±0.1 | no | 0.00 |
| 1988-2016 | all | r2_cs (%) | 0.39 | 0.72 | +0.33 | ±0.05 | no |  |
| 1988-2016 | all | rank IC | 0.0675 | 0.0793 | +0.0118 | ±0.005 | no |  |
| 1988-2016 | all | H-L Sharpe, EW | 2.82 | 3.35 | +0.54 | ±0.1 | no | 0.03 |
| 1988-2016 | all | H-L Sharpe, VW | 0.72 | 1.35 | +0.63 | ±0.1 | no | 0.00 |
| 1987-2016 | >= NYSE p20 | r2_cs (%) | -0.27 | 0.16 | +0.42 | ±0.05 | no |  |
| 1987-2016 | >= NYSE p20 | rank IC | 0.0376 | 0.0568 | +0.0192 | ±0.005 | no |  |
| 1987-2016 | >= NYSE p20 | H-L Sharpe, EW | 0.63 | 1.21 | +0.57 | ±0.1 | no | 0.00 |
| 1987-2016 | >= NYSE p20 | H-L Sharpe, VW | 0.60 | 1.08 | +0.48 | ±0.1 | no | 0.00 |
| 1988-2016 | >= NYSE p20 | r2_cs (%) | -0.27 | 0.15 | +0.42 | ±0.05 | no |  |
| 1988-2016 | >= NYSE p20 | rank IC | 0.0385 | 0.0557 | +0.0171 | ±0.005 | no |  |
| 1988-2016 | >= NYSE p20 | H-L Sharpe, EW | 0.65 | 1.18 | +0.53 | ±0.1 | no | 0.00 |
| 1988-2016 | >= NYSE p20 | H-L Sharpe, VW | 0.62 | 1.08 | +0.46 | ±0.1 | no | 0.00 |

**DIFFERENT: 8 of 8 differences (1987-2016) are outside the tolerances. Ambiguous: the target changed as well as the value of a month label.**

Mean gain share, % (the ten largest in either fit; * = tied values that vary by month):

| characteristic | v2 | demeaned target |
|---|---|---|
| `chcsho_12m` * | 28.4 | 0.3 |
| `ret_1_0` | 13.9 | 23.5 |
| `prc` | 6.0 | 9.8 |
| `age` * | 3.6 | 0.7 |
| `eqnpo_me` * | 3.5 | 0.3 |
| `ivol_hxz4_21d` | 3.4 | 2.9 |
| `eqnetis_at` * | 3.0 | 0.7 |
| `eqnpo_12m` * | 2.8 | 0.5 |
| `ret_12_1` | 2.5 | 3.9 |
| `be_me` | 2.4 | 4.1 |
| `ret_12_7` | 1.5 | 2.1 |
| `prc_highprc_252d` | 1.4 | 2.9 |
| `zero_trades_21d` | 1.3 | 3.3 |
| `market_equity` | 1.3 | 2.2 |
| `mispricing_perf` | 1.1 | 2.5 |
| `inv_gr1a` * | 0.4 | 0.5 |
