# GBRT+H: v2, ties fixed, demeaned target and GKX

Pre-committed in CLAUDE.md (2026-12-28); written by `src/21_gkx_month_label_check.py fixed`. v2 is the main replication; the other two are sensitivities. Test months 1987–2016. The demeaned predictions carry no month level, so they have no pooled R². Alphas: FF5 + momentum, NW 6 lags. GKX ≥ NYSE p20: IA Table A.10, read as equal-weighted (see `gkx_comparison.md`); GKX report no alphas and no value-weighted numbers there. Market: the month's mean return over all stocks.

| sample | measure | v2 | ties fixed | demeaned target | GKX |
|---|---|---|---|---|---|
| all | r2_cs (%) | 0.38 | 0.51 | 0.72 |  |
| all | rank IC | 0.0669 | 0.0691 | 0.0806 |  |
| all | pooled R2 (%), all stocks | 0.48 | 0.61 |  | 0.34 |
| all | pooled R2 (%), top 1,000 | 0.07 | 0.24 |  | 0.52 |
| all | pooled R2 (%), bottom 1,000 | 0.89 | 1.05 |  | 0.32 |
| all | EW H-L mean (monthly %) | 3.93 | 4.41 | 5.21 | 2.14 |
| all | EW H-L SD (monthly %) | 4.94 | 5.40 | 5.31 | 4.28 |
| all | EW H-L Sharpe | 2.76 | 2.83 | 3.40 | 1.73 |
| all | EW FF5+Mom alpha (monthly %) | 3.84 | 4.26 | 5.10 | 1.87 |
| all | EW FF5+Mom alpha t | 10.51 | 10.69 | 11.68 | 8.19 |
| all | EW turnover, 0.5 a side (%) | 133.04 | 130.07 | 134.31 | 134.24 |
| all | VW H-L mean (monthly %) | 1.12 | 1.87 | 2.42 | 0.99 |
| all | VW H-L SD (monthly %) | 5.54 | 7.21 | 6.10 | 4.22 |
| all | VW H-L Sharpe | 0.70 | 0.90 | 1.37 | 0.81 |
| all | VW FF5+Mom alpha (monthly %) | 0.68 | 1.30 | 1.80 | 0.66 |
| all | VW FF5+Mom alpha t | 2.69 | 3.50 | 5.14 | 3.11 |
| all | VW turnover, 0.5 a side (%) | 144.73 | 142.18 | 156.96 | 143.53 |
| >= NYSE p20 | r2_cs (%) | -0.27 | -0.09 | 0.16 |  |
| >= NYSE p20 | rank IC | 0.0376 | 0.0445 | 0.0568 |  |
| >= NYSE p20 | EW H-L mean (monthly %) | 0.97 | 1.41 | 1.98 | 1.58 |
| >= NYSE p20 | EW H-L SD (monthly %) | 5.31 | 5.97 | 5.68 | 3.86 |
| >= NYSE p20 | EW H-L Sharpe | 0.63 | 0.82 | 1.21 | 1.42 |
| >= NYSE p20 | EW FF5+Mom alpha (monthly %) | 0.37 | 0.65 | 1.22 |  |
| >= NYSE p20 | EW FF5+Mom alpha t | 2.07 | 3.22 | 5.07 |  |
| >= NYSE p20 | EW turnover, 0.5 a side (%) | 122.32 | 119.94 | 132.69 |  |
| >= NYSE p20 | VW H-L mean (monthly %) | 0.82 | 1.31 | 1.70 |  |
| >= NYSE p20 | VW H-L SD (monthly %) | 4.76 | 6.01 | 5.47 |  |
| >= NYSE p20 | VW H-L Sharpe | 0.60 | 0.76 | 1.08 |  |
| >= NYSE p20 | VW FF5+Mom alpha (monthly %) | 0.40 | 0.51 | 1.04 |  |
| >= NYSE p20 | VW FF5+Mom alpha t | 1.85 | 2.42 | 3.91 |  |
| >= NYSE p20 | VW turnover, 0.5 a side (%) | 130.65 | 126.28 | 144.83 |  |
| all | corr. mean prediction-market, training (mean of the builds) | 0.41 | 0.25 | 0.16 |  |
| all | corr. mean prediction-market, training (six builds, stock-weighted) | 0.45 | 0.30 | 0.20 |  |
| all | corr. mean prediction-market, test months | 0.04 | 0.04 | -0.02 |  |

## The pre-committed reading

| period | sample | measure | v2 | ties fixed | demeaned | tolerance | near v2 | near demeaned | between | gap closed | LW p vs v2 | LW p vs demeaned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1987-2016 | all | r2_cs (%) | 0.38 | 0.51 | 0.72 | ±0.05 | no | no | yes | 39% |  |  |
| 1987-2016 | all | rank IC | 0.0669 | 0.0691 | 0.0806 | ±0.005 | yes | no | yes | 16% |  |  |
| 1987-2016 | all | H-L Sharpe, EW | 2.76 | 2.83 | 3.40 | ±0.1 | yes | no | yes | 11% | 0.494 | 0.003 |
| 1987-2016 | all | H-L Sharpe, VW | 0.70 | 0.90 | 1.37 | ±0.1 | no | no | yes | 29% | 0.165 | 0.000 |
| 1988-2016 | all | r2_cs (%) | 0.39 | 0.53 | 0.72 | ±0.05 | no | no | yes | 42% |  |  |
| 1988-2016 | all | rank IC | 0.0675 | 0.0706 | 0.0793 | ±0.005 | yes | no | yes | 27% |  |  |
| 1988-2016 | all | H-L Sharpe, EW | 2.82 | 2.89 | 3.35 | ±0.1 | yes | no | yes | 13% | 0.525 | 0.012 |
| 1988-2016 | all | H-L Sharpe, VW | 0.72 | 0.90 | 1.35 | ±0.1 | no | no | yes | 29% | 0.184 | 0.001 |
| 1987-2016 | >= NYSE p20 | r2_cs (%) | -0.27 | -0.09 | 0.16 | ±0.05 | no | no | yes | 42% |  |  |
| 1987-2016 | >= NYSE p20 | rank IC | 0.0376 | 0.0445 | 0.0568 | ±0.005 | no | no | yes | 36% |  |  |
| 1987-2016 | >= NYSE p20 | H-L Sharpe, EW | 0.63 | 0.82 | 1.21 | ±0.1 | no | no | yes | 32% | 0.004 | 0.000 |
| 1987-2016 | >= NYSE p20 | H-L Sharpe, VW | 0.60 | 0.76 | 1.08 | ±0.1 | no | no | yes | 33% | 0.285 | 0.010 |
| 1988-2016 | >= NYSE p20 | r2_cs (%) | -0.27 | -0.09 | 0.15 | ±0.05 | no | no | yes | 43% |  |  |
| 1988-2016 | >= NYSE p20 | rank IC | 0.0385 | 0.0457 | 0.0557 | ±0.005 | no | no | yes | 42% |  |  |
| 1988-2016 | >= NYSE p20 | H-L Sharpe, EW | 0.65 | 0.82 | 1.18 | ±0.1 | no | no | yes | 33% | 0.004 | 0.001 |
| 1988-2016 | >= NYSE p20 | H-L Sharpe, VW | 0.62 | 0.75 | 1.08 | ±0.1 | no | no | yes | 30% | 0.358 | 0.009 |

**Outcome 3 of 4. IN BETWEEN: both the ties and the target contribute to the gap between v2 and the demeaned target.**

Mean gain share, % (the 15 remapped characteristics, *, and the ten largest in any fit):

| characteristic | v2 | ties fixed | demeaned target |
|---|---|---|---|
| `chcsho_12m` * | 28.4 | 0.6 | 0.3 |
| `ret_1_0` | 13.9 | 19.3 | 23.5 |
| `prc` | 6.0 | 10.1 | 9.8 |
| `age` * | 3.6 | 3.8 | 0.7 |
| `eqnpo_me` * | 3.5 | 0.5 | 0.3 |
| `ivol_hxz4_21d` | 3.4 | 4.9 | 2.9 |
| `eqnetis_at` * | 3.0 | 0.4 | 0.7 |
| `eqnpo_12m` * | 2.8 | 2.4 | 0.5 |
| `ret_12_1` | 2.5 | 3.9 | 3.9 |
| `be_me` | 2.4 | 3.4 | 4.1 |
| `resff3_12_1` | 2.2 | 5.1 | 0.7 |
| `rd_me` * | 2.1 | 1.3 | 1.9 |
| `seas_1_1an` | 1.7 | 2.8 | 2.0 |
| `ret_12_7` | 1.5 | 2.9 | 2.1 |
| `prc_highprc_252d` | 1.4 | 2.1 | 2.9 |
| `zero_trades_21d` | 1.3 | 2.5 | 3.3 |
| `market_equity` | 1.3 | 1.9 | 2.2 |
| `mispricing_perf` | 1.1 | 1.2 | 2.5 |
| `rd_sale` * | 1.1 | 0.2 | 0.4 |
| `inv_gr1a` * | 0.4 | 0.1 | 0.5 |
| `rd5_at` * | 0.3 | 0.2 | 0.1 |
| `debt_me` * | 0.3 | 0.0 | 0.0 |
| `fnl_gr1a` * | 0.2 | 0.0 | 0.1 |
| `netis_at` | 0.2 | 3.5 | 0.4 |
| `dbnetis_at` * | 0.0 | 0.0 | 0.1 |
| `nfna_gr1a` * | 0.0 | 0.0 | 0.1 |
| `tax_gr1a` * | 0.0 | 0.1 | 0.1 |
| `ncol_gr1a` * | 0.0 | 0.0 | 0.0 |
| all 15 * | 45.6 | 9.6 | 5.7 |
