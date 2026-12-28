# Replication of Gu, Kelly & Xiu (2020): ours next to theirs

Test period 1987-2016; fitted on all stocks. Percent unless marked. Sources: GKX (2020) RFS 33(5) and its Internet Appendix (IA). Differences in design: `gkx_differences.md`.

| measure | sample | gkx_enet_h | ours_enet_h | gkx_gbrt_h | ours_gbrt_h | source |
|---|---|---|---|---|---|---|
| R2oos | all | 0.11 | 0.43 | 0.34 | 0.45 | Table 1, p. 2250 |
| R2oos | top1000 | 0.25 | 0.09 | 0.52 | -0.04 | Table 1, p. 2250 |
| R2oos | bottom1000 | 0.20 | 0.53 | 0.32 | 0.91 | Table 1, p. 2250 |
| H-L Pred (monthly %) | VW | 1.70 | 4.15 | 1.56 | 4.87 | Table 7, p. 2266 |
| H-L Avg (monthly %) | VW | 0.60 | 1.73 | 0.99 | 1.03 | Table 7, p. 2266 |
| H-L SD (monthly %) | VW | 5.37 | 5.30 | 4.22 | 5.63 | Table 7, p. 2266 |
| H-L Sharpe (annual) | VW | 0.39 | 1.13 | 0.81 | 0.64 | Table 7, p. 2266 |
| H-L Pred (monthly %) | EW | 1.76 | 4.45 | 1.68 | 5.82 | IA Table A.9, p. 25 |
| H-L Avg (monthly %) | EW | 2.11 | 3.83 | 2.14 | 3.95 | IA Table A.9, p. 25 |
| H-L SD (monthly %) | EW | 5.50 | 4.95 | 4.28 | 5.10 | IA Table A.9, p. 25 |
| H-L Sharpe (annual) | EW | 1.33 | 2.68 | 1.73 | 2.68 | IA Table A.9, p. 25 |
| Max drawdown (%) | VW | 60.71 | 59.88 | 48.75 | 82.22 | Table 8, p. 2267 |
| Worst month (%) | VW | 27.40 | 29.05 | 21.83 | 28.33 | Table 8, p. 2267 |
| Turnover (%) | VW | 151.59 | 307.34 | 143.53 | 280.39 | Table 8, p. 2267 |
| Turnover, each side scaled to 0.5 (%) | VW | 151.59 | 154.11 | 143.53 | 140.22 | Table 8, p. 2267 (GKX-comparable scaling) |
| FF5+Mom alpha (monthly %) | VW | -0.23 | 1.17 | 0.66 | 0.58 | Table 8, p. 2267 |
| FF5+Mom alpha t | VW | -0.89 | 4.15 | 3.11 | 2.69 | Table 8, p. 2267 |
| FF5+Mom R2 (%) | VW | 28.04 | 42.13 | 20.68 | 47.05 | Table 8, p. 2267 |
| Information ratio | VW | -0.17 | 0.99 | 0.61 | 0.48 | Table 8, p. 2267 |
| Max drawdown (%) | EW | 33.70 | 53.81 | 37.19 | 52.45 | Table 8, p. 2267 |
| Worst month (%) | EW | 32.35 | 25.93 | 22.34 | 28.57 | Table 8, p. 2267 |
| Turnover (%) | EW | 142.78 | 279.62 | 134.24 | 258.51 | Table 8, p. 2267 |
| Turnover, each side scaled to 0.5 (%) | EW | 142.78 | 140.76 | 134.24 | 130.11 | Table 8, p. 2267 (GKX-comparable scaling) |
| FF5+Mom alpha (monthly %) | EW | 1.52 | 3.39 | 1.87 | 3.83 | Table 8, p. 2267 |
| FF5+Mom alpha t | EW | 4.77 | 10.10 | 8.19 | 10.62 | Table 8, p. 2267 |
| FF5+Mom R2 (%) | EW | 20.89 | 32.45 | 11.19 | 27.05 | Table 8, p. 2267 |
| Information ratio | EW | 0.93 | 2.86 | 1.60 | 3.02 | Table 8, p. 2267 |
| DM GBRT+H vs ENet+H (positive = GBRT better) | all |  |  | 1.40 | 0.22 | Table 3, p. 2253 (ENet+H row, GBRT+H column) |
| H-L Avg (monthly %), one-month skip | EW, all stocks |  | 1.83 |  | 1.84 | ours: sorted at t, held over t+2 (bid-ask bounce check); no GKX counterpart |
| H-L Sharpe (annual), one-month skip | EW, all stocks |  | 1.58 |  | 1.55 | ours: sorted at t, held over t+2 (bid-ask bounce check); no GKX counterpart |
| H-L Avg (monthly %), one-month skip | VW, all stocks |  | 0.90 |  | 0.82 | ours: sorted at t, held over t+2 (bid-ask bounce check); no GKX counterpart |
| H-L Sharpe (annual), one-month skip | VW, all stocks |  | 0.59 |  | 0.50 | ours: sorted at t, held over t+2 (bid-ask bounce check); no GKX counterpart |
| H-L Avg (monthly %), no skip (same months) | EW, >= NYSE p20 stocks |  | 1.62 |  | 0.98 | ours: no skip, Feb 1987-Dec 2016; no GKX counterpart |
| H-L Avg (monthly %), one-month skip | EW, >= NYSE p20 stocks |  | 0.97 |  | 0.69 | ours: sorted at t, held over t+2 (bid-ask bounce check); no GKX counterpart |
| H-L Sharpe (annual), no skip (same months) | EW, >= NYSE p20 stocks |  | 1.06 |  | 0.61 | ours: no skip, Feb 1987-Dec 2016; no GKX counterpart |
| H-L Sharpe (annual), one-month skip | EW, >= NYSE p20 stocks |  | 0.69 |  | 0.46 | ours: sorted at t, held over t+2 (bid-ask bounce check); no GKX counterpart |
| H-L Avg (monthly %), no skip (same months) | VW, >= NYSE p20 stocks |  | 1.37 |  | 0.76 | ours: no skip, Feb 1987-Dec 2016; no GKX counterpart |
| H-L Avg (monthly %), one-month skip | VW, >= NYSE p20 stocks |  | 0.77 |  | 0.64 | ours: sorted at t, held over t+2 (bid-ask bounce check); no GKX counterpart |
| H-L Sharpe (annual), no skip (same months) | VW, >= NYSE p20 stocks |  | 0.90 |  | 0.53 | ours: no skip, Feb 1987-Dec 2016; no GKX counterpart |
| H-L Sharpe (annual), one-month skip | VW, >= NYSE p20 stocks |  | 0.51 |  | 0.45 | ours: sorted at t, held over t+2 (bid-ask bounce check); no GKX counterpart |
| r2_cs (ours, %) | all |  | 0.34 |  |  | not reported by GKX |
| r2_cs (ours, %) | all |  |  |  | 0.32 | not reported by GKX |

Fig. 3, p. 2251: ENet+H < 5 characteristics until about 1997, then 20-40; GBRT+H about 30, rising to 50
