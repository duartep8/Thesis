# Replication of Gu, Kelly & Xiu (2020): ours next to theirs (sensitivity: choices by validation squared error)

Test period 1987-2016; fitted on all stocks. Percent unless marked. Sources: GKX (2020) RFS 33(5) and its Internet Appendix (IA). Differences in design: `gkx_differences.md`.

| measure | sample | gkx_enet_h | ours_enet_h | gkx_gbrt_h | ours_gbrt_h | source |
|---|---|---|---|---|---|---|
| R2oos | all | 0.11 | 0.43 | 0.34 | 0.49 | Table 1, p. 2250 |
| R2oos | top1000 | 0.25 | 0.08 | 0.52 | 0.04 | Table 1, p. 2250 |
| R2oos | bottom1000 | 0.20 | 0.52 | 0.32 | 0.92 | Table 1, p. 2250 |
| H-L Pred (monthly %) | VW | 1.70 | 4.14 | 1.56 | 4.65 | Table 7, p. 2266 |
| H-L Avg (monthly %) | VW | 0.60 | 1.70 | 0.99 | 1.11 | Table 7, p. 2266 |
| H-L SD (monthly %) | VW | 5.37 | 5.39 | 4.22 | 5.39 | Table 7, p. 2266 |
| H-L Sharpe (annual) | VW | 0.39 | 1.09 | 0.81 | 0.72 | Table 7, p. 2266 |
| H-L Pred (monthly %) | EW | 1.76 | 4.45 | 1.68 | 5.62 | IA Table A.9, p. 25 |
| H-L Avg (monthly %) | EW | 2.11 | 3.84 | 2.14 | 3.99 | IA Table A.9, p. 25 |
| H-L SD (monthly %) | EW | 5.50 | 4.94 | 4.28 | 4.99 | IA Table A.9, p. 25 |
| H-L Sharpe (annual) | EW | 1.33 | 2.69 | 1.73 | 2.78 | IA Table A.9, p. 25 |
| Max drawdown (%) | VW | 60.71 | 67.17 | 48.75 | 54.74 | Table 8, p. 2267 |
| Worst month (%) | VW | 27.40 | 29.01 | 21.83 | 18.40 | Table 8, p. 2267 |
| Turnover (%) | VW | 151.59 | 307.83 | 143.53 | 289.12 | Table 8, p. 2267 |
| Turnover, each side scaled to 0.5 (%) | VW | 151.59 | 154.34 | 143.53 | 144.67 | Table 8, p. 2267 (GKX-comparable scaling) |
| FF5+Mom alpha (monthly %) | VW | -0.23 | 1.12 | 0.66 | 0.66 | Table 8, p. 2267 |
| FF5+Mom alpha t | VW | -0.89 | 3.92 | 3.11 | 2.69 | Table 8, p. 2267 |
| FF5+Mom R2 (%) | VW | 28.04 | 42.79 | 20.68 | 36.54 | Table 8, p. 2267 |
| Information ratio | VW | -0.17 | 0.95 | 0.61 | 0.53 | Table 8, p. 2267 |
| Max drawdown (%) | EW | 33.70 | 53.01 | 37.19 | 47.82 | Table 8, p. 2267 |
| Worst month (%) | EW | 32.35 | 25.04 | 22.34 | 27.18 | Table 8, p. 2267 |
| Turnover (%) | EW | 142.78 | 279.59 | 134.24 | 263.21 | Table 8, p. 2267 |
| Turnover, each side scaled to 0.5 (%) | EW | 142.78 | 140.75 | 134.24 | 132.51 | Table 8, p. 2267 (GKX-comparable scaling) |
| FF5+Mom alpha (monthly %) | EW | 1.32 | 3.39 | 1.87 | 3.93 | Table 8, p. 2267 |
| FF5+Mom alpha t | EW | 4.77 | 10.16 | 8.19 | 10.63 | Table 8, p. 2267 |
| FF5+Mom R2 (%) | EW | 20.89 | 32.09 | 11.19 | 23.11 | Table 8, p. 2267 |
| Information ratio | EW | 0.93 | 2.86 | 1.60 | 3.09 | Table 8, p. 2267 |
| H-L Pred (monthly %) | EW, >= NYSE p20 stocks | 1.70 | 3.97 | 1.57 | 3.77 | IA Table A.10, p. 26 (*) |
| H-L Avg (monthly %) | EW, >= NYSE p20 stocks | 1.27 | 1.62 | 1.58 | 1.07 | IA Table A.10, p. 26 (*) |
| H-L SD (monthly %) | EW, >= NYSE p20 stocks | 4.90 | 5.30 | 3.86 | 5.17 | IA Table A.10, p. 26 (*) |
| H-L Sharpe (annual) | EW, >= NYSE p20 stocks | 0.90 | 1.06 | 1.42 | 0.71 | IA Table A.10, p. 26 (*) |
| DM GBRT+H vs ENet+H (positive = GBRT better) | all |  |  | 1.40 | 0.87 | Table 3, p. 2253 (ENet+H row, GBRT+H column) |
| H-L Avg (monthly %), one-month skip | EW, all stocks |  | 1.85 |  | 1.89 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Sharpe (annual), one-month skip | EW, all stocks |  | 1.60 |  | 1.72 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Avg (monthly %), one-month skip | VW, all stocks |  | 0.94 |  | 0.71 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Sharpe (annual), one-month skip | VW, all stocks |  | 0.61 |  | 0.47 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Avg (monthly %), no skip (same months) | EW, >= NYSE p20 stocks |  | 1.64 |  | 1.07 | ours: no skip, the skip rows' months (Feb 1987-Dec 2016); GKX's IA Table A.10 is in the full-period rows above |
| H-L Avg (monthly %), one-month skip | EW, >= NYSE p20 stocks |  | 0.99 |  | 0.70 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Sharpe (annual), no skip (same months) | EW, >= NYSE p20 stocks |  | 1.07 |  | 0.72 | ours: no skip, the skip rows' months (Feb 1987-Dec 2016); GKX's IA Table A.10 is in the full-period rows above |
| H-L Sharpe (annual), one-month skip | EW, >= NYSE p20 stocks |  | 0.70 |  | 0.50 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Avg (monthly %), no skip (same months) | VW, >= NYSE p20 stocks |  | 1.37 |  | 0.81 | ours: no skip, the skip rows' months (Feb 1987-Dec 2016); GKX's IA Table A.10 is in the full-period rows above |
| H-L Avg (monthly %), one-month skip | VW, >= NYSE p20 stocks |  | 0.72 |  | 0.42 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Sharpe (annual), no skip (same months) | VW, >= NYSE p20 stocks |  | 0.90 |  | 0.61 | ours: no skip, the skip rows' months (Feb 1987-Dec 2016); GKX's IA Table A.10 is in the full-period rows above |
| H-L Sharpe (annual), one-month skip | VW, >= NYSE p20 stocks |  | 0.47 |  | 0.32 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| r2_cs (ours, %) | all |  | 0.34 |  |  | not reported by GKX |
| r2_cs (ours, %) | all |  |  |  | 0.38 | not reported by GKX |

(*) IA Table A.10 excludes stocks below the 20th percentile of NYSE size. Its title says "Equally Weighted, Excluding Microcaps" but its note says "All portfolios are value weighted". The main text (p. 2265) says it "reports equal-weight portfolio results", so it is read as equal-weighted.

Fig. 3, p. 2251: ENet+H typically < 5 features in the first 10 test years, 20-40 after 2000 (p. 2250); GBRT+H about 30, rising to 50
