# Replication of Gu, Kelly & Xiu (2020): ours next to theirs

Test period 1987-2016; fitted on all stocks. Percent unless marked. Sources: GKX (2020) RFS 33(5) and its Internet Appendix (IA). Differences in design: `gkx_differences.md`.

| measure | sample | gkx_enet_h | ours_enet_h | gkx_gbrt_h | ours_gbrt_h | source |
|---|---|---|---|---|---|---|
| R2oos | all | 0.11 | 0.43 | 0.34 | 0.48 | Table 1, p. 2250 |
| R2oos | top1000 | 0.25 | 0.09 | 0.52 | 0.07 | Table 1, p. 2250 |
| R2oos | bottom1000 | 0.20 | 0.51 | 0.32 | 0.89 | Table 1, p. 2250 |
| H-L Pred (monthly %) | VW | 1.70 | 4.12 | 1.56 | 4.42 | Table 7, p. 2266 |
| H-L Avg (monthly %) | VW | 0.60 | 1.72 | 0.99 | 1.12 | Table 7, p. 2266 |
| H-L SD (monthly %) | VW | 5.37 | 5.37 | 4.22 | 5.54 | Table 7, p. 2266 |
| H-L Sharpe (annual) | VW | 0.39 | 1.11 | 0.81 | 0.70 | Table 7, p. 2266 |
| H-L Pred (monthly %) | EW | 1.76 | 4.42 | 1.68 | 5.33 | IA Table A.9, p. 25 |
| H-L Avg (monthly %) | EW | 2.11 | 3.85 | 2.14 | 3.93 | IA Table A.9, p. 25 |
| H-L SD (monthly %) | EW | 5.50 | 4.93 | 4.28 | 4.94 | IA Table A.9, p. 25 |
| H-L Sharpe (annual) | EW | 1.33 | 2.71 | 1.73 | 2.76 | IA Table A.9, p. 25 |
| Max drawdown (%) | VW | 60.71 | 60.13 | 48.75 | 79.34 | Table 8, p. 2267 |
| Worst month (%) | VW | 27.40 | 29.01 | 21.83 | 19.56 | Table 8, p. 2267 |
| Turnover (%) | VW | 151.59 | 308.11 | 143.53 | 289.30 | Table 8, p. 2267 |
| Turnover, each side scaled to 0.5 (%) | VW | 151.59 | 154.48 | 143.53 | 144.73 | Table 8, p. 2267 (GKX-comparable scaling) |
| FF5+Mom alpha (monthly %) | VW | -0.23 | 1.16 | 0.66 | 0.68 | Table 8, p. 2267 |
| FF5+Mom alpha t | VW | -0.89 | 4.07 | 3.11 | 2.69 | Table 8, p. 2267 |
| FF5+Mom R2 (%) | VW | 28.04 | 42.58 | 20.68 | 39.06 | Table 8, p. 2267 |
| Information ratio | VW | -0.17 | 0.98 | 0.61 | 0.54 | Table 8, p. 2267 |
| Max drawdown (%) | EW | 33.70 | 52.74 | 37.19 | 53.35 | Table 8, p. 2267 |
| Worst month (%) | EW | 32.35 | 25.04 | 22.34 | 28.68 | Table 8, p. 2267 |
| Turnover (%) | EW | 142.78 | 279.90 | 134.24 | 264.30 | Table 8, p. 2267 |
| Turnover, each side scaled to 0.5 (%) | EW | 142.78 | 140.91 | 134.24 | 133.04 | Table 8, p. 2267 (GKX-comparable scaling) |
| FF5+Mom alpha (monthly %) | EW | 1.32 | 3.41 | 1.87 | 3.84 | Table 8, p. 2267 |
| FF5+Mom alpha t | EW | 4.77 | 10.30 | 8.19 | 10.51 | Table 8, p. 2267 |
| FF5+Mom R2 (%) | EW | 20.89 | 32.40 | 11.19 | 26.24 | Table 8, p. 2267 |
| Information ratio | EW | 0.93 | 2.89 | 1.60 | 3.11 | Table 8, p. 2267 |
| H-L Pred (monthly %) | EW, >= NYSE p20 stocks | 1.70 | 3.95 | 1.57 | 3.62 | IA Table A.10, p. 26 (*) |
| H-L Avg (monthly %) | EW, >= NYSE p20 stocks | 1.27 | 1.63 | 1.58 | 0.97 | IA Table A.10, p. 26 (*) |
| H-L SD (monthly %) | EW, >= NYSE p20 stocks | 4.90 | 5.29 | 3.86 | 5.31 | IA Table A.10, p. 26 (*) |
| H-L Sharpe (annual) | EW, >= NYSE p20 stocks | 0.90 | 1.07 | 1.42 | 0.63 | IA Table A.10, p. 26 (*) |
| DM GBRT+H vs ENet+H (positive = GBRT better) | all |  |  | 1.40 | 0.79 | Table 3, p. 2253 (ENet+H row, GBRT+H column) |
| H-L Avg (monthly %), one-month skip | EW, all stocks |  | 1.87 |  | 1.89 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Sharpe (annual), one-month skip | EW, all stocks |  | 1.61 |  | 1.65 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Avg (monthly %), one-month skip | VW, all stocks |  | 0.97 |  | 0.73 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Sharpe (annual), one-month skip | VW, all stocks |  | 0.62 |  | 0.47 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Avg (monthly %), no skip (same months) | EW, >= NYSE p20 stocks |  | 1.65 |  | 0.98 | ours: no skip, the skip rows' months (Feb 1987-Dec 2016); GKX's IA Table A.10 is in the full-period rows above |
| H-L Avg (monthly %), one-month skip | EW, >= NYSE p20 stocks |  | 0.99 |  | 0.70 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Sharpe (annual), no skip (same months) | EW, >= NYSE p20 stocks |  | 1.08 |  | 0.64 | ours: no skip, the skip rows' months (Feb 1987-Dec 2016); GKX's IA Table A.10 is in the full-period rows above |
| H-L Sharpe (annual), one-month skip | EW, >= NYSE p20 stocks |  | 0.70 |  | 0.48 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Avg (monthly %), no skip (same months) | VW, >= NYSE p20 stocks |  | 1.41 |  | 0.83 | ours: no skip, the skip rows' months (Feb 1987-Dec 2016); GKX's IA Table A.10 is in the full-period rows above |
| H-L Avg (monthly %), one-month skip | VW, >= NYSE p20 stocks |  | 0.70 |  | 0.44 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| H-L Sharpe (annual), no skip (same months) | VW, >= NYSE p20 stocks |  | 0.93 |  | 0.60 | ours: no skip, the skip rows' months (Feb 1987-Dec 2016); GKX's IA Table A.10 is in the full-period rows above |
| H-L Sharpe (annual), one-month skip | VW, >= NYSE p20 stocks |  | 0.46 |  | 0.32 | ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip |
| r2_cs (ours, %) | all |  | 0.34 |  |  | not reported by GKX |
| r2_cs (ours, %) | all |  |  |  | 0.38 | not reported by GKX |

(*) IA Table A.10 excludes stocks below the 20th percentile of NYSE size. Its title says "Equally Weighted, Excluding Microcaps" but its note says "All portfolios are value weighted". The main text (p. 2265) says it "reports equal-weight portfolio results", so it is read as equal-weighted.

Fig. 3, p. 2251: ENet+H typically < 5 features in the first 10 test years, 20-40 after 2000 (p. 2250); GBRT+H about 30, rising to 50
