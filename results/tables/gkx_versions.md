# GKX replication: v1, the squared-error sensitivity, v2 and GKX side by side

v1 = first run (month label in the fill of missing `ni_inc8q` / `f_score`; validation squared error). sqval = the corrected fill with the validation squared error. **v2 = the main replication** (corrected fill, validation Huber loss). v1 → sqval is the effect of the fill, sqval → v2 that of the criterion. Test 1987–2016, all-stock models. Written by `src/20_gkx_versions.py`.

| measure | sample | model | v1 | sqval | **v2** | GKX | fill effect | criterion effect |
|---|---|---|---|---|---|---|---|---|
| R2oos, GKX (%) | all | enet_h | 0.43 | 0.43 | **0.43** | 0.11 | -0.00 | +0.00 |
| R2oos, GKX (%) | all | gbrt_h | 0.45 | 0.49 | **0.48** | 0.34 | +0.04 | -0.01 |
| R2, cross-sectional (%) | all | enet_h | 0.34 | 0.34 | **0.34** |  | +0.00 | +0.00 |
| R2, cross-sectional (%) | all | gbrt_h | 0.32 | 0.38 | **0.38** |  | +0.06 | -0.00 |
| R2oos, GKX (%) | top1000 | enet_h | 0.09 | 0.08 | **0.09** | 0.25 | -0.01 | +0.01 |
| R2oos, GKX (%) | top1000 | gbrt_h | -0.04 | 0.04 | **0.07** | 0.52 | +0.08 | +0.04 |
| R2, cross-sectional (%) | top1000 | enet_h | -0.42 | -0.41 | **-0.40** |  | +0.01 | +0.01 |
| R2, cross-sectional (%) | top1000 | gbrt_h | -0.59 | -0.47 | **-0.42** |  | +0.13 | +0.04 |
| R2oos, GKX (%) | bottom1000 | enet_h | 0.53 | 0.52 | **0.51** | 0.20 | -0.01 | -0.00 |
| R2oos, GKX (%) | bottom1000 | gbrt_h | 0.91 | 0.92 | **0.89** | 0.32 | +0.01 | -0.03 |
| R2, cross-sectional (%) | bottom1000 | enet_h | 0.31 | 0.31 | **0.31** |  | +0.00 | +0.00 |
| R2, cross-sectional (%) | bottom1000 | gbrt_h | 0.62 | 0.65 | **0.64** |  | +0.03 | -0.00 |
| H-L Avg (monthly %) | EW | enet_h | 3.83 | 3.84 | **3.85** | 2.11 | +0.00 | +0.02 |
| H-L Avg (monthly %) | EW | gbrt_h | 3.95 | 3.99 | **3.93** | 2.14 | +0.05 | -0.07 |
| H-L Sharpe (annual) | EW | enet_h | 2.68 | 2.69 | **2.71** | 1.33 | +0.01 | +0.02 |
| H-L Sharpe (annual) | EW | gbrt_h | 2.68 | 2.78 | **2.76** | 1.73 | +0.09 | -0.02 |
| FF5+Mom alpha (monthly %) | EW | enet_h | 3.39 | 3.39 | **3.41** | 1.32 | +0.01 | +0.02 |
| FF5+Mom alpha (monthly %) | EW | gbrt_h | 3.83 | 3.93 | **3.84** | 1.87 | +0.10 | -0.09 |
| FF5+Mom alpha t | EW | enet_h | 10.10 | 10.16 | **10.30** | 4.77 | +0.07 | +0.14 |
| FF5+Mom alpha t | EW | gbrt_h | 10.62 | 10.63 | **10.51** | 8.19 | +0.01 | -0.12 |
| Turnover, each side scaled to 0.5 (%) | EW | enet_h | 140.76 | 140.75 | **140.91** | 142.78 | -0.01 | +0.16 |
| Turnover, each side scaled to 0.5 (%) | EW | gbrt_h | 130.11 | 132.52 | **133.04** | 134.24 | +2.41 | +0.53 |
| H-L Sharpe, deciles within the top 1,000 | EW | enet_h | 0.82 | 0.81 | **0.81** |  | -0.02 | -0.00 |
| H-L Sharpe, deciles within the top 1,000 | EW | gbrt_h | 0.49 | 0.59 | **0.52** |  | +0.10 | -0.06 |
| H-L Sharpe, >= NYSE p20 (no microcaps) | EW | enet_h | 1.06 | 1.06 | **1.07** | 0.90 | +0.01 | +0.01 |
| H-L Sharpe, >= NYSE p20 (no microcaps) | EW | gbrt_h | 0.61 | 0.71 | **0.63** | 1.42 | +0.11 | -0.08 |
| H-L Sharpe, all, one-month skip | EW | enet_h | 1.58 | 1.60 | **1.61** |  | +0.02 | +0.02 |
| H-L Sharpe, all, one-month skip | EW | gbrt_h | 1.55 | 1.72 | **1.65** |  | +0.17 | -0.07 |
| H-L Sharpe, >= NYSE p20, one-month skip | EW | enet_h | 0.69 | 0.70 | **0.70** |  | +0.01 | -0.00 |
| H-L Sharpe, >= NYSE p20, one-month skip | EW | gbrt_h | 0.46 | 0.50 | **0.48** |  | +0.04 | -0.01 |
| H-L Avg (monthly %) | VW | enet_h | 1.73 | 1.70 | **1.72** | 0.60 | -0.03 | +0.02 |
| H-L Avg (monthly %) | VW | gbrt_h | 1.03 | 1.11 | **1.12** | 0.99 | +0.08 | +0.01 |
| H-L Sharpe (annual) | VW | enet_h | 1.13 | 1.09 | **1.11** | 0.39 | -0.04 | +0.02 |
| H-L Sharpe (annual) | VW | gbrt_h | 0.64 | 0.72 | **0.70** | 0.81 | +0.08 | -0.01 |
| FF5+Mom alpha (monthly %) | VW | enet_h | 1.17 | 1.12 | **1.16** | -0.23 | -0.04 | +0.04 |
| FF5+Mom alpha (monthly %) | VW | gbrt_h | 0.58 | 0.66 | **0.68** | 0.66 | +0.08 | +0.02 |
| FF5+Mom alpha t | VW | enet_h | 4.15 | 3.92 | **4.07** | -0.89 | -0.23 | +0.15 |
| FF5+Mom alpha t | VW | gbrt_h | 2.69 | 2.69 | **2.69** | 3.11 | -0.00 | +0.01 |
| Turnover, each side scaled to 0.5 (%) | VW | enet_h | 154.11 | 154.34 | **154.49** | 151.59 | +0.23 | +0.14 |
| Turnover, each side scaled to 0.5 (%) | VW | gbrt_h | 140.22 | 144.66 | **144.73** | 143.53 | +4.45 | +0.06 |
| H-L Sharpe, deciles within the top 1,000 | VW | enet_h | 0.85 | 0.81 | **0.81** |  | -0.04 | -0.01 |
| H-L Sharpe, deciles within the top 1,000 | VW | gbrt_h | 0.46 | 0.55 | **0.49** |  | +0.09 | -0.06 |
| H-L Sharpe, >= NYSE p20 (no microcaps) | VW | enet_h | 0.89 | 0.89 | **0.92** |  | -0.00 | +0.03 |
| H-L Sharpe, >= NYSE p20 (no microcaps) | VW | gbrt_h | 0.52 | 0.60 | **0.60** |  | +0.08 | -0.01 |
| H-L Sharpe, all, one-month skip | VW | enet_h | 0.59 | 0.61 | **0.62** |  | +0.02 | +0.02 |
| H-L Sharpe, all, one-month skip | VW | gbrt_h | 0.50 | 0.47 | **0.47** |  | -0.03 | +0.00 |
| H-L Sharpe, >= NYSE p20, one-month skip | VW | enet_h | 0.51 | 0.47 | **0.46** |  | -0.04 | -0.01 |
| H-L Sharpe, >= NYSE p20, one-month skip | VW | gbrt_h | 0.45 | 0.32 | **0.32** |  | -0.13 | +0.00 |
| Diebold-Mariano (positive = GBRT+H better) | all | gbrt vs enet | 0.22 | 0.87 | **0.79** | 1.40 | +0.65 | -0.09 |
| Diebold-Mariano (positive = GBRT+H better) | top1000 | gbrt vs enet | -0.79 | -0.28 | **-0.11** |  | +0.51 | +0.17 |
| Diebold-Mariano (positive = GBRT+H better) | bottom1000 | gbrt vs enet | 2.66 | 3.05 | **3.04** |  | +0.39 | -0.01 |

IA Table A.10 excludes stocks below the 20th percentile of NYSE size. Its title says "Equally Weighted, Excluding Microcaps" but its note says "All portfolios are value weighted". The main text (p. 2265) says it "reports equal-weight portfolio results", so it is read as equal-weighted.

Builds (of 30) with the same chosen settings (`gkx_versions_builds.csv`):

- enet_h: v1 and sqval 26; sqval and v2 20
- gbrt_h: v1 and sqval 1; sqval and v2 7
