# Replication of Gu, Kelly & Xiu (2020): differences from their design

Status: **final (2026-12-22, after the run).** The design rows were pre-committed (commit 37c2c7d) before any run on
the full data and are unchanged; this version adds the realised numbers (marked "realised") and the last section.
Results: `gkx_comparison.md`; report `data/reports/run_gkx.md` (not committed).

Sources: GKX (2020), *Review of Financial Studies* 33(5), pages cited as "p."; their Internet Appendix (author's website
version) cited as "IA". Scripts: `src/16_gkx_panel.py`, `src/17_gkx_train.py`, `src/18_gkx_evaluate.py`.

| Area | GKX (2020) | This replication | Why / effect |
|---|---|---|---|
| Data source | CRSP + 94 characteristics built with Green et al. (2017)'s SAS code | JKP Global Factor Data (WRDS), US, CRSP-sourced rows; CRSP delisting returns with JKP's double count removed (`01_clean.py`); suspect-return rule of `03_panel.py` | Our data; their characteristic set is not available to us |
| Sample period | March 1957 – December 2016 (p. 2248) | Return months February 1960 – December 2016 (first JKP US month: January 1960) | Our data start in 1960 |
| Split | Training 1957–1974 (18 y), validation 1975–1986 (12 y), test 1987–2016 (30 y); annual refits, training expanding, validation 12 years rolling (p. 2249; IA App. D) | Same calendar for validation and test; training starts February 1960, so every training window is 35 months shorter (179 months at the first fit instead of about 214) | Data start; validation and test identical |
| Early years | NYSE/AMEX (+ NASDAQ from 1973) | Same exchanges; only about 1,100–1,600 stocks a month in 1960–1962 and many missing characteristics (47% in 1960, top 1,000) | Thin early training data |
| Universe | All CRSP stocks on NYSE/AMEX/NASDAQ, including share codes beyond 10/11, prices below $5 and financials; > 6,200 stocks a month on average (fn. 28) | JKP common stocks (share codes 10–12), main exchange, primary security, CRSP-sourced, `me` not missing (prices below $5 and financials included). Realised: 1,072–7,998 stocks a month; mean 5,806 in the test period 1987–2016 (GKX: > 6,200 on average over 1957–2016) | JKP's screens; fewer non-common securities |
| Top / bottom 1,000 | 1,000 largest / smallest by market equity each month, evaluated with the all-stock model (p. 2252) | Same (top 1,000 = our main universe) | — |
| Characteristics | 94 (61 annual, 13 quarterly, 20 monthly), Green et al. (2017) definitions | JKP's 153 characteristics (`src/characteristics_153.txt`) | Our data |
| Publication lags | Monthly ≤ 1 month, quarterly ≥ 4 months, annual ≥ 6 months (fn. 30) | JKP's own conventions (to be confirmed and cited from JKP's documentation in the final version) | Built into JKP's data |
| Transformation | Monthly cross-sectional rank mapped to [−1, 1] for all characteristics (fn. 29) | Same for 147 characteristics. **Tie fix (approved):** `ni_inc8q` (0–8) and `f_score` (0–9), the only characteristics with at most 20 distinct values in every month, are scaled by their theoretical range ((x−4)/4, (x−4.5)/4.5), the same number every month. **Zero-mass fix (approved 2026-12-21):** `div12m_me`, `lti_gr1a`, `sti_gr1a`, `eqpo_me` (value 0 holds ≥ 20% of non-missing values in the median month): 0 → 0 every month, positives ranked to (0, 1], negatives ranked by magnitude to [−1, 0) | Under monthly ranks a tied value gets a rank that differs by month and can identify the month (CLAUDE.md, 2026-11-16) |
| Missing values | Cross-sectional median of each characteristic each month (fn. 30) | **Exactly 0** for the 151 ranked and zero-mass characteristics (approved 2026-12-22); for `ni_inc8q` and `f_score`, that month's lower median of the scaled values (an attainable value) | The monthly median in rank space is close to but not exactly 0 and changes each month; giving it to every missing row would recreate a month label |
| Industry | 74 SIC2 dummies | SIC2 dummies from JKP's `sic` (all SIC2 codes in our data, a fixed list); missing SIC → all dummies 0. Realised: 88 SIC2 codes; `sic` missing on 2.75% of rows | Closest available |
| Macro interactions | 8 Welch–Goyal variables (dp, ep, bm, ntis, tbl, tms, dfy, svar) × (characteristics + constant): 920 covariates (eq. 21) | **Not included** | 3.26M rows × ~1,460 columns ≈ 19 GB in float32 exceeds this machine's 15 GB RAM; it would also need an external download and ~9× the run time |
| Target | Raw monthly excess return | Same (`ret_exc_lead1m`, no demeaning) | — |
| ENet+H objective | (1/NT)ΣH(r; ξ) + λ(1−ρ)‖θ‖₁ + ½λρ‖θ‖², H = x² inside ξ (eqs. 6, 8); ρ = 0.5, λ ∈ (10⁻⁴, 10⁻¹), ξ = "99.9% quantile" (IA Table A.5) | Same objective and ρ; λ on 31 log-spaced points 10⁻¹ … 10⁻⁴ on GKX's scale; ξ = 99.9% quantile of \|excess return\| over the fit's training rows; unpenalised intercept; returns in decimals. Realised: ξ from 0.81 (build 1986) to 1.49 (2015), i.e. 81–149% a month, so the loss is squared for 99.9% of rows; λ at the lower grid edge 10⁻⁴ in 10 of 30 builds | The paper does not give the number of λ points, what ξ is a quantile of, or the intercept |
| ENet+H solver | Accelerated proximal gradient (IA Alg. 1) | Majorize–minimize: Huber majorised by weighted squares, each step solved by coordinate descent on the weighted Gram matrix (scikit-learn `enet_path`, α = λ/2, l1_ratio = 1 − ρ = 0.5); checked against a direct APG on GKX's objective (10⁻⁶) | Same objective, faster on 2.5M rows |
| GBRT+H | Own boosting (IA Alg. 4: start at 0, CART trees on the negative gradient, shrinkage ν); depth 1–2, trees 1–1000, ν ∈ {0.01, 0.1}, Huber ξ = 99.9% quantile (Table A.5) | LightGBM, objective `huber` (alpha = ξ), `max_depth` L, `num_leaves` 2^L, `boost_from_average` false, no bagging / feature sampling / regularisation, min leaf size 1, deterministic, 8 threads; histogram splits (255 bins) instead of exact splits; the number of trees is the best validation iteration in 1–1000 (all 1000 grown, no patience) | Implementation; histogram binning is an approximation |
| Tuning | Re-tuned every year on the rolling 12-year validation window; parameters estimated on training data only (§1.1, p. 2232; Fig. 3; p. 2269) | Same: re-tuned every build; the final model is the training-only fit with the chosen settings | — |
| Validation criterion | "objective function based on forecast errors from the validation sample" (§1.1); selection by validation predictive R² (p. 2269) | Validation MSE = GKX's R² without demeaning on the validation rows | Interpretation |
| Our protocol rules | — | Not applied: near-constant rule, edge rules, demeaned target and predictions (they are ours, not GKX's). Distinct predictions per month are reported | Replicate GKX as they did it |
| Main R² | Pooled R²oos without demeaning (eq. 19) | Same as the replication's headline; our cross-sectional R² (r2_cs) reported next to it | — |
| Portfolios | Monthly decile sorts on the forecast; value-weighted (Table 7), equal-weighted (IA Table A.9); H–L = decile 10 − decile 1 | Same; breakpoints from all eligible stocks, uncapped `me` value weights; stocks delisting during month t (known at t) excluded and missing returns counted as 0 (as in our `04_portfolios.py`); ties broken by 04's seeded key. Also deciles within the top 1,000 (ours, no GKX counterpart) | Our conventions where GKX are silent |
| Other measures | Drawdowns, turnover (p. 2268), FF5+Mom alpha (Table 8), Diebold–Mariano (Table 3), R²-reduction variable importance (§1.9) | Drawdowns, turnover (GKX's formula), FF5+Mom alpha (NW 6 lags), DM test; variable importance as LightGBM gain shares and ENet coefficients (GKX's R²-reduction importance not computed) | Run time |
| Models | 13 models (OLS, OLS-3, PLS, PCR, ENet, GLM, RF, GBRT, NN1–NN5) | ENet+H and GBRT+H only | Task scope |

## Realised in the run (not design choices)
- Universe rule: the December 2015 probe took 99 s (ENet+H) and 411 s (GBRT+H); projected total 2.4 h (upper bound
  4.25 h) ≤ 24 h, so both models were fitted on all stocks. Actual: ENet+H 33 min, GBRT+H 2 h 05 min, evaluation 23 s.
  Peak memory 5.6 GB (after a first probe ran out of memory and the loading code was changed, bit-identical results).
- Suspect-return rule (03's) on all stocks: 453 targets set to missing (248 in return months up to 1986, 160 in
  1987–2016, 45 later); in the top 1,000 it censors 3.
- GBRT+H build December 1986 (test year 1987): every grid point's best validation iteration was the first tree (no
  "0 trees" option in GKX's grid, 1–1,000), so the chosen fit is one depth-1 stump that splits `eqnpo_me`'s missing
  group from the rest: 2 distinct predictions a month, validation R² −0.01%. This trips the pre-committed
  "fewer than 50 distinct predictions" trigger; reported, not worked around.
- Turnover: our H–L weights are +1 long and −1 short (gross exposure 2). GKX's levels (134–152%) are close to half of
  ours (259–307%), which suggests they normalise gross exposure to 1; not changed, as GKX do not state it.
