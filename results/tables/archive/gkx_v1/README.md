# Archived: the first GKX replication run, v1 (22 December 2026)

Tables of the first replication of Gu, Kelly & Xiu (2020), ENet+H and GBRT+H (code 51a1520 to 0751098, `src/16`–`19`), as
they were written, errors included. Superseded by v2, the main replication, whose corrections were pre-committed on
26 December 2026 (commit 436a0d6, before any run under them), after an independent review of v1. They were made because of
the flaws below, not because of performance.

## What was wrong
In the design (both change the fits):
1. **A month label in the fill.** Missing `ni_inc8q` and `f_score` got that month's lower median of the scaled values. For
   `ni_inc8q` it took all nine values from −1 to +1 over the months (about 1.2 million rows with a target up to 2016), for
   `f_score` −1/9, 1/9 or 1/3. Rows filled with a number that changes by month tell a model which month it is. v2 fills
   exactly 0 in every month.
2. **The validation criterion.** λ, the tree settings and the number of trees were chosen by the validation squared error,
   citing GKX p. 2269. That page is about choosing between model types. GKX §1.1 (p. 2232) tunes on the objective function,
   which for the +H models is the Huber loss; v2 uses that.

In the tables (fits unaffected):
3. `gkx_comparison.{csv,md}`: GKX's ENet+H equal-weighted FF5+Mom alpha is 1.32% a month (Table 8), not 1.52%.
4. `gkx_month_label_summary.csv`: the count of watched characteristics in ENet+H's top 3 was computed on an empty series
   (it says 0), and `gkx_month_label_{builds,watch}.csv` rank ENet+H by raw, not standardised, coefficients. By standardised
   coefficient `div12m_me` is in the top 3 in 21 of 30 builds (`v1_enet_watch_standardised.csv`, computed on 26 December
   from v1's panel and coefficients).
5. `fill_gain_share` (`gkx_gbrt_h_importance.csv`, `gkx_month_label_*.csv`) counts every split at 0, so it is an upper bound
   on the missing groups' gain, not their gain; and it leaves out `ni_inc8q` and `f_score`.
6. `gkx_differences.md`: calls the December 1986 stump a split of `eqnpo_me`'s missing group (it separates below-median
   ranks from the rest; the missing rows go with the above-median ones); names scikit-learn's `enet_path` as the solver (it
   is our own coordinate descent); does not mention LightGBM's 200,000-row bin sampling.

## Files
All `gkx_*` tables of `results/tables/` as of commit 0751098, under their old names (`gkx_enet_h_lam1e-06_*`: the λ grid
extended to 10⁻⁶; `gkx_robust_*`: the robustness checks; `gkx_hl_skip.csv`: the one-month skip). v1 against v2:
`../../gkx_versions.md`. The predictions and models (PERMNOs) are kept uncommitted in
`results/predictions/archive/gkx_v1/` and `results/models/archive/gkx_v1/`; v1's panel in `data/gkx_panel_v1.parquet`.
