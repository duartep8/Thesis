# Thesis project

Master's thesis in Finance on machine-learning return models for US stocks:
how training choices and retraining affect forecasts and portfolio performance.

## How the models work
- Inputs: each stock's characteristics in month t (JKP's 153 characteristics).
- Target: the stock's excess return in month t+1 (`ret_exc_lead1m`).
- Use: each month, sort stocks by predicted return; long the top 10%, short the bottom 10%.

## Current plan (agreed with supervisor; details may change)
- Models: elastic net, boosted trees (LightGBM), small neural network (1–2 seeds; since 2026-12-19 a 10-seed
  ensemble, see the NN bullet).
- Part 1: for each model, a grid of window × training frequency.
  - Windows: rolling 5, 10 and 15 years of training + validation, plus expanding
    (from January 1975, the start of the data). Windows are defined by the month of
    the return predicted; a model built in December Y−1 uses returns up to December Y−1.
  - Frequency: trained once (fit on data up to the year before the test period,
    then kept unchanged) or retrained every year.
  - Returns start in January 1975 (the panel starts with the December 1974
    cross-section). The longest window (15 years) sets the first test year: 1990.
    Test period: return months 1990–2025.
  - Trained once, the 15-year and expanding windows are the same December 1989 fit;
    report them side by side, marked as identical.
  - All setups predict the same test period, so R² and Sharpe ratios are comparable.
  - Report the full grid; never pick a best window using test data.
- Training/validation split inside each window: validation = the last 30% of the
  window's months (baseline), 25% and 35% as variations, rounded to whole months.
  The model is fit on the training part only.
- Hyperparameters: Part 1, tuned separately for each window setup (at its first fit).
  Part 2, tuned once and then fixed.
- Target and predictions, all models (`05_train.py`; changed 2026-11-16, see below):
  - Every model is fit, tuned and early-stopped on `ret_exc_lead1m` minus that month's
    cross-sectional mean over universe rows with a target.
  - Predictions: the model's output minus its mean within each month (over all universe
    rows, known at t), plus c = the average raw return of the build's training rows (known at
    the December build date). The cross-sectional part is pure ranking; portfolios are
    unaffected by the monthly shift. The GKX R² (1 − Σ(y − f)²/Σy², raw y) is kept as a
    secondary measure; the main R² is cross-sectional (see Measures).
  - Validation R² is computed the same way (predictions demeaned within each validation
    month, plus c), and it ranks grid points and drives LightGBM's early stopping. Tuning by it
    is equivalent to tuning by the cross-sectional R²: within a validation month the demeaned
    target and predictions both sum to zero, so validation R² = 1 − ((1 − R²_cs)Σd² + K)/Σy²
    with K = Σ_m n_m(ȳ_m − c)² independent of the model (strictly increasing; checked by
    `07c_r2cs_tuning_check.py`, 2026-12-02: same settings, order and n_trees in all 24 setups).
  - Models cannot time the market by construction (unlike Gu, Kelly & Xiu's).
- Near-constant rule, all models, pre-committed 2026-11-16 before any run under it: a grid
  point qualifies only if its validation predictions take at least 50 distinct values in
  every validation month. The best qualifying point by validation R² is chosen. If none
  qualifies (in the final pass), the point with the most distinct predictions is taken
  (then by validation R²) and the setup is flagged `near_constant_rule_failed`. For LightGBM
  this comes before the tree-count edge rule, and again after its rerun. Not a rule but
  reported: distinct predictions per test month for every fit and setup.
- Protocol change, 2026-11-16, after the first LightGBM run (archived with a README in
  `results/tables/archive/lgbm_v1_raw_target/`): trained on the raw target, LightGBM used
  tied ranks of discrete characteristics (`ni_inc8q`, `f_score`), whose tied value differs by
  month, as a month label to fit monthly market returns (`ni_inc8q` 65–80% of gain;
  several 5y/10y fits with 1–13 trees and 3–5 distinct predictions per month). The change
  (demeaned target and predictions, near-constant rule, random tie-break) answers this
  mechanism in the training data, not test performance; it applies to all models, and the
  elastic net is refit under it.
- LightGBM (`05_train.py --model lgbm`): squared loss, learning rate 0.05, bagging 0.8
  every iteration, seed 42, deterministic, 8 threads. Grid num_leaves {7, 15, 31} ×
  min_child_samples {200, 1000}; at the first fit (December 1989) each point is fit on the
  training part with early stopping on the validation part (at most 1,000 trees, 50 rounds
  without improvement); the point with the highest validation R² wins, and its best
  iteration is n_trees (validation R² as defined above; near-constant rule first). Settings,
  n_trees included, are then fixed; refits use the training part only, with exactly n_trees trees.
  - Edge rule, pre-committed before any LightGBM result was seen (2026-11-16), applied
    once per setup at the December 1989 tuning: if the chosen point's n_trees is below 20,
    rerun the whole tuning grid at learning rate 0.01; if it reaches the 1,000 cap, rerun
    it at 0.1. The rerun's best point by validation R² is chosen. The trigger and the first
    pass are logged in `05_lgbm_tuning.csv` (`rule`, `first_pass`).
- Neural network (`05_train.py --model nn1|nn2|nn3`): GKX-style feed-forward net, sizes in
  `NeuralNet.SIZES` (nn1 32, nn2 32-16, nn3 32-16-8); each hidden layer Linear → BatchNorm → ReLU,
  linear output; MSE on the demeaned target + L1 on the weights; Adam, batches of ~10,000 rows,
  seed 42, PyTorch 2.14.1 CPU, deterministic, 8 threads. Grid: learning rate {0.001, 0.01} ×
  L1 {1e-5, 1e-4, 1e-3}; early stopping on the validation R² (patience 5, at most 100 epochs);
  near-constant rule first; best epoch = n_epochs; settings fixed after December 1989; refits on the
  training part with exactly n_steps optimiser steps (below; until 2026-12-18: exactly n_epochs).
  - Fixed number of optimiser steps (the author's decision, pre-committed 2026-12-18 before any run under it;
    independent review of d2b77b6): a fixed n_epochs does not fix training, because the steps per epoch grow with
    the training set (batches of ~10,000 rows), so an expanding-window refit in 2024 took about 3× the Adam steps of
    the December 1989 model; that mixed "more data" with "more optimisation" in yearly vs once and in Part 2.
    - The December 1989 tuning is unchanged (early stopping per epoch, edge rule, near-constant rule).
    - n_steps = best epoch × batches per epoch of the December 1989 training part (ceil(rows / 10,000)); it is saved
      in the settings next to n_epochs (kept as a record).
    - Every fit, December 1989 included, trains for exactly n_steps Adam steps, whatever the sample size: epochs
      are reshuffled as before (seeded) and split into ~10,000-row batches; the last epoch may be partial. The
      December 1989 fit is therefore unchanged (so are all trained-once results), mirroring LightGBM's fixed trees.
    - The main-size rule is unchanged (December 1989 validation R² of the reference setup); since tuning does
      not change, it must again choose nn2.
    - The full nn1/nn2/nn3 grid is rerun under it; the old results are archived in
      `results/tables/archive/nn_v1_fixed_epochs/` for comparison.
  - Decisions of 2026-12-02 (the author's), pre-committed before any full-panel NN run:
    - The output layer is initialised at zero (the network starts at the constant prediction).
      With default initialisation the initial prediction dispersion swamped the return scale,
      and early stopping ended low-learning-rate points after 1–2 epochs at very negative
      validation R² (`12_nn_timing.py`, `data/reports/run_2026-12-02.md`).
    - Edge rule, applied once per setup at the December 1989 tuning: if the chosen grid point's
      best epoch is 1, rerun the whole tuning grid once with every learning rate divided by 10
      ({0.0001, 0.001}); if it reaches the 100-epoch cap, rerun it once with every learning rate
      multiplied by 10 ({0.01, 0.1}). The rerun's best point by validation R² is chosen
      (near-constant rule first), as for LightGBM; no further rerun. The trigger and the first
      pass are logged in `05_<nn>_tuning.csv` (`rule`, `first_pass`).
    - Size: all three sizes (nn1, nn2, nn3) are run and reported, as Gu, Kelly & Xiu do. The main
      NN is the size with the highest validation R² at the December 1989 tuning of the reference
      setup (expanding, yearly, 30%; the chosen point after the edge rule), ties to the smaller
      network. Never chosen by test results. The supervisor may still override this.
  - Non-finite validation R² (2026-12-18, independent review; no result changes, none was ever NaN): an epoch with a
    NaN validation R² counts as worse than any finite one; a grid point with no finite value at any epoch is logged
    (`skipped` in `05_<nn>_tuning.csv`) and left out of the choice; if every point is skipped, 05 stops with an error.
  - NN ensembles (the author's decision, pre-committed 2026-12-19 in its own commit before any run under it; from the
    2026-12-18 seed check below):
    - Every NN setup's prediction is the average of the predictions of 10 members, seeds 42–51
      (`NeuralNet.N_MEMBERS`; member k uses seed SEED + k for its initial weights and its batch shuffles).
    - Each member is trained with the setup's tuned settings and the fixed n_steps of the December 1989 tuning. The
      tuning itself does not change (seed 42 only, as before). The members' outputs are averaged, then demeaned within
      the month plus c as for every model (the same as averaging the members' reported predictions).
    - Main-size rule, now applied to the ensemble: the size whose 10-member ensemble has the highest validation R² at
      the December 1989 fit of the reference setup (expanding, yearly, 30%; validation R² as in the tuning, from
      `05_<nn>_fits.csv`), ties to the smaller network. Never chosen by test results; the supervisor may override it.
    - Noise check: two disjoint 5-member ensembles (seeds 42–46 against 47–51, averaged from the saved members,
      nothing refit) per setup; report how much the tested Sharpe-ratio and mean-return differences move between
      them, and which ensemble results hold in both halves.
    - Rerun for the ensemble: 05, 06, 07, 09, 11, 13, 14 and 15. The single-seed results (seed 42, 2026-12-18) are
      archived in `results/tables/archive/nn_v2_single_seed/` with a README.
  - Seed 42 for the main results until 2026-12-19 (CLAUDE.md allows 1–2 seeds); since then the 10-member ensemble.
    The main size (nn2) is in Part 2 (11) and the main-effects tables (09) since 2026-12-18 (the author's decision);
    nn1 and nn3 go to the `*_nn_appendix.csv` tables. `06_evaluate.main_nn()` applies the size rule (override slot
    `MAIN_NN_OVERRIDE` for the supervisor).
  - Full grid run 2026-12-02 for nn1, nn2 and nn3 (fixed n_epochs; archived in
    `results/tables/archive/nn_v1_fixed_epochs/`; report `data/reports/run_2026-12-02b.md`). Edge rule fired in
    0/36 tunings, near-constant rule never failed. Main size under the rule: nn2 (reference validation R² 1.134% vs
    nn3 1.110%, nn1 1.108%).
  - Rerun 2026-12-18 under the fixed number of optimiser steps (report `data/reports/run_2026-12-18.md`): tuning,
    and so the main size (nn2), unchanged; once and rolling-window results bit-identical (their batch counts equal
    December 1989's); only expanding yearly results changed. The rising prediction dispersion of later expanding
    refits is gone for nn2/nn3, and their reference r2_cs is now positive.
  - NN seed check (`08_seed_check.py --model nn2`, seeds 42/43/44, settings fixed; 2026-12-18): seed noise is large,
    about 4–6 times LightGBM's. The median seed range of a tested Sharpe difference (gross: yearly vs once 0.30,
    shares 0.31, vs reference 0.41) is as large as the median difference; every Holm-significant nn2 result holds
    under one seed only; the reference gross Sharpe is 1.03/0.54/0.80. Single-seed NN setup differences are
    therefore not interpreted (the author to decide on more seeds or a seed ensemble).
  - Ensemble run 2026-12-19 (10 members; report `data/reports/run_2026-12-19.md`; single-seed tables archived in
    `results/tables/archive/nn_v2_single_seed/`): tuning unchanged; main size under the ensemble rule still nn2
    (ensemble reference validation R² 1.133% vs nn1 1.111%, nn3 1.096%). Reference gross/net Sharpe nn2 0.96/0.39
    (single seed 1.03/0.43), nn1 1.01/0.41, nn3 0.86/0.33; average over the 21 distinct setups up for every size,
    r2_cs positive in 16–19 of 24 setups. Noise check (`08_seed_check.py halves`, tables in
    `results/tables/robustness/<nn>_ensemble_halves/`): the median gap between the two 5-member halves in a tested
    nn2 Sharpe difference is 0.06 (yearly vs once), 0.10 (shares) and 0.17 (vs reference) gross, so the implied sd
    of a 10-member difference is about 0.05–0.10; single seeds 43 vs 44 differed 1.5–2.8 times as much (√5 ≈ 2.2
    expected). Holm-significant in the ensemble and in both halves with the same sign: only nn1's 5y-once-25% vs
    the reference (gross and net Sharpe, net mean); no nn2 or nn3 result. No yearly-vs-once difference is
    Holm-significant for any size; Part 2 C − A is not significant for any size or window.
- Part 2 (A vs C, value of retraining): for all three models, in the expanding,
  yearly-retrained setup, over return months 1991–2025. C = this December's refit on
  all data so far; A = last December's model, unchanged. No extra fits needed: each
  yearly model also predicts the year after its test year (saved with age = 1).
  - `11_part2.py` (2026-12-02; saved predictions only): each December b, A (age 1) and C (age 0)
    predict the 12 months of b+1 and trade monthly. Start portfolio (decided 2026-12-02, main
    design): both start from the retrained strategy's end-November portfolio (A's own running
    portfolio), so C pays the switch; C's chain then equals the main yearly strategy (checked
    month by month). Sensitivity: both start from cash. Run for expanding (main), 5y,
    10y and 15y, yearly, 30%. Per year: returns, gross/net Sharpe, turnover, costs, r2_cs, rank
    IC, A–C prediction correlation and side overlap; summary: mean C − A with Newey–West t
    (3 lags) on the yearly differences, and Ledoit–Wolf on the monthly returns.
- Measures: the Sharpe ratio of the decile long–short portfolio (main); alphas against
  Fama–French 5 (+ momentum); and the cross-sectional R² as the main R² (changed 2026-12-02):
  1 − Σ(d − p)²/Σd², with the return d and the prediction p both demeaned within each month
  over the rows with a target, so c plays no role (`r2_cs` in `05_train.py`). The out-of-sample
  R² of Gu, Kelly & Xiu (no demeaning, `oos_r2`; `r2_gkx` in later tables) is the complementary R²;
  it also rewards c, the average return, and is about 0.4 points higher (`r2_cs_vs_gkx.csv`).
  - Conventional R² throughout (supervisor-approved, 2026-12-22; recomputed from saved predictions, nothing refit):
    the GKX R² stands next to r2_cs in every main table: 05 summaries (`oos_r2`), 09 (main effects, interaction,
    model comparisons, setups), 11 Part 2 (`r2_gkx_{A,C}` per year, `r2_gkx` C − A in the summary), 13 strategy
    tables (CSV, LaTeX columns CS/GKX, workbook), the NN halves check (`robustness/<nn>_ensemble_halves/setups.csv`),
    `notes_comparison.md` and the GKX replication. r2_cs remains the main R².
- Evaluation (`06_evaluate.py`, any model; reads saved outputs, never refits):
  - Window, frequency and validation share are all part of the comparison: report
    every combination equally; never pick a best setup on test years; don't change
    model settings based on these results.
  - Sharpe ratio tests: Ledoit & Wolf (2008), studentized circular block bootstrap
    (block 5, 5,000 draws, seed 42) as the main p-value, HAC (prewhitened QS) alongside,
    Holm within each group. Groups: yearly vs once (each window × share); the three
    shares against each other (each window × frequency); each setup against the
    reference expanding, yearly, 30% (fixed in advance as the main design); adjacent windows
    (5y–10y, 10y–15y, 15y–expanding, each frequency × share; added 2026-12-19, the author's decision,
    for all models; rows appended, so the other groups' rows and p-values are unchanged).
    15y-once and expanding-once are the same fit, so a test that repeats another under the
    other name (shares of once, and once vs the reference) is listed but counts once in its
    Holm family and shares that test's adjusted p-value (`duplicate` column).
  - Alphas: FF5 + momentum, Newey–West 6 lags; gross and net.
  - Trading costs: cost = Σ |trade| × bidaskhl_21d / 2, the first month pays for the
    initial purchase. No intraday spreads, so bidaskhl_21d stays; it overstates large
    stocks' spreads (Chen & Velikov: 25–50 bp too high after 2003), so every net result
    is labelled an upper bound on costs. Break-evens: the cost multiple at which the net
    Sharpe ratio is zero, and at which yearly and once have equal net Sharpe ratios.
    Price impact comes later (add it to `COST_COMPONENTS`); no short-selling fees yet.
  - Fixed-cost robustness (`10_fixed_costs.py`, a separate table; main tables unchanged): net
    Sharpe and net FF5+Mom alpha at fixed one-way costs of 10, 25 and 50 bp per unit traded (06's
    trades; delisting closures free), next to the spread-based results, the spread break-even
    multiple, the fixed-cost break-even in bp and the implied average half-spread.
  - Main effects and model comparison (`09_main_effects.py`, reads 05/06 outputs): the average
    paired change of one choice with the others fixed (15y-once = expanding-once counted as one
    fit), the yearly − once difference per window, and model comparisons for each pair of enet, lgbm and
    the main NN (reference setup with its Ledoit–Wolf test, wins setup by setup, averages over the 21
    distinct setups); NN appendix tables with `--tag _nn_appendix`. No best setup is reported. No
    marginal-means table (removed 2026-12-18: with 15y-once counted once, level means average over
    different windows and do not match the paired effects).
  - Strategy tables (`13_strategy_tables.py`, 2026-12-18; reads 06 outputs): per model, 24 rows (15y-once =
    expanding-once marked), gross and net annualised mean (×12), volatility (×√12), Sharpe, gross FF5+Mom alpha
    (×12) with NW(6) t and p, the break-even cost multiple (06) and turnover (buys + sells, both sides). CSV and booktabs
    LaTeX per model (`13_<model>_strategies`), and `13_strategies.xlsx` (a sheet per model, main first, the other NN
    sizes as appendix, a net-alpha appendix sheet, Notes) for the supervisor.
  - Alpha presentation (the author's decision, 2026-12-19): main tables show the gross alpha; net alphas go to
    appendix tables (`13_<model>_net_alpha.{csv,tex}`, with the mean cost). The FF5 + momentum factors are gross of
    trading costs, so a net alpha compares a cost-paying strategy with costless factors and is biased downward (about
    the gross alpha minus the mean cost); net performance is judged by the net Sharpe ratio and the break-even cost.
    The tables carry this note.
  - Mean-return tests (`14_mean_tests.py`, 2026-12-18; reads 06 outputs), gross and net per model: joint Wald
    test that the 21 distinct strategies' means are equal (NW(6) covariance). Main p-value since 2026-12-19 (the
    author's decision): the studentized circular block bootstrap as 06's (block 5, 5,000 draws, seed 42); the χ²(20)
    p is secondary, as it over-rejects with 20 highly correlated series (independent review, 2026-12-21: χ² rejected
    25–27% at a nominal 5%, the bootstrap 2.5%; see Caveats);
    pairwise NW(6) t on the monthly difference, Holm within each family (06's four Sharpe families; adjacent
    windows is also a Sharpe family in 06 since 2026-12-19); all 210 pairs with Holm as an appendix table.
  - Factor-adjusted differences (`15_alpha_diff_tests.py`, 2026-12-18): for 14's pairs, each monthly difference
    regressed on FF5+Mom (NW(6)): alpha of the difference with t, p and Holm per family, the six loadings, R²; joint
    NW Wald test that the 21 strategies' alphas are equal (alpha influence functions). Main p-value (2026-12-19): a
    matching block bootstrap (same draws as 14; returns and factors resampled together, the 21 regressions rerun on
    each draw, studentized by the draw's own influence functions); χ²(20) secondary. With no factors it reproduces
    14's bootstrap p (self-check).
  - Scripts 07c, 09, 10 and 11 replace only the rows of the models (and 11: windows) they are run for
    (`06_evaluate.merge_rows`); with `--replace` (2026-12-21) they rewrite their tables from scratch, so no rows of a
    model that is no longer run (e.g. a former main NN size) remain. Pair tables are sorted by model_a, then model_b.
    08 compare stops if the seed-42 control is missing, empty or partial. 08 fit and compare refuse NN seeds other
    than 42 (2026-12-21): a NN fit with seed N is the ensemble of seeds N..N+9, which overlaps the main 42–51, so the
    comparison would understate the noise; the NN noise check is the halves comparison (`08_seed_check.py halves`).
  - Validation-share diagnostic: `05_train.py --cross-fit` refits each share's
    training part with each other share's settings (diagnostic only, no reported setup
    changes), to separate the training-data effect from the tuning effect.

## Status of results
- Results include CRSP delisting returns, with the double count in our JKP vintage removed
  by CRSP's `MthDelFlg` (see "Delisting returns" under Data decisions). No provisional label
  is set; `04_portfolios.RESULT_STATUS` adds one to every 05/06 table (a `status` column)
  if an input becomes provisional again.
- `06_evaluate.py` reports every setup under three treatments of the remaining held missing returns:
  0 (baseline), −30% for all, and −30% for distressed stocks only (Sharpe ratios, alphas,
  yearly-vs-once tests; `06_<model>_missing_sensitivity.csv`).
- LightGBM bagging-seed check (`08_seed_check.py`, seeds 42/43/44; decided 2026-12-02, from the
  2 December run): the validation-share differences are within seed noise (median |ΔSharpe| 0.068
  vs a median seed range of 0.070 gross; signs flip in 5/21 gross and 13/21 net pairs), so they
  are not interpreted. The expanding-30% yearly-vs-once net result is not robust across seeds:
  same sign under every seed (+0.30/+0.28/+0.25), but p_holm 0.041/0.031/0.084, so it is not
  significant under seed 44 and is reported with that caveat. The yearly-vs-once and
  vs-reference differences otherwise are 4–7 times the seed range and never flip sign.

## Caveats for the thesis (independent review of d2b77b6..45e39ff, 2026-12-21; no reported number changed)
- The joint bootstrap Wald tests (14, 15) are conservative: in the reviewer's simulation the bootstrap rejected 2.5%
  at a nominal 5% (χ²: 25–27%), so a non-rejection is weak evidence of equal means or alphas. The earlier "5% vs
  20%" size claim rested on only 40 simulated samples and is withdrawn.
- The adjacent-windows family in 06's Sharpe-ratio tests (2026-12-19) was added after results were seen (post hoc);
  present it as such (14 and 15 had it from the start, 2026-12-18).
- The halves noise check of the NN ensembles measures only initialisation and batch-shuffle noise at fixed tuned
  settings, not tuning noise (the tuning used seed 42 alone); half A (seeds 42–46) contains the tuned seed 42.
- The NN main-size margin is small: ensemble validation R² 1.133% for nn2, 1.111% for nn1 and 1.096% for nn3 at the
  December 1989 reference fit.

## GKX replication (pre-committed 2026-12-22, supervisor-approved; corrected (v2) 2026-12-26, see "Corrections" below; branch `gkx-replication`, merged into main 2026-12-28 after two reviews)
- Aim: replicate Gu, Kelly & Xiu (2020) ENet+H and GBRT+H on our data as closely as possible (paper
  `literature/GKX2020.pdf`, Internet Appendix `literature/GKX2020_IA.pdf`, both gitignored). Scripts `16_gkx_panel.py`,
  `17_gkx_train.py`, `18_gkx_evaluate.py`; differences from GKX in `results/tables/gkx_differences.md`. Separate from
  Parts 1–2: the main panel, protocol rules and results are unchanged.
- Panel (`16_gkx_panel.py` → `data/gkx_panel.parquet`): all stocks in `clean.parquet` from January 1960 (first return
  month February 1960); 03's suspect-return rule; flags `top1000` / `bottom1000` (by `me`, ties by id; `top1000` must
  equal `panel.parquet`'s universe); SIC2 dummies from JKP's `sic` (raw download), missing SIC → all 0.
- Characteristics (each month's cross-section only):
  - Discrete rule: at most 20 distinct values in every month → scaled by the theoretical range, the same number every
    month: `ni_inc8q` (x − 4)/4, `f_score` (x − 4.5)/4.5. Missing → exactly 0 on the scaled range, the same in every
    month (v2; v1 used that month's lower median of the scaled values).
  - Zero-mass rule: value 0 holds ≥ 20% of non-missing values in the median month → 0 ↦ 0, positives ranked to (0, 1]
    (r/n₊), negatives ranked by magnitude to [−1, 0) (−r/n₋): `div12m_me`, `lti_gr1a`, `sti_gr1a`, `eqpo_me`.
  - All others: GKX's rank 2(r − 1)/(n − 1) − 1 (average ranks).
  - Missing values of ranked and zero-mass characteristics → exactly 0 (approved 2026-12-22): GKX's monthly median in
    rank space is close to, not exactly, 0 and differs by month, so it would give every missing row a month label (a
    large group in early years). A difference from GKX.
  - 16 recomputes both rules and stops unless they select exactly these lists.
- Split (GKX p. 2249, IA App. D): builds in December b = 1986 … 2015, each predicting return months of b + 1 (test
  1987–2016). Training: February 1960 to December b − 12 (expanding); validation: the 12 years January b − 11 to
  December b (rolling). Re-tuned at every build on its validation window; the final model is the training-only fit
  with the chosen settings (§1.1, p. 2232). Selection by the validation Huber loss (v2; v1 used the validation MSE).
  Target: raw `ret_exc_lead1m`, no demeaning. Our near-constant and edge rules are not applied (not GKX's).
- Huber ξ: the 99.9% quantile of |excess return| over the build's training rows (IA Table A.5).
- ENet+H: GKX's objective (1/n)ΣH(r; ξ) + λ(1 − ρ)‖θ‖₁ + ½λρ‖θ‖², ρ = 0.5, unpenalised intercept, returns in decimals;
  λ on 31 log-spaced points 10⁻¹ … 10⁻⁴ on GKX's scale (reported on it). Solver: majorize–minimize (Huber → weighted
  squares, coordinate descent on the weighted Gram matrix). Conversion to scikit-learn's (1/(2n))Σr² + α·l1‖θ‖₁ +
  ½α(1 − l1)‖θ‖²: α = λ/2, l1_ratio = 1 − ρ = 0.5 (checked in `17 --self-test`, with the objective against a direct APG
  (IA Alg. 1), KKT conditions and the analytic λ_max).
- GBRT+H: LightGBM `huber` (alpha = ξ), `max_depth` L ∈ {1, 2}, `num_leaves` 2^L, learning rate ∈ {0.01, 0.1},
  `boost_from_average` false (GKX start at 0), no bagging, feature sampling or regularisation, min leaf 1, 255-bin
  histograms, deterministic, 8 threads, seed 42; 1,000 trees grown per grid point, n_trees = the iteration in 1–1,000
  with the lowest validation Huber loss (no patience).
- No macro interactions (≈ 19 GB design matrix on 15 GB RAM); listed as a difference.
- Universe rule: a timing probe of the December 2015 build of both models projects the total run time; ≤ 24 h → fit on
  all stocks (report all, top 1,000 and bottom 1,000 from the all-stock model, as GKX), otherwise top 1,000 only.
- Measures (`18_gkx_evaluate.py`, test 1987–2016): GKX's pooled R² (headline here) and r2_cs, for all, top and bottom
  1,000; EW and VW (uncapped `me`) decile H–L portfolios on all stocks (Pred, Avg, SD, Sharpe; max drawdown, worst
  month, turnover, FF5 + momentum alpha), also deciles within the top 1,000; Diebold–Mariano GBRT+H vs ENet+H; ours next
  to GKX's numbers with table and page references.
- Month-label diagnostics, fixed before the run (reported, never worked around): per build the gain shares and ranks of
  `ni_inc8q`, `f_score`, the four zero-mass characteristics and the near-threshold `rd_sale`, `rd_me`, `inv_gr1a`,
  `rd5_at`; top features; n_trees, depth, learning rate; distinct predictions per test month; the between-month share of
  prediction variance; the GKX − cs R² gap; ENet nonzero characteristics against GKX Fig. 3; the missing-value group
  (missing share in training, gain share of splits separating the fill 0 from its neighbours, the correlation of a
  month's missing share with its mean prediction and with its market return). "The problem persists" if any of: one of
  the ten characteristics above in the top 3 by gain in ≥ 5 builds; fewer than 50 distinct predictions in any test month; a
  chosen fit with fewer than 20 trees and a between-month share above 50%; one characteristic's missing-group splits in
  the top 3 by gain in ≥ 5 builds.
- **Corrections, v2 (pre-committed 2026-12-26, in their own commit, before any run under them).** They are made after
  seeing the first results (v1, run of 2026-12-22) and an independent review of them, because of a flaw in our rule
  and a deviation from the paper, not because of performance. The corrected run (v2) is the main replication whatever
  its results; v1 is archived in `results/tables/archive/gkx_v1/`.
  1. Missing `ni_inc8q` and `f_score` → exactly 0 on the scaled [−1, 1] range, the same number in every month (as for
     the other 151 characteristics). v1 filled the monthly lower median, which for `ni_inc8q` took all nine values from
     −1 to +1 over the months, on about 1.2 million rows with a target up to 2016 (`f_score`: −1/9, 1/9 or 1/3): a
     month label, the very thing the tie fix was meant to remove. For `ni_inc8q` 0 is the attainable value 4; for
     `f_score` it lies between 4 and 5, so its missing rows are a separate group, but the same one in every month.
  2. Validation criterion: GKX tune on "the objective function based on forecast errors from the validation sample"
     (§1.1, p. 2232), which for the +H models is the Huber loss (eq. 6). So the validation criterion is the mean
     H(y − f; ξ), without the penalty terms, with ξ from the build's training rows. It chooses the grid point (λ; depth
     and learning rate) and the number of trees. v1 used the validation MSE and cited p. 2269, which is about choosing
     between model types with a rolling meta-strategy, not about tuning a model.
  - Everything else is unchanged: panel, split, grids, ξ, solvers, seed, universe (all stocks; the 2026-12-22 probe
    decided this, no new probe), measures and month-label triggers.
  - Squared-error sensitivity (`_sqval`): the same fits on the same v2 panel, with the choices the validation MSE would
    make, stored in the same pass and evaluated in the same way. So v1 → `_sqval` is the effect of the fill, and
    `_sqval` → v2 the effect of the criterion. A sensitivity only: it never replaces the main result.
  - Missing-group measure: 17's `fill_gain_share` counted every split at zero, also the ones that only separate
    negative from positive ranks. It is now called what it is, an upper bound on the gain from the missing group, and
    covers `ni_inc8q` and `f_score`. The fourth trigger is applied to this upper bound: if it does not fire, the true
    share cannot either; if it fires, that is reported as fired. Next to it, a direct measure (not a trigger): a
    prediction treats the missing group as special only if its value at 0 lies outside the range of its values just
    below and just above 0; reported as the root mean square of that excess over the test rows, relative to the
    standard deviation of the predictions.
  - ENet+H's watched characteristics are ranked by |coefficient × sd(x) / sd(y)| over the build's training rows (v1
    reported an empty count). The first trigger is defined by gain, so for ENet+H the count is descriptive.
  - Top 1,000 against bottom 1,000 (descriptive, saved predictions only, fixed here before the run): per sample the
    R² of a constant forecast (the build's training mean), the slope of returns on predictions, the R² at the best
    ex-post scale, and the split of the R² into its within-month and between-month parts.
- **Month-label sensitivity, GBRT+H on a demeaned target (`gbrt_h_dm`; pre-committed 2026-12-27, in its own commit, before any
  run of it; the author's instruction after a second review, which found no bug that changes a fitted number).** v2 stays
  the main replication whatever comes out.
  - Why: ranked characteristics below the 20% zero-mass threshold still have tied values whose rank varies by month
    (`chcsho_12m`, `eqnetis_at`, `inv_gr1a`, `eqnpo_me`, `eqnpo_12m`, `age`), so v2 may still contain month labels.
  - Design: GBRT+H refit once with the target `ret_exc_lead1m` minus that month's mean over all stocks with a target. Same v2
    panel, builds, split, grid, solver, seed and Huber criterion; ξ = the 99.9% quantile of |demeaned target| over the
    training rows; validation on the demeaned target. No squared-error variant. Predictions are the raw model output.
  - A month label then has no month-mean return to fit, so it is worthless as such. What stays possible: in a depth-2 tree, a
    label can still select months in which another characteristic paid off.
  - Compared with v2 only on measures that do not depend on the month's level: r2_cs, the mean monthly rank IC (Spearman,
    prediction against return, average ranks), and the EW and VW H–L Sharpe ratios (18's portfolios, 1987–2016), each for all
    stocks and for stocks ≥ NYSE p20. Pooled GKX R² and Diebold–Mariano are not compared.
  - Decision rule, fixed now (thresholds chosen by Claude: slightly above the largest change in GBRT+H's EW/VW Sharpe
    ratios, all stocks and ≥ NYSE p20, between the squared-error and Huber choices, 0.08): "similar" if all eight differences
    are within ±0.10 (Sharpe ratios), ±0.05 percentage points (r2_cs) and ±0.005 (rank IC). Similar → month labels do not
    drive v2's portfolios. Otherwise "different", which is ambiguous, because the target changed as well as the value of a
    label. Exactly one of the two is reported.
  - Reported next to it, not part of the rule: 06's Ledoit–Wolf test of each Sharpe difference, the same comparison for
    1988–2016 (v2's 1987 deciles come from a stump with 2 distinct predictions), the monthly rank correlation of the two sets
    of predictions, the chosen settings and the gain shares of the six characteristics in both fits.
  - Disclosure of the remaining ties, all 147 ranked characteristics (`gkx_ties.csv`): the share of rows in the month's largest
    tied group, and how much that group's scaled value varies over the months.
- **Fixed-ties sensitivity, GBRT+H on the raw target (`gbrt_h_tf`; pre-committed 2026-12-28, in its own commit, before any code or
  run of it; the author's instruction, to settle the ambiguity of `gbrt_h_dm`). The last sensitivity.** v2 stays the main
  replication whatever comes out; the version is never chosen by its results.
  - Design: GBRT+H refit once on GKX's raw target `ret_exc_lead1m`, on v2's panel with 15 characteristics remapped so that their
    tied value has the same position in every month (`data/gkx_panel_tf.parquet`, `16 --fix-ties`). Builds, split, grid, solver,
    seed, ξ and the Huber criterion exactly as in v2. No squared-error variant; ENet+H is not rerun.
  - The 15 = every ranked characteristic whose largest tied group holds ≥ 5% of the non-missing rows in the median month
    (`gkx_ties.csv`). Mapping = the zero-mass rule: tied value ↦ 0; values above it ranked to (0, 1] (r/n₊); values below it ranked
    by distance to [−1, 0) (−r/n₋); missing → 0. The position is therefore 0 for all 15, in every month:

    | characteristic | tied raw value | position | other values |
    |---|---|---|---|
    | `eqnetis_at`, `chcsho_12m`, `inv_gr1a`, `eqnpo_me`, `dbnetis_at`, `eqnpo_12m`, `fnl_gr1a`, `tax_gr1a`, `ncol_gr1a`, `nfna_gr1a` | 0 | 0 | both sides, [−1, 0) and (0, 1] |
    | `rd_sale`, `rd_me`, `rd5_at`, `debt_me` | 0 | 0 | above only, (0, 1] (hardly ever negative) |
    | `age` | the month's most common age (its largest listing cohort; the lowest age if two are equally common) | 0 | both sides |

  - Known limits, stated before the run: (a) as under the zero-mass rule, missing rows and the tied group now share the position 0
    (in v2 they were apart), and the other ranks are re-spaced: "the ties" below means this whole remapping. (b) `age` is only partly fixed:
    its tied value is a cohort, not a number with a meaning, the largest cohort changes 14 times, and the next cohorts (median
    7.7% and 6.2% of rows) stay tied at ranks that vary by month. (c) Characteristics below 5% keep their ties
    (`debt_gr3` 4.4%, `seas_1_1an`, `ret_1_0` 3.7%).
  - Same eight measures and tolerances as for `gbrt_h_dm` (1987–2016; all stocks and ≥ NYSE p20): r2_cs ±0.05 points, rank IC ±0.005,
    EW and VW H–L Sharpe ±0.10. How each outcome is read, fixed now; exactly one is reported:
    1. All eight within the tolerances of the demeaned results → the ties are the main cause of the gap between v2 and `gbrt_h_dm`.
    2. All eight within the tolerances of v2 → the target is the main cause.
    3. Neither, and all eight between v2 and the demeaned results (at most a tolerance outside) → both contribute.
    4. Anything else (a measure outside that range by more than its tolerance) → none of the three readings applies; said so.
    Next to it, not part of the rule: the share of the gap closed, (tf − v2)/(dm − v2), per measure, 06's Ledoit–Wolf tests against v2
    and against `gbrt_h_dm`, and the same for 1988–2016.
  - Consequence: if the ties are the cause (1), whether the replication should use the fixed ties is flagged as a decision for the supervisor; under
    (3) the same question is flagged with the caveat that the ties are only part of it. Nothing is switched here.
  - Report: v2, ties fixed, demeaned target and GKX side by side, with FF5 + momentum alphas and the rows ≥ NYSE p20 next to IA
    Table A.10; pooled R² for the two raw-target versions only. Correlation of the month's mean prediction with the market (the month's mean return over all
    stocks; each month counts once), in training (each build's own training months, mean over the 30 builds) and in the test
    months; also the stock-weighted six-build version of `gkx_insample.csv`.
  - Checks before the merge into main (normal merge, no squash; any failure → no merge, reason in the report): 16's own checks; the new panel equals v2's in every
    other column, and in the 15 keeps the order within each month with the tied value at 0; test-panel chain; clean-source
    full run; 17 still accepts v2's saved fits (training code unchanged); v2's Sharpe ratios equal 18's and the v2 and demeaned
    numbers equal `gkx_demeaned.csv`; a separate recomputation of the new numbers; nothing with PERMNOs tracked by git.
- From the pre-commitment commit on, the run is unattended (the author's instruction); a failing check stops the chain
  and is fixed only if the fix leaves this specification unchanged, otherwise it is recorded in the report
  (`data/reports/run_gkx.md`).

- Run 2026-12-22, **v1, superseded** (report `data/reports/run_gkx.md`; tables `results/tables/archive/gkx_v1/`; statements
  corrected 2026-12-26). Universe rule: probe 99 s + 411 s → projected 2.4 h, so all stocks. Pooled R², ours vs
  GKX (Table 1): ENet+H 0.43/0.09/0.53% vs 0.11/0.25/0.20% (all/top/bottom 1,000), GBRT+H 0.45/−0.04/0.91% vs
  0.34/0.52/0.32%; r2_cs (all) 0.34% and 0.32%. H–L Sharpe: EW 2.68/2.68 (GKX 1.33/1.73), VW 1.13/0.64 (GKX 0.39/0.81);
  DM GBRT vs ENet 0.22 (GKX 1.40). ENet+H keeps far more characteristics than GKX's Fig. 3 (median 116; λ at the 10⁻⁴
  edge in 9/30 builds; corrected from 10 on 2026-12-22). Turnover is about twice GKX's (our H–L gross exposure is 2). Month-label triggers: "persists"
  by the pre-committed rule, from one trigger only: GBRT+H's December 1986 build chose a single stump (best iteration 1
  at every grid point; split of `eqnpo_me` just below 0, below-median ranks against the rest, the missing rows with the
  above-median ones; 2 distinct predictions a month; between-month share 0.8%).
  GBRT+H: `ni_inc8q` in the top 3 by gain in 4/30 builds (threshold 5), `chcsho_12m` and `ret_1_0` the top two in 21/30;
  ENet+H: `div12m_me` in the top 3 by standardised coefficient in 21/30 (no trigger, not a gain); between-month share ≤ 2.4%; mean prediction vs market
  correlation 0.04–0.06. Nothing was worked around. Main differences: no macro interactions, JKP's 153 characteristics,
  JKP common-stock universe, training from 1960.

- Robustness diagnostics of v1, 2026-12-22 (`19_gkx_robustness.py`, saved outputs only; tables `gkx_robust_*.csv`; report
  section "Robustness checks"; specification unchanged): our EW H–L Sharpe of 2.68 is mostly microcaps (this is not the gap to GKX: see v2; price ≥ $5:
  ENet+H 1.80, GBRT+H 1.20; ≥ NYSE p20: 1.06 / 0.61; the EW short leg earns nothing above NYSE p20); missing and suspect
  returns move Sharpe ratios by ≤ 0.014; `ret_1_0` is a top-two predictor (corr of predictions with the reversal rank
  0.54 / 0.39), but a pure reversal sort earns EW 0.93 and the alphas survive it; GBRT+H's top feature is `chcsho_12m`.
  JKP's accounting lag is 4 months for annual and quarterly data (Documentation §6.2 and §2), against GKX's ≥ 6 annual /
  ≥ 4 quarterly; no look-ahead found otherwise (target alignment exact; historical SIC). ENet+H with λ down to 10⁻⁶
  (`17 --lambda-min 1e-6`, sensitivity only): λ changes in 5 builds, results unchanged (R² 0.432 vs 0.433%). Turnover
  with each side scaled to 0.5 matches GKX's levels (154/140/141/130% vs 152/144/143/134%).
- Bid–ask bounce check of v1, 2026-12-22 (one-month skip: deciles formed at t, held over t+2; extra rows in `gkx_hl_skip.csv`,
  `gkx_robust_portfolios.csv`, `gkx_comparison.md`; main results unchanged): EW H–L Sharpe 2.68 → 1.58 (ENet+H) and
  2.69 → 1.55 (GBRT+H), alpha t 7.0 and 8.8; VW 1.13 → 0.59 and 0.64 → 0.50 (alpha t 1.8, 1.9); ≥ NYSE p20 EW 0.69 / 0.46,
  VW 0.51 / 0.45. A pure reversal sort drops to zero. The skip also removes genuine one-month reversal, so it bounds the
  bounce at about half of the EW result.
- **Run 2026-12-26, v2, the main replication** (report `data/reports/run_gkx_v2.md`; tables `results/tables/gkx_*`,
  sensitivity `gkx_sqval_*`, all versions side by side `gkx_versions.md`, from `20_gkx_versions.py`):
  - Pooled R², all/top/bottom 1,000: ENet+H 0.43/0.09/0.51%, GBRT+H 0.48/0.07/0.89% (GKX 0.11/0.25/0.20 and
    0.34/0.52/0.32); r2_cs (all) 0.34 and 0.38%. H–L Sharpe EW 2.71/2.76, VW 1.11/0.70; one-month skip EW 1.61/1.65, VW
    0.62/0.47; DM 0.79 (GKX 1.40); turnover at 0.5 a side 133–154%.
  - Main discrepancy 1, without microcaps (≥ NYSE p20, EW; GKX IA Table A.10, whose note wrongly says value-weighted, see main
    text p. 2265): Sharpe 1.07 (ENet+H) and 0.63 (GBRT+H) against GKX's 0.90 and 1.42. So our all-stock advantage is in the
    microcaps, ENet+H is otherwise close to GKX, and GBRT+H is far below. Why is untested. GKX report no one-month skip.
  - The fill was a month label: `ni_inc8q`'s mean gain share falls from 5.7% (v1) to 0.1%. Effect on results small (GBRT+H R²
    +0.04, top 1,000 +0.08 points; ENet+H none). The Huber criterion changes 10/30 ENet+H and 23/30 GBRT+H choices;
    the main Sharpe ratios move by ≤ 0.02, GBRT+H's EW skip 1.72 → 1.65 and EW ≥ NYSE p20 0.71 → 0.63.
  - Triggers: "persists" by the rule, only from the December 1986 stump (2 distinct predictions a month); that build does not
    identify months. This says nothing about the other builds, where ties remain (`gkx_ties.csv`: 15 ranked characteristics
    with a tied group of 5–20% of rows whose scaled value differs by month; see the sensitivity below). The missing-group trigger does not fire even on its upper bound.
  - Main discrepancy 2, top against bottom 1,000 (the reverse of GKX's order): in the top 1,000 the between-month part of the R² is 0.41% (a constant
    forecast: 0.43%) and the within-month part −0.32/−0.34%: predictions too spread out for large stocks (within-month slope
    0.34/0.27, against 1.0–1.2 in the bottom 1,000). Post hoc (`gkx_dispersion.csv`): shrunk to GKX's predicted spread, the
    top-1,000 R² would be 0.51/0.46%, but the all-stock R² would fall from 0.43/0.48 to 0.35/0.40%. The level is too low there
    (0.43/0.60% a month predicted, 0.74% realised). That the models learn mainly from small stocks is a hypothesis. Why our spread is wider is untested, and so are the macro interactions.
  - Robustness checks as in v1 (microcaps, one-month effects; λ grid edge not binding).
- **Run 2026-12-27, month-label sensitivity (`gbrt_h_dm`; `21_gkx_month_label_check.py`; `gkx_demeaned.md`): "different", so
  ambiguous by the pre-committed rule** (all 8 differences outside the tolerances, all better with the demeaned target). v2 →
  demeaned: r2_cs 0.38 → 0.72% (all), −0.27 → 0.16% (≥ NYSE p20); rank IC 0.067 → 0.081, 0.038 → 0.057; Sharpe EW 2.76 → 3.40,
  0.63 → 1.21; VW 0.70 → 1.37, 0.60 → 1.08. Never claim from this that month labels do, or do not, drive v2's portfolios.
  - What is established: ties that vary by month remain in v2 (`gkx_ties.csv`: 15 ranked characteristics, 46% of GBRT+H's gain,
    6% with the demeaned target; `chcsho_12m` 28.4% → 0.3%), and v2's models use them to fit months in training (post hoc,
    `gkx_insample.csv`: correlation of monthly mean prediction and return 0.45 as fitted, 0.23 with the tied values
    fixed; 0.04 in the test months). ENet+H not tested.
- **Run 2026-12-28, fixed-ties sensitivity (`gbrt_h_tf`; `21 panelcheck|market|fixed`; `gkx_fixed_ties.md`): reading 3, in between:
  both the ties and the target contribute.** v2 → ties fixed → demeaned: r2_cs 0.38 → 0.51 → 0.72% (all), −0.27 → −0.09 → 0.16% (≥ NYSE
  p20); rank IC 0.067 → 0.069 → 0.081, 0.038 → 0.045 → 0.057; Sharpe EW 2.76 → 2.83 → 3.40, 0.63 → 0.82 → 1.21; VW 0.70 → 0.90 →
  1.37, 0.60 → 0.76 → 1.08.
  - **v2's tie fix was incomplete:** it fixed 6 characteristics and left month-varying ties in 15 more, which explain
    part of the gap between v2 and the demeaned target.
  - Fixing them closes 11–42% of the gap (median 33%); the rest goes with the change of target. Against v2 only the EW Sharpe ratio ≥
    NYSE p20 differs significantly (Ledoit–Wolf p 0.004; the other three 0.17–0.49); against the demeaned target all four do (p ≤ 0.010).
  - Main discrepancy 1 stands: ≥ NYSE p20, EW, 0.82 with the ties fixed against GKX's 1.42. Main discrepancy 2 stands: pooled R² 0.24
    (top 1,000) / 1.05% (bottom 1,000).
  - Correlation of the month's mean prediction with the market, v2 / ties fixed / demeaned: training 0.41 / 0.25 / 0.16, test 0.04 / 0.04 / −0.02.
  - The 15 hold 46% / 10% / 6% of the gain. `age`, only partly fixed, keeps 3.8% (v2 3.6%).
  - v2 stays the main replication. No further sensitivities (the author's decision).

## Last robustness checks (pre-committed 2026-12-29, in their own commit, before any of them was computed)
- Status: four robustness checks **added after the main results were seen** (post hoc; present them as such). The choices below were
  fixed before computing anything. Saved predictions and portfolios only, nothing refit; the main results and tables do not change
  whatever comes out. Models: elastic net, LightGBM and the main NN size (nn2 ensemble). Reference setup: expanding, yearly, 30%.
  Definitions as in 06/14/15: Sharpe ratios annualised, FF5 + momentum alphas with NW(6) t, Ledoit–Wolf bootstrap p (block 5, 5,000
  draws, seed 42), net = after `bidaskhl_21d` half-spreads (an upper bound on costs). Report: `data/reports/run_robustness.md`.
- Subperiods (`23_subperiods.py`): two equal halves of the return months, 1990–2007 and 2008–2025 (216 months each), with the full
  period next to them. No other split point. The halves are slices of the full monthly series (no new initial purchase in 2008).
  - Reference setup, per model: gross and net Sharpe ratio, gross alpha with t.
  - Model differences at the reference setup (the three pairs, later minus earlier in the order enet, lgbm, nn2, as in 09): gross and
    net Sharpe difference (Ledoit–Wolf) and gross alpha of the return difference; raw p (as in 09) and Holm over the three pairs.
  - Yearly minus once, per model and window: the average over the three validation shares (as in 09), and the 12 window × share tests
    behind it (gross and net Sharpe, gross alpha of the difference) with 06's Holm family, separately per half.
  - Change between the halves: second minus first, z = change / √(se₁² + se₂²) with the HAC standard errors (the halves treated as
    independent), raw p, descriptive. A result significant in one half only is not evidence of a change; this is.
- Long and short legs (`24_legs.py`), reference setup, gross: the long leg is r − rf of the long decile, the short leg is the return of
  the short position, −(r − rf) of the short decile (04's `long` and `short`, already in excess of the risk-free rate, so rf is not
  subtracted again); they add up to the long–short return. Mean (×12), volatility (×√12), Sharpe ratio, alpha with t; a leg's share of
  the long–short alpha = its alpha / the long–short alpha (the two shares add up to 100%).
- LightGBM seeds (`25_seed_mean_alpha.py`): 14 and 15 rerun unchanged on the saved seed-43 and seed-44 returns; compared with seed 42 for
  the yearly-vs-once family (12 tests, gross and net, Holm over the 12 per return kind). A result holds if its Holm p is below 5% with
  the same sign under all three seeds.
- Figures (`26_figures.py`; PDF, PNG and a CSV with the data of each, in `results/tables/figures/`; told apart by line style, marker
  and grey level, not colour):
  1. Cumulative growth of 1, ∏(1 + monthly long–short return), without adding the risk-free rate, from the end of December 1989, log
     scale; a gross and a net panel, the three models at the reference setup.
  2. Sharpe ratio by window, yearly against once, one panel per model, gross and net, at the 30% share; the CSV has all three shares.
     15y-once and expanding-once are the same fit.
  3. Net Sharpe ratio at a fixed one-way cost of 0 to 60 bp per unit traded (steps of 1 bp; 10's trades), one line per model, reference setup.
- **Results, subperiods (2026-12-29; `23_subperiods_*.csv`): performance is weaker in 2008–2025 for every model.** Reference setup, 1990–2007 →
  2008–2025: gross Sharpe enet 1.02 → 0.22, lgbm 1.11 → 0.89, nn2 1.19 → 0.69; net 0.45 → −0.42, 0.60 → 0.09, 0.67 → 0.01; gross alpha 9.2% → −0.1%
  (t 2.7 → 0.0), 12.0% → 8.1% (2.7 → 2.9), 12.7% → 6.1% (3.2 → 2.5). The fall is significant (raw p < 5%) for enet on all three measures and for nn2's net
  Sharpe ratio; for lgbm it is not (net p 0.09). So no model earns a net Sharpe ratio distinguishable from zero after 2007.
  - Both models' lead over enet is significant only in the second half (Holm p ≤ 0.013 on all measures; first half ≥ 0.36), because enet collapses; only the
    lgbm − enet gross Sharpe lead changes significantly (p 0.010). nn2 and lgbm never differ.
  - Yearly minus once is not stable: 10y gains for all models in the first half (+0.58/+0.72/+0.87 gross) are gone or negative in the second (+0.05/−0.18/−0.33);
    the expanding window's gain is positive in both halves for lgbm and nn2. Holm-significant Sharpe tests: 1 of 144 half-sample tests (nn2 expanding 35% net, second half);
    alpha differences: 7 of 72 (lgbm 15y at all three shares, enet 10y 25%, nn2 10y 25% and 30%, all first half; nn2 expanding 35%, second half).
- **Results, legs (`24_legs.csv`; gross, long / short position):** alpha enet 2.6% (t 1.7) / 1.8% (1.3), lgbm 5.5% (3.8) / 4.9% (3.0), nn2 4.7% (3.7) / 4.8% (3.4);
  the short leg's share of the long–short alpha is 42% / 47% / 51%. Neither leg of enet is significant on its own. The short position earns almost nothing before
  factor adjustment (mean −3.3% / 1.0% / 0.7%, Sharpe −0.15 / 0.04 / 0.03): its value is the hedge of the market. About half the alpha therefore
  depends on short selling, whose fees are not in any of our costs.
- **Results, LightGBM seeds in 14/15 (`robustness/lgbm_seeds/mean_alpha_tests.csv`), yearly vs once:** no mean-return difference holds under all three seeds, not even
  expanding 30% (+5.0% gross, +5.3% net at seed 42; Holm p at seeds 42/43/44: gross 0.030/0.067/0.111, net 0.016/0.019/0.059). Three of the five alpha results
  significant at seed 42 hold: expanding 30% gross (0.005/0.027/0.034) and net (0.002/0.005/0.016), and 15y 35% net (0.042/<0.001/0.017); 15y 30% gross and net do not.
  Signs of the significant results never change. Present only these three as robust to the seed.
- **Results, figures (`figures/26_*`):** net growth of 1 peaks in December 2002 (enet 4.9, lgbm 11.2) and February 2006 (nn2 11.9) and ends at 0.91 / 7.25 / 6.77 in
  December 2025. Fixed-cost break-even: enet 40 bp, lgbm 64 bp, nn2 62 bp one way.

## Still open (do not assume)
- GKX replication (2026-12-28), **for the supervisor:** should the replication use the fixed ties (`gbrt_h_tf`; ENet+H would have to be rerun)
  instead of v2? The ties are a known flaw of v2 but only part of the gap; not to be decided by which version performs better.
- GKX replication, other: whether to add GKX's macro interactions (needs
  Welch–Goyal data; untested); whether GBRT+H should allow 0 trees for builds where no tree helps (GKX's grid starts at 1;
  December 1986 build).
- Neural network: the supervisor may override the main-size rule (see the NN bullet above; the 10-member ensemble
  since 2026-12-19). Open (run_2026-12-19.md): whether a 5-member-half noise of about 0.05–0.10 Sharpe per tested
  difference is small enough, or more members are wanted.
- Optional: CRSP `MthRet` for the delisting months, to check the corrected returns value by
  value (the flag already decides which months were double counted).

## Data
- `data/` holds the JKP Global Factor Data from WRDS (licensed):
  never commit it, never copy it outside `data/`, never print large extracts.
  Model outputs that carry PERMNOs go only to the ignored `results/` folders below.
- Work with parquet; read big files in chunks or by columns.
- `data/raw_parquet/`: the raw WRDS download (global, 1960–2025) as verified parquet
  (`00_csv_to_parquet.py`).
- Test data (rebuilt and checked 2026-11-17; byte-identical to the previous versions):
  - `data/test_sample.parquet` (`02_test_sample.py`): the 200 largest stocks each month from
    `clean.parquet`, all months (clean level, the input to 03, not a panel).
  - `data/test_panel.parquet` (`03_panel.py --input data/test_sample.parquet --out
    data/test_panel.parquet --universe 200 --reports data/test_run/current/reports`): the
    test panel; scripts 04–07b take it with `--panel data/test_panel.parquet`.
  - Test outputs (with PERMNOs) go to `data/test_run/current/` (`--out`/`--results`
    `data/test_run/current/results`). Run chains as a script with `set -euo pipefail` (not
    an inline `&&` chain, where `set -e` is ignored), one at a time.
- `data/ff/`: Fama–French 5 factors (2x3) and momentum, monthly, from Kenneth French's
  data library; versions (CRSP vintage, SHA-256) in `data/ff/README.txt`.

## Folder layout
- `data/`: the licensed data and everything derived from it row by row (clean,
  panel, test sample, raw parquet, logs in `data/reports/`). Never committed.
- `results/predictions/`, `results/models/`, `results/portfolios/`: model outputs.
  They contain PERMNOs, so they are never committed (in `.gitignore`).
- `results/tables/`: summary tables such as `05_enet_summary.csv`. Aggregates only;
  committed. Figures in `results/tables/figures/`; notes such as
  `results/tables/notes_comparison.md` (our results against the literature).

## Data decisions
- Source: JKP Global Factor Data (WRDS), US only (`01_clean.py` keeps `excntry = 'USA'`),
  common stocks, main exchange, one security per firm, CRSP stocks only
  (`source_crsp = 1`), so `id` = PERMNO.
- Sample: return months January 1975 to December 2025; the panel starts with the
  December 1974 cross-section (`03_panel.py --start`, default 1974-12). Chosen from
  characteristic coverage: in the universe, the mean missing share is 47% in 1960,
  15% in 1975, about 11% from 1977.
- Drop rows with missing `me` (rare). Keep rows with a missing `ret_exc_lead1m`
  (dropped only at training) to avoid look-ahead. In 1975–2025 almost all of them are the
  stock's delisting month: it stopped trading during month t, so there is no month t+1.
  93% are mergers.
- Delisting returns (`01_clean.py`, step 6). Two CRSP CIZ files from the supervisor:
  `data/crsp_delist/Data_Delisting.csv` (delisting events: date, delret, reasons) and
  `data/crsp_delist/16_11_data.csv` (the CIZ monthly file's `MthDelFlg` by PERMNO and month;
  duplicate rows dropped):
  - JKP already compounds CRSP's delisting return into the return of the delisting month
    (the target of row t−1), with −30% for performance-related delistings without one.
    Our JKP vintage counts it twice when CRSP's `MthRet` already includes it (JKP fixed
    this in jkp-data on 02-09-2026; our download predates the fix).
  - Primary rule, CRSP's `MthDelFlg` of the delisting month (definitions from CRSP's US
    Stock guide): A or P (MthRet includes the delisting return, so JKP counted it twice) →
    corrected to (1 + ret)/(1 + delret) − 1 − rf (rf from the delisting-month row): `fixed`
    (`unchanged` if delret = 0 or −1). M or G (MthRet excludes it, so JKP's single
    compounding, or its −30% for a missing delret, stands) → `unchanged`; for M only, JKP's
    ×0.70 on Nasdaq → ×0.45 (Shumway & Warther −55%): `nasdaq55`. G keeps JKP's value by
    design: a G delisting has a return, just dated more than 10 days after the delisting,
    so it is not a missing delisting return to impute.
  - Pattern rule, for V and for months without a flag, and as a logged check on every row
    (each disagreement with the flag is listed in `data/reports/01_clean.log`): compare
    (1 + ret) / price relative with (1 + delret)^k; k = 2 → `fixed`, k = 1 → `unchanged`;
    ×0.70 on Nasdaq → `nasdaq55`. Exact match first (tolerance 1e-4), else allowing a
    dividend yield of 0–5%; if neither or both readings fit: `ambiguous`, left unchanged.
  - Why V uses the pattern: V is not defined in CRSP's guide. JKP treats it as "included",
    and most V months are indeed counted twice, but 11 (mostly 1975–1983 liquidations)
    contain (1 + delret) exactly once in JKP's return; there, dividing by (1 + delret) would
    remove a real delisting return. The pattern reads JKP's actual number, so it decides.
  - Columns: `ret_exc_lead1m_jkp` (JKP's original), `delist_flag` (MthDelFlg),
    `delist_fix` / `delist_fix_how` (`flag` or the pattern's match) on row t−1, `delisted`
    on row t. `ret_exc_lead1m_raw` is the target before the suspect
    rule (after the delisting fix).
  - Stocks that delist during month t stay in the universe and the ranks at t but are left
    out of the month-t portfolios (known at t). A position held into its delisting month
    is closed at t: counted in turnover, no spread charged (the holder is paid out).
  - Not corrected: characteristics of the delisting-month row (e.g. `ret_1_0`) still hold
    the double count; that row is never traded or trained on.
- Characteristics: JKP's 153, ranked each month across the universe to [−1, 1];
  missing values = 0 (the median), following Gu, Kelly & Xiu (2020). No winsorizing.
- Universe: the 1,000 largest stocks by `me` each month.
- Portfolio sort (`04_portfolios.py`): ties in the signal are broken by a seeded hash of
  (PERMNO, month), not by PERMNO order (related to firm age). Ties are rare for the elastic
  net (0.05% of predictions; a decile boundary falls in a tie in at most 0.23% of months).
- Suspect returns: `ret_exc_lead1m` ≤ −0.90 while the stock's `me` in t+1 is at least
  50% of its `me` in t. The original is kept in `ret_exc_lead1m_raw`, the row is
  flagged in `ret_exc_lead1m_suspect`, and `ret_exc_lead1m` is set to missing: dropped
  from training; in portfolios it counts as 0 and is logged. The rule uses `me` at t+1,
  information from after the formation date, so it is a data-cleaning rule on the target
  (month t+1 data anyway), not a signal; it applies in every month, the test period
  included. It censors 3 rows in 1975–2025, return months 1975-12, 1984-01 and 1989-08,
  so none in the 1990–2025 test period.
- A held stock with a still-missing return (suspect returns, trading halts without a CRSP
  delisting record, a few gaps) counts as 0 and is logged (baseline). Sensitivity
  (`04_portfolios.py --missing-return -0.3 --missing-scope all|distressed`): it counts as
  −30%, for all missing returns or only for distressed stocks (unranked `ret_12_1` below
  −50% or last-month `ret_exc` below −30%, both known at t).
- Missing spread or volume is filled with that month's size-decile median.

## Working rules
- Go step by step: explain what you will do, wait for my OK, then do it.
- One script per step in `src/`, numbered (01_, 02_, ...).
- No look-ahead: a model may only use data available before the month it predicts.
- Test every script on the test sample first (`data/test_panel.parquet`), then run on the full data.
- Fixed random seeds; save every set of predictions so nothing is refit.
- Each predictions file has a manifest (panel hash, test years, characteristics, model and
  tuning grid, seed, package versions, training-code hash; git commit recorded). 05 reuses
  a file only if the manifest matches and every test month is covered; otherwise it stops,
  and `--refit` refits and overwrites.
- Commit after each working step with a clear message.
