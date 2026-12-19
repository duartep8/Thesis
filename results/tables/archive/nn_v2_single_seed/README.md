# Archived: single-seed neural-network results (18 December 2026)

These are the neural-network tables of the run of 18 December 2026 (commits a8dc6ab, 181298f, 275cb71, 98c6b57,
a6d3b5e): every NN setup's predictions came from one network, seed 42, trained for the fixed number of optimiser steps
(pre-committed 2026-12-18). They were copied here on 19 December 2026 before the rerun.

Why archived: the seed check of 18 December (`robustness/nn2_seeds/`, seeds 42/43/44 for nn2, settings fixed) showed
that the NN's seed noise is about 4–6 times LightGBM's. The median seed range of a tested Sharpe-ratio difference was
as large as the median difference itself; every Holm-significant nn2 result held under one seed only; and the reference
setup's gross Sharpe ratio was 1.03 / 0.54 / 0.80 across the three seeds. Single-seed NN setup differences could not be
interpreted.

What replaced it (the author's decision, pre-committed 2026-12-19 in commit 40ba732; code 23300a5): every NN setup's
prediction is the average of 10 members, seeds 42–51, each trained with the setup's tuned settings and fixed n_steps.
The tuning is unchanged (one network, seed 42), so member 0 of every December 1989 fit is the archived network. The
main size is chosen by the ensemble's December 1989 validation R² of the reference setup.

Files:
- `05_nn*_{summary,tuning,fits}.csv`, `06_nn*_*.csv`, `07_nn*_audit*.csv`: the NN tables of the single-seed run
  (the tuning tables are unchanged by the rerun).
- `09_*.csv`, `11_part2_*.csv` (main and `_nn_appendix`): the whole tables as they were, enet and LightGBM rows
  included (those rows are unchanged by the rerun).
- `13_nn*_strategies.{csv,tex}`, `13_strategies.xlsx`, `14_nn*.csv`, `15_nn*.csv`: the strategy tables and the
  mean-return and alpha-difference tests for the NN sizes.
- `robustness/nn2_seeds/`: the single-seed check itself (seeds 42/43/44), moved here from `results/tables/robustness/`.

The single-seed predictions are kept, uncommitted (they hold PERMNOs), in
`results/predictions/archive/nn_v2_single_seed/` (with the seed-check folders `nn2_seed42`–`nn2_seed44`). The
previous archive, `../nn_v1_fixed_epochs/`, holds the results from before the fixed number of optimiser steps.
