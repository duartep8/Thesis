# Archived: neural-network results with a fixed number of epochs (2 December 2026)

These are the 05/06/07 tables of the full nn1/nn2/nn3 grid run on 2 December 2026 (commits 6a263bc, 7098f6c,
f425406), copied here on 18 December 2026 before the rerun.

Why archived: in that design every refit trained for the n_epochs tuned in December 1989. An epoch is a pass over the
training rows in batches of ~10,000, so the number of Adam steps grew with the training set. An expanding-window refit
in 2024 took about 3× the steps of the December 1989 model, which mixed "more data" with "more optimisation" in
yearly vs once and in Part 2 (independent review of d2b77b6).

What replaced it (pre-committed 2026-12-18, CLAUDE.md; commit 96eab51): the tuning is unchanged, but every fit
trains for exactly n_steps = n_epochs × batches per epoch of the December 1989 training part. The December 1989 fit,
and so every trained-once result, is bit-identical to the archived one. Rolling-window refits change only where
their batch count differs from December 1989's; expanding-window refits change most.

Files: `05_nn*_{summary,tuning,fits}.csv`, `06_nn*_*.csv`, `07_nn*_audit*.csv`, and
`07c_r2cs_tuning_check_nn_rows_included.csv` (07c as of commit f75f552, before the rerun). The tuning figures are
not copied: the tuning is unchanged, so they are the same. The old predictions are kept, uncommitted (they hold
PERMNOs), in `results/predictions/archive/nn_v1_fixed_epochs/`.
