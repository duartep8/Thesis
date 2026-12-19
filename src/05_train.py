"""Step 5: train return models over the grid of window x validation share x frequency.

Usage:
    python src/05_train.py --model enet|lgbm|nn1|nn2|nn3 [--windows 5 10 15 expanding] [--val 0.30 0.25 0.35]
                           [--test-start 1990] [--test-end 2025] [--cross-fit] [--refit]
                           [--panel data/panel.parquet] [--clean data/clean.parquet] [--out results]

Inputs: the 153 ranked characteristics; target: ret_exc_lead1m. Every row is labelled by
the month of the return it predicts (ret_month = eom + 1 month). Rows with a missing
target are dropped from training, validation and evaluation, but every row is predicted.

For test year Y the model is built in December Y-1 on a window of return months:
rolling W years = January Y-W to December Y-1; expanding = January 1975 to December Y-1.
The last val share of the window's months (rounded to whole months) is validation; the
model is fit on the rest only. Every return used is realized by December Y-1.
  - yearly: a model is built every December from Y_start-1 to Y_end-1 and predicts the
    next year (age 0) and, for Part 2 (A vs C), the year after (age 1)
  - once: the first model (December Y_start-1) predicts every test year unchanged; it is
    the same fit as yearly's first, not refit
Settings are tuned by validation R^2 (Gu, Kelly & Xiu 2020, no demeaning) at a setup's
first fit and kept for its later refits. Fits with identical data and settings are run
once (e.g. the 15-year and expanding windows in December 1989).

Each model class has tune(), fit(), predict() and save() (models: enet, lgbm, and the neural network
nn1/nn2/nn3, sizes in NeuralNet.SIZES, each a 10-member ensemble of seeds 42-51 since 2026-12-19; all three are run, see CLAUDE.md for the main size). Outputs (an existing predictions file is not refit, only evaluated):
  results/predictions/<model>/<window>_val<share>.parquet  both frequencies, ages 0 and 1
  results/predictions/<model>/<window>_val<share>.manifest.json  its provenance
  results/models/<model>/<window>_val<share>_<build year>.*
  results/portfolios/<model>_<window>_val<share>_<freq>_{monthly,holdings}.parquet
  results/tables/05_<model>_{summary,tuning,fits}.csv      aggregates only
The report covers return months Y_start to Y_end: the cross-sectional R^2 (main: target and
prediction demeaned within each month, r2_cs), Gu, Kelly & Xiu's out-of-sample R^2 (secondary,
appendix: oos_r2), average monthly rank IC, and the long-short portfolio from 04_portfolios.py
(missing returns = 0).

Cache provenance: each predictions file has a manifest. A file is reused only if its
manifest matches this run in every field that can change the predictions (MANIFEST_KEYS:
panel file hash, test years, characteristic list, model and tuning grid, seed, package
versions, and a hash of the training code); otherwise the script stops and lists the
differences, and --refit refits and overwrites. The git commit is recorded but not
compared, so commits that leave the training code unchanged do not force refits; the
training-code hash also catches uncommitted changes. Every file, new or reused, must
cover every test month with every panel row (once: all test years from the December
Y_start-1 fit; yearly: each year from the previous December, plus age 1).

--cross-fit (diagnostic only, after the grid): for each window and each pair of validation
shares (a, b), refit every build on a's training part with b's tuned settings (from
05_<model>_summary.csv). This separates the effect of less training data from that of
different tuning; no reported setup changes. 06_evaluate.py evaluates these:
  results/predictions/<model>/diagnostic/<window>_val<a>_set<b>.parquet
  results/models/<model>/diagnostic/, results/tables/05_<model>_crossfit_fits.csv
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CHARS_153_FILE = ROOT / "src" / "characteristics_153.txt"
SEED = 42
WINDOWS = ["5", "10", "15", "expanding"]
VAL_SHARES = [0.30, 0.25, 0.35]


def load_src(name):
    """Import a numbered script from src/ (its name starts with a digit)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def r2_oos(y, f):
    """Gu, Kelly & Xiu (2020): 1 - sum (y - f)^2 / sum y^2, with no demeaning."""
    return 1.0 - np.sum((y - f) ** 2) / np.sum(y ** 2)


def r2_cs(y, f, months):
    """Cross-sectional R^2 (the main R^2): 1 - sum (d - p)^2 / sum d^2, with d and p the target and the prediction
    demeaned within each month over the rows given (rows with a target), so the constant c plays no role. Tuning by
    the validation R^2 is equivalent: it is a strictly increasing affine function of this (07c_r2cs_tuning_check.py)."""
    d, p = demean_by_month(np.asarray(y, float), months), demean_by_month(np.asarray(f, float), months)
    return 1.0 - np.sum((d - p) ** 2) / np.sum(d ** 2)


# Near-constant rule (CLAUDE.md, pre-committed 2026-11-16): a grid point qualifies only if its
# validation predictions take at least MIN_DISTINCT distinct values in every validation month.
MIN_DISTINCT = 50


def demean_by_month(f, months):
    """f minus its mean within each month (months: integer month index per row)."""
    codes, inv = np.unique(months, return_inverse=True)
    return f - (np.bincount(inv, weights=f) / np.bincount(inv))[inv]


def distinct_per_month(f, months):
    """Number of distinct values of f in each month (array over the months present)."""
    order = np.lexsort((f, months))
    fs, ms = f[order], months[order]
    new = np.ones(len(f), bool)
    new[1:] = (fs[1:] != fs[:-1]) | (ms[1:] != ms[:-1])
    _, counts = np.unique(ms[new], return_counts=True)
    return counts


def validation_scorer(y_raw, months, c):
    """Validation R^2 as reported: predictions demeaned within each month plus the constant c
    (the training part's average return), against the raw target; and the near-constant test."""
    return {"r2": lambda f: r2_oos(y_raw, demean_by_month(f, months) + c),
            "min_distinct": lambda f: int(distinct_per_month(f, months).min())}


def choose(rows):
    """Best validation R^2 among grid points passing the near-constant rule; if none passes, the
    point with the most distinct predictions (then validation R^2), flagged. Marks rows in place."""
    for r in rows:
        r["passes_near_constant"] = r["min_distinct"] >= MIN_DISTINCT
    passing = [r for r in rows if r["passes_near_constant"]]
    best = (max(passing, key=lambda r: r["val_r2"]) if passing
            else max(rows, key=lambda r: (r["min_distinct"], r["val_r2"])))
    for r in rows:
        r["chosen"] = r is best
        r["near_constant_rule_failed"] = not passing
    return best


class ElasticNet:
    """Elastic net with an intercept (scikit-learn's objective). Settings: l1_ratio, alpha."""
    name = "enet"
    L1_RATIOS = [0.1, 0.5, 0.9]
    N_ALPHAS, ALPHA_RANGE = 30, 1e-4  # alphas from the all-zero value down to 1e-4 of it, log-spaced
    MAX_ITER, TOL = 100_000, 1e-6

    def tune(self, X_tr, y_tr, X_va, y_va, seed, val):
        """y_tr, y_va: month-demeaned targets; val: validation_scorer (R^2 as reported, distinct values)."""
        from sklearn.linear_model import enet_path

        x_mean, y_mean = X_tr.mean(axis=0), y_tr.mean()
        Xc, yc = X_tr - x_mean, y_tr - y_mean
        gram, xy = Xc.T @ Xc, Xc.T @ yc
        rows = []
        for l1 in self.L1_RATIOS:
            alpha_max = np.abs(xy).max() / (len(yc) * l1)
            alphas = alpha_max * np.logspace(0, np.log10(self.ALPHA_RANGE), self.N_ALPHAS)
            alphas, coefs, _ = enet_path(Xc, yc, l1_ratio=l1, alphas=alphas, precompute=gram, Xy=xy,
                                         max_iter=self.MAX_ITER, tol=self.TOL)
            for a, c in zip(alphas, coefs.T):
                f = y_mean + (X_va - x_mean) @ c
                rows.append({"l1_ratio": l1, "alpha": float(a), "val_r2": val["r2"](f),
                             "min_distinct": val["min_distinct"](f), "n_nonzero": int((c != 0).sum())})
        best = choose(rows)
        return {"l1_ratio": best["l1_ratio"], "alpha": best["alpha"]}, rows

    def fit(self, X, y, settings, seed):
        from sklearn.linear_model import ElasticNet as SkElasticNet

        model = SkElasticNet(alpha=settings["alpha"], l1_ratio=settings["l1_ratio"], precompute=True,
                             max_iter=self.MAX_ITER, tol=self.TOL, random_state=seed)
        return model.fit(X, y)

    def predict(self, model, X):
        return model.predict(X)

    def n_nonzero(self, model):
        return int((model.coef_ != 0).sum())

    def save(self, model, path, chars):
        coef = pd.DataFrame({"name": ["intercept"] + chars, "coef": [model.intercept_] + list(model.coef_)})
        coef.to_csv(path.with_suffix(".csv"), index=False)


class LightGBM:
    """Gradient-boosted trees (LightGBM), squared loss. Settings: num_leaves, min_child_samples,
    learning_rate, n_trees.

    Tuning (first fit only): each grid point is fit on the training part with early stopping on
    the validation part's squared error (the same ranking as validation R^2), at most MAX_TREES
    trees and EARLY_STOPPING rounds without improvement; the grid point with the highest
    validation R^2 at its best iteration is chosen, and its best iteration is n_trees.
    Pre-committed edge rule (CLAUDE.md), applied once: if the chosen point's n_trees is below
    MIN_TREES, the tuning is rerun at LR_FEW_TREES; if it reaches MAX_TREES, at LR_AT_CAP; the
    rerun's best point by validation R^2 is chosen, and the tuning rows record the trigger and
    the first pass. Refits use the training part only, with exactly n_trees trees.
    """
    name = "lgbm"
    NUM_LEAVES = [7, 15, 31]
    MIN_CHILD_SAMPLES = [200, 1000]
    LEARNING_RATE = 0.05
    MAX_TREES, EARLY_STOPPING = 1000, 50
    BAGGING_FRACTION, BAGGING_FREQ = 0.8, 1
    NUM_THREADS = 8  # deterministic=True reproduces results only at a fixed thread count
    MIN_TREES, LR_FEW_TREES, LR_AT_CAP = 20, 0.01, 0.1

    def params(self, num_leaves, min_child_samples, learning_rate, seed):
        return {"objective": "regression", "learning_rate": learning_rate, "num_leaves": num_leaves,
                "min_child_samples": min_child_samples, "bagging_fraction": self.BAGGING_FRACTION,
                "bagging_freq": self.BAGGING_FREQ, "seed": seed, "deterministic": True, "force_col_wise": True,
                "num_threads": self.NUM_THREADS, "verbose": -1}

    def grid(self, X_tr, y_tr, X_va, y_va, learning_rate, seed, val):
        import lightgbm as lgb

        # early stopping on the reported validation R^2 (demeaned within month, plus the constant)
        feval = lambda preds, _: ("val_r2", val["r2"](preds), True)
        rows = []
        for nl in self.NUM_LEAVES:
            for mc in self.MIN_CHILD_SAMPLES:
                p = dict(self.params(nl, mc, learning_rate, seed), metric="None")
                d_tr = lgb.Dataset(X_tr, y_tr, params=p)
                d_va = lgb.Dataset(X_va, y_va, reference=d_tr, params=p)
                booster = lgb.train(p, d_tr, num_boost_round=self.MAX_TREES, valid_sets=[d_va], feval=feval,
                                    callbacks=[lgb.early_stopping(self.EARLY_STOPPING, verbose=False)])
                best = int(booster.best_iteration)
                f = booster.predict(X_va, num_iteration=best)
                used = booster.feature_importance("split", iteration=best) > 0
                rows.append({"learning_rate": learning_rate, "num_leaves": nl, "min_child_samples": mc, "n_trees": best,
                             "val_r2": val["r2"](f), "min_distinct": val["min_distinct"](f),
                             "at_cap": best >= self.MAX_TREES, "n_nonzero": int(used.sum())})
        return rows

    def tune(self, X_tr, y_tr, X_va, y_va, seed, val):
        """y_tr, y_va: month-demeaned targets; val: validation_scorer (R^2 as reported, distinct values).
        Near-constant rule first (choose), then the tree-count edge rule on the chosen point."""
        rows = self.grid(X_tr, y_tr, X_va, y_va, self.LEARNING_RATE, seed, val)
        best = choose(rows)
        rule = ""
        if best["n_trees"] < self.MIN_TREES or best["n_trees"] >= self.MAX_TREES:
            lr = self.LR_FEW_TREES if best["n_trees"] < self.MIN_TREES else self.LR_AT_CAP
            rule = (f"triggered: chosen point at learning_rate {self.LEARNING_RATE:g} had {best['n_trees']} trees; "
                    f"retuned at {lr:g}")
            first = json.dumps([[r["num_leaves"], r["min_child_samples"], r["n_trees"], round(r["val_r2"], 8),
                                 r["min_distinct"], r["chosen"]] for r in rows])
            rows = self.grid(X_tr, y_tr, X_va, y_va, lr, seed, val)
            for r in rows:
                r["first_pass"] = first
            best = choose(rows)
        for r in rows:
            r["rule"] = rule
        settings = {k: best[k] for k in ("num_leaves", "min_child_samples", "learning_rate", "n_trees")}
        return settings, rows

    def fit(self, X, y, settings, seed):
        import lightgbm as lgb

        p = self.params(settings["num_leaves"], settings["min_child_samples"], settings["learning_rate"], seed)
        return lgb.train(p, lgb.Dataset(X, y, params=p), num_boost_round=settings["n_trees"])

    def predict(self, model, X):
        # a constant fit is not an error: run_setup flags it (constant_fit) and the setup is marked
        # near_constant_rule_failed in the summary, as for the elastic net
        return model.predict(X)

    def n_nonzero(self, model):
        """Characteristics used in at least one split."""
        return int((model.feature_importance("split") > 0).sum())

    def save(self, model, path, chars):
        model.save_model(str(path.with_suffix(".txt")))
        pd.DataFrame({"name": chars, "gain": model.feature_importance("gain"),
                      "split": model.feature_importance("split")}).to_csv(path.with_suffix(".csv"), index=False)


class NeuralNet:
    """Feed-forward network in the style of Gu, Kelly & Xiu (2020), CPU only and deterministic (PyTorch).
    The size is a parameter: NeuralNet("nn1" | "nn2" | "nn3") picks hidden layers from SIZES (add a size there).
    Each hidden layer: Linear -> BatchNorm -> ReLU; then a linear output. Loss: mean squared error on the month-demeaned
    target plus L1 times the sum of |weights| of the linear layers. Adam; batches of about BATCH_SIZE rows (the rows are
    shuffled each epoch by a seeded generator and split into near-equal batches). Settings: learning_rate, l1, n_epochs
    (the tuned best epoch, a record) and n_steps (the number of Adam steps every fit takes).

    The output layer is initialised at zero (decided 2026-12-02): the network starts at the constant prediction, and
    the hidden layers start learning once the output weights move away from zero.

    Tuning (first fit only): each grid point (LEARNING_RATES x L1_PENALTIES) is trained on the training part; after each
    epoch the validation R^2 (as reported: predictions demeaned within month, plus c) is computed, and training stops
    after PATIENCE epochs without a strict improvement (at most MAX_EPOCHS). The grid point with the highest validation
    R^2 at its best epoch is chosen (near-constant rule first, as for every model); its best epoch is n_epochs.
    Pre-committed edge rule (CLAUDE.md, 2026-12-02), applied once: if the chosen point's best epoch is 1, the whole grid
    is rerun with every learning rate times LR_FACTOR_ONE_EPOCH (1/10); if it reaches MAX_EPOCHS, times LR_FACTOR_AT_CAP
    (10); the rerun's best point by validation R^2 is chosen (near-constant rule first), and the tuning rows record the
    trigger and the first pass.

    Fixed number of optimiser steps (pre-committed 2026-12-18, CLAUDE.md): n_steps = n_epochs x the batches per epoch of
    the December 1989 training part (n_batches). Every fit (refits use the training part only, same seed) takes exactly
    n_steps Adam steps whatever its sample size: epochs are reshuffled as in the tuning and the last one may be partial.
    The December 1989 fit takes n_epochs full epochs, so it reproduces the tuning fit exactly. (Before 2026-12-18 every
    fit took n_epochs epochs, so an expanding-window refit took more steps as its sample grew.)

    Ensemble (pre-committed 2026-12-19, CLAUDE.md): every fit trains N_MEMBERS networks, member k with seed `seed` + k
    (initial weights and batch shuffles; seeds 42-51 in the main run), each with the tuned settings and n_steps; the
    fitted model is the list of members and predict() averages their outputs (in member order). The tuning is
    unchanged (one network, seed 42), so member 0 of the December 1989 fit is the tuned network. save() writes the
    members' state dicts as one list (<setup>_<build>.pt), so sub-ensembles can be formed later without refitting
    (08_seed_check.py halves).
    """
    SIZES = {"nn1": (32,), "nn2": (32, 16), "nn3": (32, 16, 8)}
    LEARNING_RATES = [0.001, 0.01]
    L1_PENALTIES = [1e-5, 1e-4, 1e-3]
    BATCH_SIZE = 10_000
    MAX_EPOCHS, PATIENCE = 100, 5
    LR_FACTOR_ONE_EPOCH, LR_FACTOR_AT_CAP = 0.1, 10
    ZERO_INIT_OUTPUT = True
    N_MEMBERS = 10  # ensemble members per fit (seeds seed .. seed + 9)
    NUM_THREADS = 8  # deterministic results at a fixed thread count
    PREDICT_CHUNK = 200_000

    def __init__(self, size="nn1"):
        self.name = size
        self.hidden = tuple(self.SIZES[size])

    def _torch(self):
        import torch
        torch.set_num_threads(self.NUM_THREADS)
        torch.use_deterministic_algorithms(True)
        return torch

    def _network(self, torch, n_inputs, seed):
        torch.manual_seed(seed)
        layers, n_in = [], n_inputs
        for h in self.hidden:
            layers += [torch.nn.Linear(n_in, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU()]
            n_in = h
        output = torch.nn.Linear(n_in, 1)
        if self.ZERO_INIT_OUTPUT:
            torch.nn.init.zeros_(output.weight)
            torch.nn.init.zeros_(output.bias)
        layers.append(output)
        return torch.nn.Sequential(*layers)

    def n_batches(self, n_rows):
        """Batches per epoch: the rows are split into ceil(n_rows / BATCH_SIZE) near-equal batches."""
        return max(1, int(np.ceil(n_rows / self.BATCH_SIZE)))

    def _train(self, X, y, learning_rate, l1, seed, epochs, X_va=None, val=None, steps=None):
        """Train for `epochs` epochs, or, with `steps`, for exactly that many optimiser steps (epochs reshuffled as
        usual, the last one possibly partial; no validation). With X_va and val, early stopping on val["r2"]. Returns
        (net, best epoch, best validation R^2, validation predictions at the best epoch). A non-finite validation R^2
        (NaN, e.g. diverged weights) counts as worse than any finite one; if no epoch has a finite value, the best epoch
        is 0 (grid() skips the point)."""
        import copy
        torch = self._torch()
        net = self._network(torch, X.shape[1], seed)
        Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).unsqueeze(1)
        gen = torch.Generator().manual_seed(seed)
        opt = torch.optim.Adam(net.parameters(), lr=learning_rate)
        weights = [m.weight for m in net if isinstance(m, torch.nn.Linear)]
        n_batches = self.n_batches(len(X))
        check(steps is None or (val is None and steps >= 1), "steps: a positive count, without early stopping")
        best = (-np.inf, 0, None, None)  # val R^2, epoch, state, validation predictions
        done = 0  # optimiser steps taken
        n_epochs = epochs if steps is None else -(-steps // n_batches)  # epochs started (the last may be partial)
        for epoch in range(1, n_epochs + 1):
            net.train()
            for idx in torch.tensor_split(torch.randperm(len(X), generator=gen), n_batches):
                if steps is not None and done >= steps:
                    break
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(net(Xt[idx]), yt[idx]) + l1 * sum(w.abs().sum() for w in weights)
                loss.backward()
                opt.step()
                done += 1
            if val is not None:
                f = self.predict(net, X_va)
                r2 = val["r2"](f)
                if np.isfinite(r2) and r2 > best[0]:
                    best = (r2, epoch, copy.deepcopy(net.state_dict()), f)
                elif epoch - best[1] >= self.PATIENCE:
                    break
        if val is not None:
            if best[2] is None:  # no finite validation R^2 at any epoch
                net.eval()
                return net, 0, np.nan, None
            net.load_state_dict(best[2])
            net.eval()
            return net, best[1], best[0], best[3]
        check(steps is None or done == steps, f"took {done} optimiser steps, expected {steps}")
        net.eval()
        return net, epochs, np.nan, None

    def grid(self, X_tr, y_tr, X_va, y_va, learning_rates, seed, val):
        """Every grid point; a point whose validation R^2 is never finite is kept in the log with `skipped` set and
        left out of the choice (choose_nn)."""
        rows = []
        for lr in learning_rates:
            for l1 in self.L1_PENALTIES:
                net, n_epochs, r2, f = self._train(X_tr, y_tr, lr, l1, seed, self.MAX_EPOCHS, X_va, val)
                if f is None:
                    print(f"  WARNING: {self.name} grid point learning_rate {lr:g}, l1 {l1:g}: validation R^2 never "
                          "finite; skipped", flush=True)
                    rows.append({"learning_rate": lr, "l1": l1, "n_epochs": 0, "val_r2": np.nan, "min_distinct": 0,
                                 "at_cap": False, "n_nonzero": self.n_nonzero(net),
                                 "skipped": "validation R^2 never finite"})
                    continue
                rows.append({"learning_rate": lr, "l1": l1, "n_epochs": n_epochs, "val_r2": val["r2"](f),
                             "min_distinct": val["min_distinct"](f), "at_cap": n_epochs >= self.MAX_EPOCHS,
                             "n_nonzero": self.n_nonzero(net), "skipped": ""})
        return rows

    def choose_nn(self, rows):
        """choose() over the points not skipped; skipped points are marked not chosen and not passing."""
        live = [r for r in rows if not r["skipped"]]
        if not live:
            raise AssertionError(f"{self.name}: no grid point has a finite validation R^2 at any epoch "
                                 f"({len(rows)} points, all skipped); nothing to choose")
        best = choose(live)
        for r in rows:
            if r["skipped"]:
                r.update({"passes_near_constant": False, "chosen": False,
                          "near_constant_rule_failed": live[0]["near_constant_rule_failed"]})
        return best

    def tune(self, X_tr, y_tr, X_va, y_va, seed, val):
        """y_tr, y_va: month-demeaned targets; val: validation_scorer (R^2 as reported, distinct values).
        Near-constant rule first (choose), then the epoch edge rule on the chosen point."""
        rows = self.grid(X_tr, y_tr, X_va, y_va, self.LEARNING_RATES, seed, val)
        best = self.choose_nn(rows)
        nb = self.n_batches(len(X_tr))  # batches per epoch of this (the December 1989) training part
        rule = ""
        if best["n_epochs"] <= 1 or best["n_epochs"] >= self.MAX_EPOCHS:
            factor = self.LR_FACTOR_ONE_EPOCH if best["n_epochs"] <= 1 else self.LR_FACTOR_AT_CAP
            lrs = [float(f"{lr * factor:.6g}") for lr in self.LEARNING_RATES]
            rule = (f"triggered: chosen point (learning_rate {best['learning_rate']:g}, l1 {best['l1']:g}) had best "
                    f"epoch {best['n_epochs']}; retuned at learning rates {', '.join(f'{lr:g}' for lr in lrs)}")
            first = json.dumps([[r["learning_rate"], r["l1"], r["n_epochs"], round(r["val_r2"], 8), r["min_distinct"],
                                 r["chosen"]] for r in rows])
            rows = self.grid(X_tr, y_tr, X_va, y_va, lrs, seed, val)
            for r in rows:
                r["first_pass"] = first
            best = self.choose_nn(rows)
        for r in rows:
            r["rule"] = rule
            r["n_steps"] = int(r["n_epochs"]) * nb
        return {k: best[k] for k in ("learning_rate", "l1", "n_epochs", "n_steps")}, rows

    def fit(self, X, y, settings, seed):
        """The ensemble: N_MEMBERS networks (seeds seed .. seed + N_MEMBERS - 1), each exactly settings["n_steps"]
        optimiser steps; returns the list of members. Settings without n_steps (before 2026-12-18, e.g. the
        12_nn_timing.py probe) train one network for n_epochs epochs."""
        if "n_steps" in settings:
            return [self._train(X, y, settings["learning_rate"], settings["l1"], seed + k, None,
                                steps=int(settings["n_steps"]))[0] for k in range(self.N_MEMBERS)]
        return self._train(X, y, settings["learning_rate"], settings["l1"], seed, settings["n_epochs"])[0]

    def predict(self, model, X):
        """One network's output, or for an ensemble (a list of networks) the mean of the members' outputs."""
        if isinstance(model, list):
            return np.mean(np.stack([self.predict(m, X) for m in model]), axis=0)
        torch = self._torch()
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), self.PREDICT_CHUNK):
                xb = torch.from_numpy(np.ascontiguousarray(X[i:i + self.PREDICT_CHUNK], dtype=np.float32))
                out.append(model(xb).squeeze(1).numpy().astype(np.float64))
        return np.concatenate(out)

    def n_nonzero(self, model):
        """Characteristics with a nonzero first-layer weight (with an L1 penalty and Adam, usually all; an ensemble:
        in any member)."""
        members = model if isinstance(model, list) else [model]
        used = sum(m[0].weight.detach().abs().sum(0) for m in members)
        return int((used > 0).sum())

    def save(self, model, path, chars):
        """An ensemble: the list of the members' state dicts, in member order; one network: its state dict."""
        import torch
        state = [m.state_dict() for m in model] if isinstance(model, list) else model.state_dict()
        torch.save(state, path.with_suffix(".pt"))


MODELS = {"enet": ElasticNet, "lgbm": LightGBM,
          **{size: (lambda size=size: NeuralNet(size)) for size in NeuralNet.SIZES}}


def load_data(panel, chars):
    """Model inputs from the panel, sorted by (eom, id); every row labelled by its return month."""
    df = pd.read_parquet(panel, columns=["id", "eom", "ret_exc_lead1m"] + chars)
    df["eom"] = pd.to_datetime(df["eom"])
    df = df.sort_values(["eom", "id"], ignore_index=True)
    df["ret_month"] = df["eom"] + pd.offsets.MonthEnd(1)
    m_idx = month_index(df["ret_month"])
    # training target: minus the month's cross-sectional mean over universe rows with a target
    y_dm = df["ret_exc_lead1m"] - df.groupby("eom")["ret_exc_lead1m"].transform("mean")
    data = {"X": df[chars].to_numpy(np.float64), "y": df["ret_exc_lead1m"].to_numpy(np.float64),
            "y_dm": y_dm.to_numpy(np.float64),
            "has_y": df["ret_exc_lead1m"].notna().to_numpy(), "m_idx": m_idx, "first_idx": int(m_idx.min()),
            "ret_year": df["ret_month"].dt.year.to_numpy(), "id": df["id"].to_numpy(), "eom": df["eom"].to_numpy(),
            "ret_month": df["ret_month"].to_numpy(), "chars": chars}
    return data, df


# ---------------------------------------------------------------- cache provenance

MANIFEST_KEYS = ["model", "window", "val_share", "test_start", "test_end", "panel_sha256", "characteristics",
                 "model_grid", "seed", "packages", "training_code_sha256", "fixed_settings"]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def git_version():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "HEAD") or "unknown", bool(run("status", "--porcelain", "src"))


PROTOCOL_CONSTANTS = ("MIN_DISTINCT", "SEED")  # module-level constants that shape the predictions


def training_code_sha256(model, override=None):
    """Hash of the source of everything that turns the panel into predictions: the model class, the
    data, window and prediction code, the protocol helpers (demeaning, validation scorer,
    near-constant rule) and PROTOCOL_CONSTANTS (override: replace some, for the self-check)."""
    cls = vars(type(model))
    parts = [inspect.getsource(f) for f in [v for v in cls.values() if inspect.isfunction(v)]
             + [load_data, run_setup, r2_oos, month_index, window_label, setup_name,
                demean_by_month, distinct_per_month, validation_scorer, choose]]
    parts.append(repr(sorted((k, v) for k, v in cls.items() if k.isupper() or k == "name")))
    consts = {k: globals()[k] for k in PROTOCOL_CONSTANTS} | (override or {})
    parts.append(repr(sorted(consts.items())))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def expected_manifest(model, run, window, val, fixed_settings=None):
    """The fields a reusable predictions file must match (MANIFEST_KEYS)."""
    import sklearn
    return {"model": model.name, "window": window_label(window), "val_share": round(val, 4),
            "test_start": run["test_start"], "test_end": run["test_end"], "panel_sha256": run["panel_sha256"],
            "characteristics": run["chars"],
            "model_grid": {k: v for k, v in vars(type(model)).items() if k.isupper()}, "seed": SEED,
            "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                         **({"lightgbm": __import__("lightgbm").__version__} if model.name == "lgbm" else {}),
                         **({"torch": __import__("torch").__version__} if model.name in NeuralNet.SIZES else {})},
            "training_code_sha256": run["code_sha256"], "fixed_settings": fixed_settings}


def manifest_path(path):
    return path.with_name(path.stem + ".manifest.json")


def manifest_differences(path, expected):
    mpath = manifest_path(path)
    if not mpath.exists():
        return ["no manifest"]
    saved = json.loads(mpath.read_text())
    expected = json.loads(json.dumps(expected))  # same types as a saved manifest (tuples -> lists)
    diffs = []
    for k in MANIFEST_KEYS:
        a, b = saved.get(k), expected.get(k)
        if a != b:
            show = lambda x: (f"{len(x)} items" if isinstance(x, list) and len(x) > 5 else
                              (x[:12] + "..." if isinstance(x, str) and len(x) > 20 else x))
            diffs.append(f"{k}: saved {show(a)}, now {show(b)}")
    return diffs


def write_manifest(path, expected, preds, run):
    m = dict(expected)
    m.update({"file": path.name, "tuned_settings": json.loads(preds["settings"].iloc[0]),
              "git_commit": run["git_commit"], "git_dirty_src": run["git_dirty"], "panel_path": run["panel"],
              "created": datetime.now().isoformat(timespec="seconds"), "rows": len(preds)})
    manifest_path(path).write_text(json.dumps(m, indent=1) + "\n")


def check_predictions(preds, data, test_start, test_end, name):
    """Every test month present with every panel row; build years as designed; one set of settings."""
    rows = pd.Series(1, index=pd.to_datetime(data["ret_month"])).groupby(level=0).size()
    rm = pd.to_datetime(preds["ret_month"])
    year = rm.dt.year

    def covers(sel, first_year, label):
        want = rows[(rows.index.year >= first_year) & (rows.index.year <= test_end)]
        got = rm[sel].value_counts().sort_index()
        check(got.index.equals(want.index), f"{name} {label}: test months missing or extra "
              f"({len(got)} months, expected {len(want)}: {want.index[0]:%Y-%m} to {want.index[-1]:%Y-%m})")
        check((got == want).all(), f"{name} {label}: some months lack panel rows")

    once = preds["freq"] == "once"
    covers(once, test_start, "once")
    check((preds.loc[once, "build_year"] == test_start - 1).all(),
          f"{name} once: not all predictions from the December {test_start - 1} fit")
    y0 = (preds["freq"] == "yearly") & (preds["age"] == 0)
    covers(y0, test_start, "yearly age 0")
    check((preds.loc[y0, "build_year"] == year[y0] - 1).all(), f"{name} yearly: age-0 build year is not the previous December")
    y1 = (preds["freq"] == "yearly") & (preds["age"] == 1)
    if test_end > test_start:
        covers(y1, test_start + 1, "yearly age 1")
    check((preds.loc[y1, "build_year"] == year[y1] - 2).all(), f"{name} yearly: age-1 build year is not two Decembers back")
    check(preds["settings"].nunique() == 1, f"{name}: settings change across fits")


def load_or_fit(path, expected, refit, run, data, fit):
    """Reuse a predictions file if its manifest matches; otherwise stop, or refit with --refit."""
    name = path.stem
    if path.exists():
        diffs = manifest_differences(path, expected)
        if not diffs:
            preds = pd.read_parquet(path)
            preds["eom"] = pd.to_datetime(preds["eom"])
            check_predictions(preds, data, run["test_start"], run["test_end"], name)
            print(f"{name}: predictions exist and match this run (manifest and coverage checked), evaluating only")
            return preds
        if not refit:
            sys.exit(f"{path} does not match this run:\n  " + "\n  ".join(diffs)
                     + "\nRefit with --refit (overwrites it), or use another --out directory.")
        print(f"{name}: refitting (--refit), the saved file differs: " + "; ".join(diffs), flush=True)
    preds = fit()
    check_predictions(preds, data, run["test_start"], run["test_end"], name)
    preds.to_parquet(path, index=False)
    write_manifest(path, expected, preds, run)
    return preds


def merge_table(path, new, keys):
    """Replace the rows of the refit setups in an existing table; keep the others."""
    if path.exists():
        old = pd.read_csv(path)
        done = set(map(tuple, new[keys].round(4).astype(str).to_numpy()))
        keep = ~old[keys].round(4).astype(str).apply(tuple, axis=1).isin(done)
        new = pd.concat([old[keep], new], ignore_index=True)
    return new


def window_label(window):
    return "expanding" if window == "expanding" else f"{window}y"


def setup_name(window, val):
    return f"{window_label(window)}_val{round(val * 100)}"


def month_index(dates):
    return (dates.dt.year * 12 + dates.dt.month - 1).to_numpy()


def run_setup(model, data, window, val, builds, test_end, out, cache, fit_log, tuning_log, fixed_settings=None, tag=""):
    """Fit one (window, validation share) over all build years; returns its predictions.

    fixed_settings: use these settings instead of tuning (diagnostic refits, saved with tag).
    Models are fit and tuned on the month-demeaned target (y_dm). Predictions: the model's output
    minus its mean within each month (over all universe rows, known at t), plus c = the average raw
    return of the build's training rows (known at the build date).
    """
    X, y, y_dm, has_y, m_idx, ret_year, first_idx = (
        data[k] for k in ("X", "y", "y_dm", "has_y", "m_idx", "ret_year", "first_idx"))
    name = setup_name(window, val) + tag
    model_dir = out / "models" / model.name / ("diagnostic" if fixed_settings is not None else "")
    settings, parts = fixed_settings, []
    for b in builds:
        t0 = time.time()
        lo = first_idx if window == "expanding" else (b + 1 - int(window)) * 12
        hi = b * 12 + 11
        check(lo >= first_idx, f"{name}: window for build {b} starts before the data")
        n_val = int(np.floor(val * (hi - lo + 1) + 0.5))
        split = hi - n_val
        tr = has_y & (m_idx >= lo) & (m_idx <= split)
        va = has_y & (m_idx > split) & (m_idx <= hi)
        check(m_idx[tr | va].max() <= hi, "look-ahead: a training return after the build month")
        c = float(y[tr].mean())

        if settings is None:
            key = ("tune", lo, split, hi)
            if key not in cache:
                cache[key] = model.tune(X[tr], y_dm[tr], X[va], y_dm[va], SEED, validation_scorer(y[va], m_idx[va], c))
            settings, rows = cache[key]
            tuning_log += [{"window": window_label(window), "val_share": val, **r} for r in rows]
        key = ("fit", lo, split, hi, json.dumps(settings, sort_keys=True))
        if key not in cache:
            cache[key] = model.fit(X[tr], y_dm[tr], settings, SEED)
        fitted = cache[key]
        model.save(fitted, model_dir / f"{name}_{b}", data["chars"])

        raw = model.predict(fitted, X)
        pred = (demean_by_month(raw, m_idx) + c).astype("float32")
        test0 = ret_year == b + 1
        dist = distinct_per_month(pred[test0], m_idx[test0]) if test0.any() else np.array([0])
        settings_json = json.dumps(settings, sort_keys=True)

        def frame(sel, freq):
            return pd.DataFrame({"id": data["id"][sel], "eom": data["eom"][sel], "ret_month": data["ret_month"][sel],
                                 "pred": pred[sel], "model": model.name, "window": window_label(window),
                                 "val_share": val, "freq": freq, "build_year": b,
                                 "age": (ret_year[sel] - b - 1).astype("int16"), "settings": settings_json, "seed": SEED})

        for age in (0, 1):
            if b + 1 + age <= test_end:
                parts.append(frame(ret_year == b + 1 + age, "yearly"))
        if b == builds[0]:
            parts.append(frame((ret_year > b) & (ret_year <= test_end), "once"))
        fit_log.append({"window": window_label(window), "val_share": val, "build_year": b,
                        "train_months": split - lo + 1, "val_months": n_val, "n_train": int(tr.sum()), "n_val": int(va.sum()),
                        # validation R^2 as in the tuning: output demeaned over the validation rows, plus c
                        "val_r2": validation_scorer(y[va], m_idx[va], c)["r2"](raw[va]),
                        "n_nonzero": model.n_nonzero(fitted), "constant": c, "constant_fit": bool(np.ptp(raw) == 0),
                        "distinct_test_median": float(np.median(dist)), "distinct_test_min": int(dist.min()),
                        "seconds": time.time() - t0})
        f = fit_log[-1]
        print(f"  {name} build {b}: train {f['train_months']} months ({f['n_train']:,} rows), val {n_val} months, "
              f"val R2 {f['val_r2']:.4f}, {f['n_nonzero']} nonzero, distinct preds/month in {b + 1} "
              f"min {f['distinct_test_min']}, {f['seconds']:.1f}s", flush=True)
    return pd.concat(parts, ignore_index=True)


def evaluate(p04, pf_panel, preds, target, model_name, name, freq, out):
    """R^2 (r2_cs: cross-sectional, the main R^2; oos_r2: Gu, Kelly & Xiu, secondary), rank IC and the long-short
    portfolio of one setup's predictions."""
    p = preds[preds["freq"] == freq]
    if freq == "yearly":
        p = p[p["age"] == 0]
    p = p.merge(target, on=["id", "eom"], how="left")
    ok = p["ret_exc_lead1m"].notna()
    y, f = p.loc[ok, "ret_exc_lead1m"].to_numpy(float), p.loc[ok, "pred"].to_numpy(float)
    ic = p[ok].groupby("ret_month")[["pred", "ret_exc_lead1m"]].apply(
        lambda g: g["pred"].rank().corr(g["ret_exc_lead1m"].rank()))
    monthly, hold = p04.portfolio(p[["id", "eom", "pred"]], pf_panel)
    stem = out / "portfolios" / f"{model_name}_{name}_{freq}"
    monthly.to_parquet(f"{stem}_monthly.parquet")
    hold.to_parquet(f"{stem}_holdings.parquet", index=False)
    s, _ = p04.summary(monthly)
    ls = s.loc["long_short"]
    months = month_index(p.loc[ok, "ret_month"])
    return {"months": int(p["ret_month"].nunique()), "r2_cs": r2_cs(y, f, months), "oos_r2": r2_oos(y, f),
            "ic_mean": ic.mean(),
            "ic_t": ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))), "ls_mean": ls["mean"], "ls_sd": ls["sd"],
            "sharpe": ls["sharpe"], "t": ls["t"], "turnover": monthly["turnover"].mean(),
            "first_ret_month": p["ret_month"].min(), "last_ret_month": p["ret_month"].max()}


def cross_fit(model, data, args, builds, out, run):
    """Diagnostic refits: each validation share's training part with each other share's settings."""
    summary = pd.read_csv(out / "tables" / f"05_{model.name}_summary.csv")
    diag = out / "predictions" / model.name / "diagnostic"
    diag.mkdir(parents=True, exist_ok=True)
    (out / "models" / model.name / "diagnostic").mkdir(parents=True, exist_ok=True)
    cache, fit_log = {}, []
    for window in args.windows:
        settings = {}
        for val in args.val:
            rows = summary[(summary["window"] == window_label(window)) & np.isclose(summary["val_share"], val)]
            check(rows["settings"].nunique() == 1, f"no unique tuned settings for {setup_name(window, val)} in the summary")
            settings[val] = json.loads(rows["settings"].iloc[0])
        for val in args.val:
            for other in args.val:
                if other == val:
                    continue
                tag = f"_set{round(other * 100)}"
                path = diag / f"{setup_name(window, val)}{tag}.parquet"

                def fit():
                    print(f"{setup_name(window, val)}{tag}: training part of {val:.0%}, settings tuned with {other:.0%}",
                          flush=True)
                    n_log = len(fit_log)
                    p = run_setup(model, data, window, val, builds, args.test_end, out, cache, fit_log, [],
                                  fixed_settings=settings[other], tag=tag)
                    for row in fit_log[n_log:]:
                        row["settings_from"] = other
                    return p.assign(settings_from=other)

                expected = expected_manifest(model, run, window, val, fixed_settings=settings[other])
                load_or_fit(path, expected, args.refit, run, data, fit)
    if fit_log:
        path = out / "tables" / f"05_{model.name}_crossfit_fits.csv"
        merge_table(path, pd.DataFrame(fit_log), ["window", "val_share", "settings_from"]).to_csv(
            path, index=False, float_format="%.6g")


def importance_table(out, build, windows, vals, top=20):
    """Top characteristics by gain at the first fit, per setup: results/tables/05_lgbm_importance_<build>.csv."""
    rows = []
    for window in windows:
        for val in vals:
            f = out / "models" / "lgbm" / f"{setup_name(window, val)}_{build}.csv"
            if not f.exists():
                continue
            imp = pd.read_csv(f)
            imp["gain_share"] = imp["gain"] / imp["gain"].sum()
            imp = imp.sort_values(["gain", "name"], ascending=[False, True]).head(top)
            rows.append(imp.assign(window=window_label(window), val_share=val, rank=range(1, len(imp) + 1)))
    if rows:
        t = pd.concat(rows)[["window", "val_share", "rank", "name", "gain_share", "split"]]
        t.to_csv(out / "tables" / f"05_lgbm_importance_{build}.csv", index=False, float_format="%.6g")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(MODELS), default="enet")
    parser.add_argument("--windows", nargs="+", default=WINDOWS, choices=WINDOWS)
    parser.add_argument("--val", nargs="+", type=float, default=VAL_SHARES)
    parser.add_argument("--test-start", type=int, default=1990)
    parser.add_argument("--test-end", type=int, default=2025)
    parser.add_argument("--panel", default=str(ROOT / "data" / "panel.parquet"))
    parser.add_argument("--clean", default=str(ROOT / "data" / "clean.parquet"), help="for the portfolio distress flag")
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--cross-fit", action="store_true", help="diagnostic refits with another share's settings")
    parser.add_argument("--refit", action="store_true", help="refit and overwrite predictions whose manifest differs")
    args = parser.parse_args()
    t_start = time.time()
    model = MODELS[args.model]()
    out = Path(args.out)
    for sub in ("predictions/" + model.name, "models/" + model.name, "portfolios", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    chars = [l.strip() for l in CHARS_153_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
    data, df = load_data(args.panel, chars)
    target = df[["id", "eom", "ret_exc_lead1m"]]
    commit, dirty = git_version()
    run = {"test_start": args.test_start, "test_end": args.test_end, "panel_sha256": file_sha256(args.panel),
           "chars": chars, "code_sha256": training_code_sha256(model), "git_commit": commit, "git_dirty": dirty,
           "panel": str(args.panel)}
    check(all(training_code_sha256(model, {k: globals()[k] + 1}) != run["code_sha256"] for k in PROTOCOL_CONSTANTS),
          "self-check: the training-code hash ignores a protocol constant")
    print(f"Panel: {len(df):,} rows, return months {df['ret_month'].min():%Y-%m} to {df['ret_month'].max():%Y-%m}; "
          f"model {model.name}; test years {args.test_start}-{args.test_end}")
    print(f"Provenance: panel sha256 {run['panel_sha256'][:12]}..., training code sha256 {run['code_sha256'][:12]}..., "
          f"git {commit[:7]}{' (src has uncommitted changes)' if dirty else ''}")

    builds = list(range(args.test_start - 1, args.test_end))
    if args.cross_fit:
        cross_fit(model, data, args, builds, out, run)
        print(f"Cross-fits done in {time.time() - t_start:,.0f}s")
        return
    p04 = load_src("04_portfolios")
    pf_panel = p04.load_panel(args.panel, args.clean)
    cache, fit_log, tuning_log, summary = {}, [], [], []
    once_preds = {}
    for window in args.windows:
        for val in args.val:
            name = setup_name(window, val)
            path = out / "predictions" / model.name / f"{name}.parquet"

            def fit():
                print(f"{name}: fitting {len(builds)} build years", flush=True)
                return run_setup(model, data, window, val, builds, args.test_end, out, cache, fit_log, tuning_log)

            preds = load_or_fit(path, expected_manifest(model, run, window, val), args.refit, run, data, fit)
            first = preds[preds["build_year"] == builds[0]].iloc[0]
            constant = preds.groupby(["freq", "build_year"])["pred"].nunique().eq(1)
            for freq in ("once", "yearly"):
                row = {"model": model.name, **({"status": p04.RESULT_STATUS} if p04.RESULT_STATUS else {}),
                       "window": window_label(window), "val_share": val,
                       "freq": freq,
                       "n_fits": 1 if freq == "once" else preds["build_year"].nunique(), "settings": first["settings"],
                       "constant_fits": int(constant.loc[freq].sum())}
                row.update(evaluate(p04, pf_panel, preds, target, model.name, name, freq, out))
                p = preds[(preds["freq"] == freq) & ((preds["age"] == 0) if freq == "yearly" else True)]
                row["pred_sd"] = p["pred"].std()  # pooled over the test months
                row["pred_sd_cs"] = p.groupby("ret_month")["pred"].std().mean()  # average cross-sectional sd
                dist = p.groupby("ret_month")["pred"].nunique()  # distinct predictions per test month
                row["distinct_median"], row["distinct_min"] = float(dist.median()), int(dist.min())
                summary.append(row)
            once = preds[preds["freq"] == "once"].sort_values(["eom", "id"])
            once_preds[(window_label(window), val)] = once["pred"].to_numpy()

    summary = pd.DataFrame(summary)
    summary["note"] = np.where(summary["constant_fits"] > 0,
                               summary["constant_fits"].astype(str) + " fit(s) predict a constant; ", "")
    for val in args.val:
        a, b = once_preds.get(("15y", val)), once_preds.get(("expanding", val))
        if a is not None and b is not None and np.array_equal(a, b):
            summary.loc[(summary["freq"] == "once") & (summary["val_share"] == val)
                        & summary["window"].isin(["15y", "expanding"]), "note"] += "15y = expanding (same Dec 1989 fit)"
    tables = out / "tables"
    if fit_log:
        for kind, log in (("fits", fit_log), ("tuning", tuning_log)):
            path = tables / f"05_{model.name}_{kind}.csv"
            merge_table(path, pd.DataFrame(log), ["window", "val_share"]).to_csv(path, index=False, float_format="%.6g")
    # near-constant rule per setup, from the tuning table (grid points failing it; fallback used)
    tun = pd.read_csv(tables / f"05_{model.name}_tuning.csv")
    tun["val_share"] = tun["val_share"].round(4)
    nc = tun.groupby(["window", "val_share"]).agg(grid_points=("val_r2", "size"),
                                                   grid_failed_near_constant=("passes_near_constant", lambda x: int((~x.astype(bool)).sum())),
                                                   near_constant_rule_failed=("near_constant_rule_failed", "any")).reset_index()
    summary["val_share"] = summary["val_share"].round(4)
    summary = summary.merge(nc, on=["window", "val_share"], how="left")
    # a fit predicting a constant (no grid choice to fall back on) also marks the setup
    summary["near_constant_rule_failed"] = (summary["near_constant_rule_failed"].fillna(False).astype(bool)
                                            | (summary["constant_fits"] > 0))
    summary.loc[summary["near_constant_rule_failed"], "note"] += "near-constant rule failed (fallback or constant fit); "
    summary.to_csv(tables / f"05_{model.name}_summary.csv", index=False, float_format="%.6g")

    if model.name == "lgbm":
        importance_table(out, builds[0], args.windows, args.val)

    s0 = summary.iloc[0]
    print(f"\nSummary{f' ({p04.RESULT_STATUS})' if p04.RESULT_STATUS else ''}, return months {s0['first_ret_month']:%Y-%m} to {s0['last_ret_month']:%Y-%m}; "
          "long-short decile portfolio, capped value weights, missing returns = 0")
    print(f"  {'window':<10}{'freq':<7}{'val':>4} {'settings':<34}{'R2 cs':>8}{'R2 gkx':>8}{'IC':>7}{'IC t':>6}"
          f"{'LS mean':>8}{'Sharpe':>7}{'t':>6}{'turnover':>9}{'pred sd':>9}{'dist md':>8}{'min':>6}{'fail':>8}  note")
    for r in summary.itertuples():
        st = ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in json.loads(r.settings).items())
        print(f"  {r.window:<10}{r.freq:<7}{r.val_share:>4.2f} {st:<34}"
              f"{r.r2_cs:>8.2%}{r.oos_r2:>8.2%}{r.ic_mean:>7.3f}{r.ic_t:>6.1f}{r.ls_mean:>8.2%}{r.sharpe:>7.2f}{r.t:>6.2f}{r.turnover:>9.0%}"
              f"{r.pred_sd_cs:>9.4f}{r.distinct_median:>8.0f}{r.distinct_min:>6}{r.grid_failed_near_constant:>4.0f}/{r.grid_points:<3.0f}  {r.note}")
    print("  pred sd: average cross-sectional standard deviation of the predictions; distinct: distinct predictions per "
          f"test month (median, min); last: grid points failing the near-constant rule (< {MIN_DISTINCT} distinct "
          "validation predictions in a month) / grid points")
    print(f"\nSaved {tables}/05_{model.name}_summary.csv; done in {time.time() - t_start:,.0f}s")


if __name__ == "__main__":
    main()
