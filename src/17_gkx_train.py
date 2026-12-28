"""Step 17: Gu, Kelly & Xiu (2020) replication, ENet+H and GBRT+H on the all-stock panel (16_gkx_panel.py).

Usage:
    python src/17_gkx_train.py --model enet_h|gbrt_h [--panel data/gkx_panel.parquet] [--out results]
                               [--test-start 1987] [--test-end 2016] [--universe all|top1000] [--refit]
                               [--jobs N] [--threads T]
    python src/17_gkx_train.py --model gbrt_h --demean-target             (month-label sensitivity, gbrt_h_dm)
    python src/17_gkx_train.py --model gbrt_h --fixed-ties --panel data/gkx_panel_tf.parquet   (sensitivity gbrt_h_tf)
    python src/17_gkx_train.py --model enet_h|gbrt_h --probe 2015     (timing of one build; writes nothing)
    python src/17_gkx_train.py --self-test [--panel data/test_run/current/gkx_test_panel.parquet]

Design (pre-committed in CLAUDE.md, "GKX replication", 2026-12-22, corrected 2026-12-26: v2; GKX pages in brackets):
  - Builds in December b = test_start - 1 ... test_end - 1, each predicting the 12 return months of b + 1.
    Training: return months from the first in the panel (February 1960) to December b - 12 (expanding);
    validation: January b - 11 to December b (12 years, rolling) [p. 2249; IA App. D]. Every return used is realised
    by December b.
  - Target: the raw excess return ret_exc_lead1m (no demeaning). Rows without a target are dropped from training and
    validation; every row of the test year is predicted.
    Sensitivity --demean-target (gbrt_h_dm; pre-committed 2026-12-27): the target minus its month's mean over all rows with a
    target, everywhere (training, validation, xi). The predictions are the raw output and carry no month level.
    Sensitivity --fixed-ties (gbrt_h_tf; pre-committed 2026-12-28): the raw target, on the panel of 16 --fix-ties.
  - Features: the 153 transformed characteristics and the sic2_XX dummies of the panel.
  - Tuned at every build on that build's validation window; the chosen model is the training-only fit [p. 2232].
    Criterion (v2): the objective function on the validation forecast errors [sec. 1.1, p. 2232], for the +H models the
    mean Huber loss H(y - f; xi), without penalty terms, xi from the build's training rows. It chooses the grid point
    and, for GBRT+H, the number of trees. (v1 used the validation MSE.)
    No near-constant or edge rule (ours, not GKX's).
  - Squared-error sensitivity: the same fits with the choices the validation MSE would make (= the largest validation
    R^2 without demeaning, 05_train.r2_oos), stored in the same pass under the name <model>_sqval. Never the main result.
  - Huber xi = the 99.9% quantile of |excess return| over the build's training rows [IA Table A.5].
  ENet+H: GKX's objective, in GKX's units (no conversion):
      F(b, theta) = (1/n) sum H(y - b - X theta; xi) + lam (1 - rho) |theta|_1 + 1/2 lam rho |theta|_2^2,
      H(x) = x^2 if |x| <= xi else 2 xi |x| - xi^2 (eqs. 6, 8); rho = 0.5; unpenalised intercept b;
      lam on LAMBDAS (31 log-spaced points, 1e-1 down to 1e-4, warm starts).
    Solver: majorize-minimize. At residuals r0, H(r) <= w r^2 + const with w = 1 if |r0| <= xi else xi / |r0|, so each
    step minimises (1/n) sum w r^2 + penalty: coordinate descent on Q = (2/n) Xc' W Xc, q = (2/n) Xc' W yc (weighted
    centring handles the intercept). The Gram matrix X'X is computed once per build; only the few rows outside xi
    change it. Steps repeat until F changes by less than MM_TOL (relative); F never increases (checked).
    (Equivalent scikit-learn scale: alpha = lam / 2, l1_ratio = 1 - rho; used only in the self-test.)
  GBRT+H: LightGBM, objective huber (alpha = xi; gradient = the residual clipped at xi, hessian 1, the usual L2
    boosting convention of Buhlmann & Hothorn 2007, which GKX follow), max_depth L, num_leaves 2^L, learning rate nu,
    boost_from_average false (GKX start at 0), no bagging, no feature subsampling, no L1/L2, min leaf size 1,
    255-bin histograms, deterministic, NUM_THREADS threads, seed 42. Grid L in {1, 2} x nu in {0.01, 0.1}: each point
    grows MAX_TREES trees on the training rows; its number of trees is the iteration with the lowest validation loss
    (criterion above) in 1..MAX_TREES (no patience); the point with the lowest loss is chosen, and the model is that fit
    cut at that iteration.
  Importance: GBRT+H gain shares; ENet+H coefficients, raw and standardised (coef x sd(x) / sd(y), training rows).
  Missing group (GBRT+H; the fill value is 0 for all 153 characteristics), per characteristic:
    - zero_gain_share_ub: gain share of all splits between 0 and its nearest training values. An UPPER BOUND on the gain
      from the missing group: a split just below 0 also separates negative from positive ranks, with the missing rows on
      one side; zero_splits_below / _above count the splits on each side.
    - missing_excess: how far the prediction at x = 0 lies outside the range of the predictions at the nearest training
      values below and above 0 (other features as they are), root mean square over all test rows (0 for rows with x != 0)
      relative to the sd of the test predictions. It is 0 when the missing rows are only grouped with one of their
      neighbours. A characteristic without values on one side of 0 has one neighbour: its excess is the whole jump, and
      real zeros count too.

--jobs N fits N builds at a time in forked processes that share the one panel in memory (builds are independent, each
writes its own checkpoint); --threads T sets the threads per process (BLAS, LightGBM). Speed only: LightGBM's
deterministic mode gives the same trees for any number of threads (checked in the self-test, 8 against 3).

Outputs (predictions carry PERMNOs: ignored folders only):
  results/predictions/gkx/<model>.parquet (+ .manifest.json): id, eom, ret_month, pred, build_year
  results/predictions/gkx/<model>_builds/: per-build checkpoints (a rerun with the same manifest resumes)
  results/models/gkx/<model>_<b>.{csv,txt}: coefficients / LightGBM model
  results/tables/gkx_<model>_{tuning,fits,importance}.csv (aggregates; the tuning table holds both criteria:
  chosen = Huber, chosen_sq = squared error)
  The same files with <model>_sqval for the squared-error sensitivity (no separate tuning table).
"""

import argparse
import concurrent.futures
import hashlib
import importlib.util
import inspect
import json
import multiprocessing
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CHARS_153_FILE = ROOT / "src" / "characteristics_153.txt"
SEED = 42
XI_QUANTILE = 0.999
CRITERIA = {"": "validation Huber loss", "_sqval": "validation squared error (sensitivity)"}


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T05 = load_src("05_train")


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def huber(r, xi):
    a = np.abs(r)
    with np.errstate(invalid="ignore"):  # xi = inf (squared loss, self-test): the unused branch is nan
        return np.where(a <= xi, r * r, 2 * xi * a - xi * xi)


def huber_r2(y, f, xi):
    """1 - sum H(y - f; xi) / sum H(y; xi): largest where the validation Huber loss is lowest."""
    return float(1 - huber(y - f, xi).sum() / huber(y, xi).sum())


def sd_columns(X, chunk=100_000):
    """Standard deviation (ddof 0) of each column of X (float32) in float64, by row chunks."""
    s, q = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for i in range(0, len(X), chunk):
        xc = X[i:i + chunk].astype(np.float64)
        s += xc.sum(axis=0)
        q += np.einsum("ij,ij->j", xc, xc)
    return np.sqrt(np.maximum(q / len(X) - (s / len(X)) ** 2, 0.0))


def xty_chunks(X, v, chunk=100_000):
    """X' v in float64, by row chunks (X float32)."""
    out = np.zeros(X.shape[1])
    for i in range(0, len(X), chunk):
        out += X[i:i + chunk].astype(np.float64).T @ v[i:i + chunk]
    return out


def gram_chunks(X, chunk=100_000):
    G = np.zeros((X.shape[1], X.shape[1]))
    for i in range(0, len(X), chunk):
        xc = X[i:i + chunk].astype(np.float64)
        G += xc.T @ xc
    return G


def xdot_chunks(X, theta, chunk=100_000):
    return np.concatenate([X[i:i + chunk].astype(np.float64) @ theta for i in range(0, len(X), chunk)])


class ENetH:
    """Elastic net with Huber loss in GKX's units (see the module docstring)."""
    name = "enet_h"
    RHO = 0.5
    LAMBDAS = list(np.logspace(-1, -4, 31))
    MM_TOL, MM_MAX = 1e-10, 200
    CD_TOL, CD_MAX = 1e-12, 20_000

    def objective(self, X, y, b, theta, lam, xi):
        r = y - b - xdot_chunks(X, theta)
        return float(huber(r, xi).mean() + lam * (1 - self.RHO) * np.abs(theta).sum()
                     + 0.5 * lam * self.RHO * theta @ theta)

    @staticmethod
    def cd(Q, q, l1, l2, theta, tol, max_sweeps):
        """min 1/2 t'Qt - q't + l1 |t|_1 + l2/2 |t|^2 by cyclic coordinate descent (warm start theta)."""
        theta = theta.copy()
        Qt = Q @ theta
        diag = np.diag(Q)
        p = len(theta)
        for sweep in range(max_sweeps):
            max_step = 0.0
            for j in range(p):
                if diag[j] <= 0:
                    continue
                old = theta[j]
                z = q[j] - Qt[j] + diag[j] * old
                new = np.sign(z) * max(abs(z) - l1, 0.0) / (diag[j] + l2)
                if new != old:
                    Qt += Q[:, j] * (new - old)
                    theta[j] = new
                    max_step = max(max_step, abs(new - old) * np.sqrt(diag[j]))
            if max_step < tol:
                break
        return theta

    def fit_path(self, X, y, xi, G=None, s=None, lambdas=None, verbose=False):
        """Solutions (b, theta, objective, mm steps) for each lam, from the largest down (warm starts)."""
        lambdas = self.LAMBDAS if lambdas is None else lambdas
        n, p = X.shape
        G = gram_chunks(X) if G is None else G
        s = X.sum(axis=0, dtype=np.float64) if s is None else s
        Xty = xty_chunks(X, y)
        theta, b = np.zeros(p), float(np.median(y))
        out = []
        for lam in lambdas:
            F_prev, steps = np.inf, 0
            for steps in range(1, self.MM_MAX + 1):
                r = y - b - xdot_chunks(X, theta)
                F = float(huber(r, xi).mean() + lam * (1 - self.RHO) * np.abs(theta).sum()
                          + 0.5 * lam * self.RHO * theta @ theta)
                check(F <= F_prev * (1 + 1e-9) + 1e-15, f"MM objective increased ({F_prev} -> {F})")
                if F_prev - F <= self.MM_TOL * abs(F):
                    break
                F_prev = F
                out_rows = np.abs(r) > xi
                w_out = xi / np.abs(r[out_rows])
                Xo = X[out_rows].astype(np.float64)
                dw = 1.0 - w_out  # weight reduction of the outside rows
                Gw = G - (Xo * dw[:, None]).T @ Xo
                sw = s - Xo.T @ dw
                W = n - dw.sum()
                Xwy = Xty - Xo.T @ (dw * y[out_rows])
                Wy = y.sum() - (dw * y[out_rows]).sum()
                xbar, ybar = sw / W, Wy / W
                Q = (2.0 / n) * (Gw - np.outer(sw, sw) / W)
                q = (2.0 / n) * (Xwy - sw * ybar)
                theta = self.cd(Q, q, lam * (1 - self.RHO), lam * self.RHO, theta, self.CD_TOL, self.CD_MAX)
                b = float(ybar - xbar @ theta)
            out.append({"lam": float(lam), "b": b, "theta": theta.copy(), "objective": F, "mm_steps": steps})
            if verbose:
                print(f"    lam {lam:.2e}: {int((theta != 0).sum())} nonzero, {steps} MM steps", flush=True)
        return out

    def tune_fit(self, X_tr, y_tr, X_va, y_va, feats, months_va):
        xi = float(np.quantile(np.abs(y_tr), XI_QUANTILE))
        path = self.fit_path(X_tr, y_tr, xi)
        rows = []
        for sol in path:
            f = sol["b"] + xdot_chunks(X_va, sol["theta"])
            rows.append({"lam": sol["lam"], "val_huber": float(huber(y_va - f, xi).mean()),
                         "val_r2_huber": huber_r2(y_va, f, xi), "val_r2": T05.r2_oos(y_va, f),
                         "n_nonzero": int((sol["theta"] != 0).sum()),
                         "n_nonzero_chars": int((sol["theta"][:N_CHARS] != 0).sum()),
                         "min_distinct_val": int(T05.distinct_per_month(f, months_va).min()),
                         "objective": sol["objective"], "mm_steps": sol["mm_steps"]})
        pick = {"": int(np.argmin([r["val_huber"] for r in rows])), "_sqval": int(np.argmax([r["val_r2"] for r in rows]))}
        for k, r in enumerate(rows):
            r["chosen"], r["chosen_sq"] = k == pick[""], k == pick["_sqval"]
        scale = sd_columns(X_tr) / y_tr.std()
        fits = {}
        for sfx, best in pick.items():
            sol = path[best]
            model = {"b": sol["b"], "theta": sol["theta"], "lam": sol["lam"], "xi": xi}
            info = {"xi": xi, "lam": sol["lam"], "at_edge": best in (0, len(rows) - 1),
                    **{c: rows[best][c] for c in ("val_huber", "val_r2_huber", "val_r2")},
                    "n_used": rows[best]["n_nonzero_chars"], "n_used_all": rows[best]["n_nonzero"]}
            fits[sfx] = (model, info, pd.DataFrame({"feature": feats, "coef": sol["theta"],
                                                    "std_coef": sol["theta"] * scale}))
        return fits, rows

    def predict(self, model, X):
        return model["b"] + xdot_chunks(X, model["theta"])

    def save(self, model, path, feats):
        pd.DataFrame({"name": ["intercept", "xi", "lam"] + feats,
                      "value": [model["b"], model["xi"], model["lam"]] + list(model["theta"])}).to_csv(
            path.with_suffix(".csv"), index=False, float_format="%.10g")


class GBRTH:
    """Gradient-boosted trees with Huber loss (LightGBM), see the module docstring."""
    name = "gbrt_h"
    DEPTHS = [1, 2]
    LEARNING_RATES = [0.01, 0.1]
    MAX_TREES = 1000
    NUM_THREADS = 8
    threads = None  # --threads; speed only

    def params(self, depth, lr, xi):
        return {"objective": "huber", "alpha": xi, "max_depth": depth, "num_leaves": 2 ** depth, "learning_rate": lr,
                "boost_from_average": False, "min_data_in_leaf": 1, "min_sum_hessian_in_leaf": 0.0,
                "bagging_fraction": 1.0, "bagging_freq": 0, "feature_fraction": 1.0, "lambda_l1": 0.0, "lambda_l2": 0.0,
                "min_gain_to_split": 0.0, "max_bin": 255, "metric": ["huber", "l2"], "seed": SEED, "deterministic": True,
                "force_col_wise": True, "num_threads": self.threads or self.NUM_THREADS, "verbose": -1}

    def tune_fit(self, X_tr, y_tr, X_va, y_va, feats, months_va):
        import lightgbm as lgb
        xi = float(np.quantile(np.abs(y_tr), XI_QUANTILE))
        sum_y2, mean_h0 = float(np.sum(y_va ** 2)), float(huber(y_va, xi).mean())
        rows, boosters = [], []
        d_tr = None
        for depth in self.DEPTHS:
            for lr in self.LEARNING_RATES:
                p = self.params(depth, lr, xi)
                d_tr = lgb.Dataset(X_tr, y_tr, params=p, free_raw_data=False) if d_tr is None else d_tr
                d_va = lgb.Dataset(X_va, y_va, reference=d_tr, params=p)
                rec = {}
                booster = lgb.train(p, d_tr, num_boost_round=self.MAX_TREES, valid_sets=[d_va], valid_names=["val"],
                                    callbacks=[lgb.record_evaluation(rec)])
                l2 = np.asarray(rec["val"]["l2"])
                hub = 2 * np.asarray(rec["val"]["huber"])  # LightGBM's huber metric is H / 2
                row = {"depth": depth, "learning_rate": lr}
                for tail, loss in (("", hub), ("_sq", l2)):
                    best = int(np.argmin(loss)) + 1
                    f = booster.predict(X_va, num_iteration=best)
                    r2, r2h = T05.r2_oos(y_va, f), huber_r2(y_va, f, xi)
                    check(abs(r2 - (1 - l2[best - 1] * len(y_va) / sum_y2)) < 1e-6, "recorded validation MSE differs")
                    check(abs(r2h - (1 - hub[best - 1] / mean_h0)) < 1e-6, "recorded validation Huber loss differs")
                    row.update({f"n_trees{tail}": best, f"val_huber{tail}": float(huber(y_va - f, xi).mean()),
                                f"val_r2_huber{tail}": r2h, f"val_r2{tail}": r2, f"at_cap{tail}": best >= self.MAX_TREES,
                                f"few_trees{tail}": best < 20,
                                f"n_used{tail}": int((booster.feature_importance("split", iteration=best)[:N_CHARS] > 0).sum()),
                                f"min_distinct_val{tail}": int(T05.distinct_per_month(f, months_va).min())})
                rows.append(row)
                boosters.append(booster)
        pick = {"": int(np.argmin([r["val_huber"] for r in rows])),
                "_sqval": int(np.argmax([r["val_r2_sq"] for r in rows]))}
        for i, r in enumerate(rows):
            r["chosen"], r["chosen_sq"] = i == pick[""], i == pick["_sqval"]
        lo, hi = zero_neighbours(X_tr)
        fits = {}
        for sfx, k in pick.items():
            tail = "_sq" if sfx else ""
            booster, best = boosters[k], rows[k][f"n_trees{tail}"]
            info = {"xi": xi, "depth": rows[k]["depth"], "learning_rate": rows[k]["learning_rate"],
                    **{c: rows[k][f"{c}{tail}"] for c in ("n_trees", "at_cap", "few_trees", "val_huber", "val_r2_huber",
                                                          "val_r2", "n_used")}}
            imp = pd.DataFrame({"feature": feats, "gain": booster.feature_importance("gain", iteration=best),
                                "split": booster.feature_importance("split", iteration=best)})
            imp["gain_share"] = imp["gain"] / max(imp["gain"].sum(), 1e-300)
            imp = imp.merge(zero_split_gain(booster, best, lo, hi, feats), on="feature", how="left")
            fits[sfx] = ({"booster": booster, "n_trees": best, "xi": xi, "zero_neighbours": (lo, hi)}, info, imp)
        return fits, rows

    def predict(self, model, X):
        return model["booster"].predict(X, num_iteration=model["n_trees"])

    def save(self, model, path, feats):
        model["booster"].save_model(str(path.with_suffix(".txt")), num_iteration=model["n_trees"])


def zero_neighbours(X):
    """Per column: the largest value below 0 and the smallest above 0 (-inf / inf if there is none)."""
    lo, hi = np.full(X.shape[1], -np.inf), np.full(X.shape[1], np.inf)
    for a in range(0, X.shape[1], 16):
        blk = X[:, a:a + 16]
        lo[a:a + 16] = np.where(blk < 0, blk, -np.inf).max(axis=0)
        hi[a:a + 16] = np.where(blk > 0, blk, np.inf).min(axis=0)
    return lo, hi


def zero_split_gain(booster, n_trees, lo, hi, feats):
    """Per characteristic: the splits between 0 (the missing-value fill) and its nearest training values lo, hi. Their gain
    share of the model's total gain is an upper bound on the gain from the missing group (see the module docstring)."""
    tdf = booster.trees_to_dataframe()
    tdf = tdf[(tdf["tree_index"] < n_trees) & tdf["split_feature"].notna()]
    total = float(tdf["split_gain"].sum()) or 1e-300
    j_of = {f"Column_{j}": j for j in range(len(feats))} | {f: j for j, f in enumerate(feats)}
    rows = []
    for name, g in tdf.groupby("split_feature"):
        j = j_of[name]
        if feats[j] not in CHARS:
            continue
        # x <= threshold goes left: a threshold below 0 leaves the zeros with the values above, one at or above 0 with those below
        below = (g["threshold"] >= lo[j]) & (g["threshold"] < 0)
        above = (g["threshold"] >= 0) & (g["threshold"] < hi[j])
        rows.append({"feature": feats[j], "zero_splits_below": int(below.sum()), "zero_splits_above": int(above.sum()),
                     "zero_gain_share_ub": float(g.loc[below | above, "split_gain"].sum()) / total})
    return pd.DataFrame(rows, columns=["feature", "zero_splits_below", "zero_splits_above", "zero_gain_share_ub"])


def missing_excess(fit, imp, X, pred, feats):
    """Adds missing_excess (module docstring) to imp. It is 0 without computing when the model cannot treat 0 apart from
    both neighbours: no split on one of the two sides (unless there are no training values on that side)."""
    lo, hi = fit["zero_neighbours"]
    j_of = {f: j for j, f in enumerate(feats)}
    out, sd = [], float(np.std(pred))
    for _, r in imp.iterrows():
        j = j_of[r["feature"]]
        if r["feature"] not in CHARS or not r["split"] > 0:
            out.append(np.nan if r["feature"] not in CHARS else 0.0)
            continue
        sides = [(v, r[c] > 0) for v, c in ((lo[j], "zero_splits_below"), (hi[j], "zero_splits_above")) if np.isfinite(v)]
        rows = np.flatnonzero(X[:, j] == 0)
        if not sides or not all(s for _, s in sides) or not len(rows) or sd == 0:
            out.append(0.0)
            continue
        Z, near = X[rows], []
        for v, _ in sides:
            Z[:, j] = v
            near.append(fit["booster"].predict(Z, num_iteration=fit["n_trees"]))
        f0, a, b = pred[rows], np.min(near, axis=0), np.max(near, axis=0)
        e = np.maximum(f0 - b, 0) + np.maximum(a - f0, 0)
        out.append(float(np.sqrt((e ** 2).sum() / len(X)) / sd))
    return imp.assign(missing_excess=out)


MODELS = {"enet_h": ENetH, "gbrt_h": GBRTH}
CHARS = [l.strip() for l in CHARS_153_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
N_CHARS = len(CHARS)


def load_panel(path, test_end, universe):
    """X (float32) and meta, rows with a target first, then rows without one, each in (eom, id) order, so a build's
    training and validation rows are contiguous blocks (views, no copies: the all-stock panel is ~3 GB in X).
    Features are read in column batches to keep the peak memory low."""
    import pyarrow.parquet as pq
    names = pq.read_schema(path).names
    sic = sorted(c for c in names if c.startswith("sic2_"))
    feats = CHARS + sic
    meta = pd.read_parquet(path, columns=["id", "eom", "ret_exc_lead1m", "top1000"])
    meta["eom"] = pd.to_datetime(meta["eom"])
    key = (meta["eom"].dt.year * 12 + meta["eom"].dt.month).to_numpy()
    ids = meta["id"].to_numpy()
    check(np.all((np.diff(key) > 0) | ((np.diff(key) == 0) & (np.diff(ids) > 0))), "panel not sorted by (eom, id)")
    meta["ret_month"] = meta["eom"] + pd.offsets.MonthEnd(1)
    keep = (meta["ret_month"].dt.year <= test_end).to_numpy()
    if universe == "top1000":
        keep &= meta["top1000"].to_numpy()
    has_y = meta["ret_exc_lead1m"].notna().to_numpy()
    order = np.concatenate([np.flatnonzero(keep & has_y), np.flatnonzero(keep & ~has_y)])
    X = np.empty((len(order), len(feats)), dtype=np.float32)
    for a in range(0, len(feats), 16):
        cols = feats[a:a + 16]
        t = pq.read_table(path, columns=cols)
        for j, c in enumerate(cols):
            X[:, a + j] = t.column(c).to_numpy()[order]
        del t
    meta = meta.iloc[order][["id", "eom", "ret_month", "ret_exc_lead1m"]].reset_index(drop=True)
    return X, meta, feats


def code_sha256():
    parts = [inspect.getsource(o) for o in (ENetH, GBRTH, huber, huber_r2, sd_columns, xty_chunks, gram_chunks,
                                            xdot_chunks, zero_neighbours, zero_split_gain, missing_excess, load_panel, run_build, T05.r2_oos, T05.distinct_per_month)]
    parts.append(repr((SEED, XI_QUANTILE)))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def expected_manifest(model, args, feats):
    import sklearn
    pk = {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    if isinstance(model, GBRTH):
        pk["lightgbm"] = __import__("lightgbm").__version__
    return {"model": model.name, "test_start": args.test_start, "test_end": args.test_end, "universe": args.universe,
            "panel_sha256": T05.file_sha256(args.panel), "features": feats,
            "grid": {k: v for k, v in (vars(type(model)) | vars(model)).items() if k.isupper()}, "seed": SEED,
            "xi_quantile": XI_QUANTILE, "criteria": CRITERIA,
            "packages": pk, "training_code_sha256": code_sha256()}


def run_build(model, X, meta, feats, b, first_month):
    """One December-b build: training to December b-12, validation January b-11 to December b, predicts year b+1.
    Returns {suffix: (fit, predictions, fit row, importance)} for each criterion (CRITERIA) and the tuning rows."""
    t0 = time.time()
    m = T05.month_index(meta["ret_month"])
    y = meta["ret_exc_lead1m"].to_numpy(np.float64)
    has_y = ~np.isnan(y)
    split, hi = (b - 12) * 12 + 11, b * 12 + 11
    tr = has_y & (m <= split)
    va = has_y & (m > split) & (m <= hi)
    check(m[tr].min() == first_month and m[tr].max() == split and m[va].min() == split + 1 and m[va].max() == hi,
          f"build {b}: windows not as designed")
    check(m[tr | va].max() <= hi, "look-ahead: a training or validation return after December b")
    k1, k2 = int(tr.sum()), int(tr.sum() + va.sum())
    check(np.array_equal(np.flatnonzero(tr), np.arange(k1)) and np.array_equal(np.flatnonzero(va), np.arange(k1, k2)),
          "training and validation rows are not contiguous blocks (load_panel order)")
    fits, rows = model.tune_fit(X[:k1], y[:k1], X[k1:k2], y[k1:k2], feats, m[k1:k2])
    test = (meta["ret_month"].dt.year == b + 1).to_numpy()
    X_te, mt = X[test], m[test]
    out = {}
    for sfx, (fit, info, imp) in fits.items():
        pred = model.predict(fit, X_te)
        dist = T05.distinct_per_month(pred, mt)
        mm = pd.Series(pred).groupby(mt).transform("mean").to_numpy()
        between = float(np.sum((mm - pred.mean()) ** 2) / np.sum((pred - pred.mean()) ** 2)) if np.ptp(pred) > 0 else np.nan
        if isinstance(model, GBRTH):
            imp = missing_excess(fit, imp, X_te, pred, feats)
        fit_row = {"build_year": b, "test_year": b + 1, "n_train": k1, "n_val": k2 - k1, "train_mean": float(y[:k1].mean()),
                   "train_months": int(split - first_month + 1), "val_months": 12 * 12, **info,
                   "distinct_test_min": int(dist.min()), "distinct_test_median": float(np.median(dist)),
                   "between_month_share": between, "pred_mean": float(pred.mean()), "pred_sd": float(pred.std()),
                   "seconds": time.time() - t0}
        preds = pd.DataFrame({"id": meta["id"].to_numpy()[test], "eom": meta["eom"].to_numpy()[test],
                              "ret_month": meta["ret_month"].to_numpy()[test], "pred": pred, "build_year": b})
        out[sfx] = (fit, preds, fit_row, imp.assign(build_year=b))
    for r in rows:
        r["build_year"] = b
    return out, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--panel", default=str(ROOT / "data" / "gkx_panel.parquet"))
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--test-start", type=int, default=1987)
    parser.add_argument("--test-end", type=int, default=2016)
    parser.add_argument("--universe", choices=["all", "top1000"], default="all")
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--probe", type=int, default=None, help="time one build (December PROBE); writes nothing")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="builds fitted at the same time (speed only)")
    parser.add_argument("--threads", type=int, default=None, help="threads per process (speed only)")
    parser.add_argument("--lambda-min", type=float, default=None,
                        help="enet_h sensitivity only (not the pre-committed design): lambda grid from 1e-1 down to this "
                             "value, 10 points per decade; outputs named enet_h_lam<value>")
    parser.add_argument("--demean-target", action="store_true",
                        help="gbrt_h sensitivity only: target demeaned within each month; outputs named gbrt_h_dm")
    parser.add_argument("--fixed-ties", action="store_true",
                        help="gbrt_h sensitivity only: raw target on the panel of 16 --fix-ties; outputs named gbrt_h_tf")
    args = parser.parse_args()
    if args.self_test:
        return self_test(args)
    t_start = time.time()
    model = MODELS[args.model]()
    if args.lambda_min is not None:
        check(args.model == "enet_h", "--lambda-min is for enet_h only")
        decades = round(-1 - np.log10(args.lambda_min))
        check(np.isclose(10.0 ** (-1 - decades), args.lambda_min) and decades >= 1, "--lambda-min must be 1e-2, 1e-3, ...")
        model.LAMBDAS = list(np.logspace(-1, -1 - decades, 10 * decades + 1))
        model.name = f"enet_h_lam{args.lambda_min:.0e}"
    model.threads = args.threads
    check(args.fixed_ties == Path(args.panel).stem.endswith("_tf"), "--fixed-ties goes with a *_tf panel, and only with it")
    if args.fixed_ties:
        check(args.model == "gbrt_h" and args.universe == "all" and not args.demean_target, "--fixed-ties is for gbrt_h, all stocks, "
              "raw target")
        model.name = "gbrt_h_tf"
    X, meta, feats = load_panel(args.panel, args.test_end, args.universe)
    if args.demean_target:
        check(args.model == "gbrt_h" and args.universe == "all", "--demean-target is for gbrt_h on all stocks only")
        model.name = "gbrt_h_dm"
        g = meta["ret_exc_lead1m"].groupby(meta["ret_month"])
        raw_sd, meta["ret_exc_lead1m"] = meta["ret_exc_lead1m"].std(), meta["ret_exc_lead1m"] - g.transform("mean")
        check(meta.groupby("ret_month")["ret_exc_lead1m"].mean().abs().max() < 1e-12, "month means of the target not zero")
        print(f"Target demeaned within {g.ngroups} months: sd {raw_sd:.4f} -> {meta['ret_exc_lead1m'].std():.4f}", flush=True)
    first_month = int(T05.month_index(meta.loc[meta["ret_exc_lead1m"].notna(), "ret_month"]).min())
    print(f"Panel {args.panel}: {len(meta):,} rows ({args.universe}), {X.shape[1]} features ({N_CHARS} characteristics "
          f"+ {X.shape[1] - N_CHARS} SIC2 dummies), return months {meta['ret_month'].min():%Y-%m} to "
          f"{meta['ret_month'].max():%Y-%m}; X {X.nbytes / 1e9:.1f} GB", flush=True)
    if args.probe:
        row = run_build(model, X, meta, feats, args.probe, first_month)[0][""][2]
        print(f"PROBE {model.name} build {args.probe}: {row['seconds']:.0f}s; n_train {row['n_train']:,}, n_val "
              f"{row['n_val']:,}; " + json.dumps({k: v for k, v in row.items() if k not in ('seconds',)}, default=str))
        return
    out = Path(args.out)
    pred_dir = out / "predictions" / "gkx"
    ckpt = pred_dir / f"{model.name}_builds"
    model_dir = out / "models" / "gkx"
    tables = out / "tables"
    for d in (pred_dir, model_dir, tables):
        d.mkdir(parents=True, exist_ok=True)
    expected = json.loads(json.dumps(expected_manifest(model, args, feats)))
    if args.demean_target:
        expected["target"] = "ret_exc_lead1m minus its month's mean over all rows with a target"
    if args.fixed_ties:
        expected["tied_values"] = "15 characteristics with their tied value at 0 in every month (16 --fix-ties)"
    final = pred_dir / f"{model.name}.parquet"
    mpath = final.with_name(final.stem + ".manifest.json")
    if final.exists() and mpath.exists() and not args.refit:
        saved = json.loads(mpath.read_text())
        diffs = [k for k in expected if saved.get(k) != expected[k]]
        check(not diffs, f"{final} does not match this run ({diffs}); rerun with --refit")
        print(f"{final}: predictions exist and match this run; nothing to fit")
        return
    if ckpt.exists():
        saved = json.loads((ckpt / "manifest.json").read_text()) if (ckpt / "manifest.json").exists() else {}
        if saved != expected or args.refit:
            check(args.refit, f"{ckpt} holds builds of another run; rerun with --refit")
            shutil.rmtree(ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "manifest.json").write_text(json.dumps(expected, indent=1))
    builds = list(range(args.test_start - 1, args.test_end))
    suffixes = list(CRITERIA) if args.lambda_min is None and not args.demean_target and not args.fixed_ties else [""]  # no sensitivity of the sensitivity

    def fit_one(b):
        result, rows = run_build(model, X, meta, feats, b, first_month)
        for sfx in suffixes:
            fitted, preds, row, imp = result[sfx]
            model.save(fitted, model_dir / f"{model.name}{sfx}_{b}", feats)
            imp.to_csv(ckpt / f"{b}{sfx}_importance.csv", index=False)
            preds.to_parquet(ckpt / f"{b}{sfx}.parquet", index=False)
            desc = (f"lam {row['lam']:.2e}, {row['n_used']} chars" if isinstance(model, ENetH) else
                    f"L {row['depth']}, nu {row['learning_rate']}, {row['n_trees']} trees, {row['n_used']} chars")
            print(f"  build {b}{sfx}: train {row['n_train']:,}, val {row['n_val']:,}; xi {row['xi']:.3f}; {desc}; val R2 "
                  f"{row['val_r2']:.4%}, Huber {row['val_r2_huber']:.4%}; distinct/month min {row['distinct_test_min']}; "
                  f"between-month share {row['between_month_share']:.3f}; {row['seconds']:.0f}s", flush=True)
        (ckpt / f"{b}.json").write_text(json.dumps({"fits": {sfx: result[sfx][2] for sfx in suffixes}, "tuning": rows},
                                                   default=float))

    todo = [b for b in builds if not (ckpt / f"{b}.json").exists()]  # the json is written last
    print(f"Builds: {len(todo)} to fit, {len(builds) - len(todo)} checkpoints kept; {args.jobs} at a time", flush=True)
    run_parallel(fit_one, todo[::-1], args.jobs, args.threads)  # the largest first
    saved = {b: json.loads((ckpt / f"{b}.json").read_text()) for b in builds}
    want = meta[(meta["ret_month"].dt.year >= args.test_start)][["id", "eom"]]
    tag = "" if args.universe == "all" else "_top1000"
    pd.DataFrame([r for b in builds for r in saved[b]["tuning"]]).to_csv(
        tables / f"gkx_{model.name}{tag}_tuning.csv", index=False, float_format="%.8g")
    commit, dirty = T05.git_version()
    for sfx in reversed(suffixes):  # the main file last: its manifest marks the run as complete
        preds = pd.concat([pd.read_parquet(ckpt / f"{b}{sfx}.parquet") for b in builds], ignore_index=True)
        check(len(preds) == len(want) and not preds.duplicated(["id", "eom"]).any(), "predictions do not cover the test rows")
        check((pd.to_datetime(preds["ret_month"]).dt.year == preds["build_year"] + 1).all(), "build year mismatch")
        imp = pd.concat([pd.read_csv(ckpt / f"{b}{sfx}_importance.csv") for b in builds], ignore_index=True)
        name = f"gkx_{model.name}{sfx}{tag}"
        pd.DataFrame([saved[b]["fits"][sfx] for b in builds]).to_csv(tables / f"{name}_fits.csv", index=False,
                                                                     float_format="%.6g")
        imp.to_csv(tables / f"{name}_importance.csv", index=False, float_format="%.6g")
        out_file = pred_dir / f"{model.name}{sfx}.parquet"
        preds.to_parquet(out_file, index=False)
        out_file.with_name(out_file.stem + ".manifest.json").write_text(json.dumps(
            expected | {"criterion": CRITERIA[sfx], "git_commit": commit, "git_dirty_src": dirty, "rows": len(preds),
                        "created": datetime.now().isoformat(timespec="seconds")}, indent=1))
        print(f"Saved {out_file} ({len(preds):,} rows) and {tables}/{name}_{{fits,importance}}.csv")
    print(f"Done in {time.time() - t_start:,.0f}s")


def run_parallel(fn, items, jobs, threads):
    """fn(item) for each item, jobs at a time in forked processes (they share the parent's arrays; fn writes its results to
    disk). The first failure stops the run."""
    from threadpoolctl import threadpool_limits
    if jobs <= 1:
        with threadpool_limits(threads):
            for x in items:
                fn(x)
        return
    global _FORK_FN
    _FORK_FN = fn  # inherited by the forked workers (a closure cannot be pickled)
    with threadpool_limits(threads), concurrent.futures.ProcessPoolExecutor(
            jobs, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(_call_fork_fn, x) for x in items]
        for f in concurrent.futures.as_completed(futures):
            if f.exception():
                pool.shutdown(cancel_futures=True)
                raise f.exception()


_FORK_FN = None


def _call_fork_fn(x):
    _FORK_FN(x)


def self_test(args):
    """Checks on the test panel (CLAUDE.md, GKX replication): ENet+H MM = direct APG (IA Alg. 1) on GKX's objective,
    KKT conditions, analytic lambda_max, scikit-learn scale (alpha = lam / 2) with xi = inf; LightGBM's first Huber tree
    = a manual clipped-residual fit from 0; best iteration = a refit with exactly that many trees; LightGBM's huber metric
    = H / 2; the missing-group measures on synthetic data."""
    import lightgbm as lgb
    from sklearn.linear_model import ElasticNet
    X, meta, feats = load_panel(args.panel, 2016, "all")
    y = meta["ret_exc_lead1m"].to_numpy(np.float64)
    ok = ~np.isnan(y)
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(np.flatnonzero(ok), size=min(50_000, ok.sum()), replace=False))
    Xs, ys = X[idx].astype(np.float64), y[idx]
    n, p = Xs.shape
    en = ENetH()
    xi = float(np.quantile(np.abs(ys), XI_QUANTILE))
    # analytic lambda_max: theta = 0, b = Huber location of y
    b0 = en.fit_path(Xs[:, :0].astype(np.float32), ys, xi, lambdas=[1.0])[0]["b"]
    psi = 2 * np.clip(ys - b0, -xi, xi)
    g0 = Xs.T @ psi / n
    lam_max = float(np.abs(g0).max() / (1 - en.RHO))
    sols = en.fit_path(Xs.astype(np.float32), ys, xi, lambdas=[lam_max * 1.0001, lam_max * 0.98, 3e-3, 1e-3])
    check(np.all(sols[0]["theta"] == 0) and np.any(sols[1]["theta"] != 0), "lambda_max not reproduced")
    print(f"self-test: lambda_max {lam_max:.4e} reproduced (all zero just above, {int((sols[1]['theta'] != 0).sum())} "
          "nonzero just below)")
    for sol in sols[2:]:
        lam, b, th = sol["lam"], sol["b"], sol["theta"]
        # KKT in GKX units
        r = ys - b - Xs @ th
        grad = -(Xs.T @ (2 * np.clip(r, -xi, xi))) / n + lam * en.RHO * th
        l1 = lam * (1 - en.RHO)
        nz = th != 0
        kkt = max(np.abs(grad[nz] + l1 * np.sign(th[nz])).max(initial=0), (np.abs(grad[~nz]) - l1).max(initial=0))
        check(kkt < 1e-7, f"KKT violated at lam {lam}: {kkt}")
        check(abs(np.mean(2 * np.clip(r, -xi, xi))) < 1e-9, "intercept condition")
        # direct APG (IA Alg. 1) with an unpenalised intercept
        Z = np.column_stack([np.ones(n), Xs])
        L = 2 * np.linalg.eigvalsh(Z.T @ Z / n).max() + lam * en.RHO
        gam = 1 / L
        t = np.zeros(p + 1)
        t_prev = t.copy()
        still = 0
        for k in range(30_000):
            v = t + k / (k + 3) * (t - t_prev)
            rr = ys - Z @ v
            g = -(Z.T @ (2 * np.clip(rr, -xi, xi))) / n
            u = v - gam * g
            new = u.copy()
            new[1:] = np.sign(u[1:]) * np.maximum(np.abs(u[1:]) - l1 * gam, 0) / (1 + lam * en.RHO * gam)
            still = still + 1 if np.abs(new - t).max() < 1e-12 else 0
            t_prev, t = t, new
            if still >= 20:  # converged; stopping too early would fail the comparison below
                break
        F_apg = en.objective(Xs.astype(np.float32), ys, t[0], t[1:], lam, xi)
        F_mm = en.objective(Xs.astype(np.float32), ys, b, th, lam, xi)
        check(F_mm <= F_apg * (1 + 1e-6), f"MM objective {F_mm} above APG {F_apg}")
        check(abs(F_mm - F_apg) <= 1e-6 * F_apg, f"MM {F_mm} vs APG {F_apg}")
        print(f"self-test: lam {lam:.0e}: KKT {kkt:.1e}; objective MM {F_mm:.10f} vs APG {F_apg:.10f}; "
              f"{int(nz.sum())} nonzero")
    # scikit-learn scale with squared loss (xi = inf): alpha = lam / 2, l1_ratio = 1 - rho
    lam = 1e-3
    sol = en.fit_path(Xs.astype(np.float32), ys, np.inf, lambdas=[lam])[0]
    sk = ElasticNet(alpha=lam / 2, l1_ratio=1 - en.RHO, tol=1e-12, max_iter=100_000).fit(Xs, ys)
    check(np.abs(sk.coef_ - sol["theta"]).max() < 1e-6, f"scikit-learn scale: {np.abs(sk.coef_ - sol['theta']).max()}")
    print(f"self-test: squared loss, lam {lam:g} = scikit-learn alpha {lam / 2:g}, l1_ratio 0.5 (max coef gap "
          f"{np.abs(sk.coef_ - sol['theta']).max():.1e})")
    # LightGBM: first tree = clipped residual fit from 0; best iteration = exact refit
    gb = GBRTH()
    Xf = X[idx]
    par = gb.params(2, 0.1, xi)
    booster = lgb.train(par, lgb.Dataset(Xf, ys, params=par), num_boost_round=1)
    leaf = booster.predict(Xf, pred_leaf=True).ravel()
    pred1 = booster.predict(Xf)
    clipped = np.clip(ys, -xi, xi)
    manual = pd.Series(clipped).groupby(leaf).transform("mean").to_numpy() * 0.1
    check(np.abs(pred1 - manual).max() < 1e-7, f"first Huber tree: {np.abs(pred1 - manual).max()}")
    print(f"self-test: LightGBM's first tree = 0.1 x leaf mean of the residual clipped at xi (max gap "
          f"{np.abs(pred1 - manual).max():.1e}); {len(np.unique(leaf))} leaves")
    half = len(idx) // 2
    rec = {}
    full = lgb.train(par, lgb.Dataset(Xf[:half], ys[:half], params=par), num_boost_round=200,
                     valid_sets=[lgb.Dataset(Xf[half:], ys[half:], params=par)], valid_names=["val"],
                     callbacks=[lgb.record_evaluation(rec)])
    for metric in ("huber", "l2"):
        best = int(np.argmin(rec["val"][metric])) + 1
        f = full.predict(Xf[half:], num_iteration=best)
        own = huber(ys[half:] - f, xi).mean() / 2 if metric == "huber" else np.mean((ys[half:] - f) ** 2)
        check(abs(own / rec["val"][metric][best - 1] - 1) < 1e-6, f"LightGBM's {metric} metric differs from ours")
        again = lgb.train(par, lgb.Dataset(Xf[:half], ys[:half], params=par), num_boost_round=best)
        check(np.array_equal(f, again.predict(Xf[half:])), "truncated booster differs from an exact refit")
        print(f"self-test: {metric}: recorded = own loss; best iteration {best} of 200; truncated model = refit with exactly "
              f"{best} trees (bit for bit)")
    three = lgb.train(par | {"num_threads": 3}, lgb.Dataset(Xf[:half], ys[:half], params=par | {"num_threads": 3}),
                      num_boost_round=200)
    check(np.array_equal(full.predict(Xf[half:]), three.predict(Xf[half:])), "3 threads and 8 threads give different trees")
    print("self-test: 3 threads = 8 threads (bit for bit)")
    # missing-group measures: column 0 of the features = a rank with 30% at 0
    x = np.where(rng.random(20_000) < 0.3, 0.0, rng.uniform(-1, 1, 20_000)).astype(np.float32)
    Xm = np.zeros((len(x), len(feats)), dtype=np.float32)
    Xm[:, 0] = x
    lo, hi = zero_neighbours(Xm)
    check(lo[0] == x[x < 0].max() and hi[0] == x[x > 0].min() and lo[1] == -np.inf, "zero_neighbours")
    par1 = gb.params(1, 0.1, 10.0)
    for label, target in (("only the sign matters", np.where(x < 0, -0.1, 0.1)),
                          ("the missing group is special", np.where(x == 0, 0.1, -0.1))):
        bst = lgb.train(par1, lgb.Dataset(Xm, target, params=par1), num_boost_round=50)
        imp = pd.DataFrame({"feature": feats, "split": bst.feature_importance("split")}).merge(
            zero_split_gain(bst, 50, lo, hi, feats), on="feature", how="left")
        r = missing_excess({"booster": bst, "n_trees": 50, "zero_neighbours": (lo, hi)}, imp, Xm, bst.predict(Xm), feats).iloc[0]
        ok = r["zero_gain_share_ub"] > 0.99 and ((r["missing_excess"] == 0) if "sign" in label else (r["missing_excess"] > 1))
        check(ok, f"missing-group measures, {label}: {r.to_dict()}")
        print(f"self-test: missing group, {label}: upper bound {r['zero_gain_share_ub']:.3f}, excess {r['missing_excess']:.3f}")
    print("SELF-TEST OK")


if __name__ == "__main__":
    main()
