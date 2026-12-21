"""Step 14: tests of differences in mean monthly long-short returns between strategies, gross and net, per model.

Usage:
    python src/14_mean_tests.py [--models enet lgbm nn2 nn1 nn3] [--results results]

Reads only saved outputs: the monthly gross and net long-short returns of every setup (06_evaluate.py,
<results>/portfolios/<model>_<setup>_net.parquet; net = after bidaskhl_21d half-spread costs, an upper bound on costs).
Nothing is refit, ranked or picked. 15y-once and expanding-once are the same December 1989 fit (identical returns), so
a model has 21 distinct strategies.

1. Joint test (14_<model>_joint.csv): are the mean monthly returns of all 21 distinct strategies equal?
   - Statistic: Wald test of the 20 restrictions mu_i - mu_1 = 0 (any contrast basis gives the same statistic), with
     the Newey-West (Bartlett, NW_LAGS = 6) long-run covariance of the 21 return series (no small-sample factor, as
     statsmodels' HAC). Self-check: with two strategies it equals the square of the paired Newey-West t below.
   - Main p-value (p_boot; decided 2026-12-19): studentized circular block bootstrap as in 06 (block 5, 5,000 draws,
     seed 42): each draw resamples blocks of months (all strategies together), recomputes the Wald statistic of the
     draw's means centred at the sample means, with the draw's own block covariance; p = (#{W* >= W} + 1) /
     (draws + 1). Needs more blocks than strategies (full data: 86 blocks of 5 months); otherwise p_boot is empty.
   - Secondary: the asymptotic chi-square(20) p of the same statistic (p_chi2). It over-rejects here: 20 restrictions
     on highly correlated series (the condition number of the restricted covariance is reported) with 432 months.
   - Size (independent review, 2026-12-21, simulation): the bootstrap rejected 2.5% at a nominal 5%, the chi-square
     25-27%; the bootstrap is conservative, so a non-rejection is weak evidence of equal means (15 likewise).
2. Pairwise tests (14_<model>_pairs.csv): for each pair (a, b), the monthly difference d = r_a - r_b regressed on a
   constant with Newey-West standard errors (6 lags); mean difference (monthly and x 12), t, two-sided normal p, and
   Holm within each family and return kind. Families: 06's three for the Sharpe ratio (yearly vs once per window x
   share; the validation shares against each other per window x frequency; every setup against the reference,
   expanding, yearly, 30%) and adjacent windows (5y vs 10y, 10y vs 15y, 15y vs expanding per frequency x share; also a
   Sharpe-ratio family in 06 since 2026-12-19). A pair of identical series is listed and not tested; a test that repeats another under
   the other name of the same fit is listed, enters its Holm family once and shares that test's adjusted p (duplicate).
3. All pairs (14_<model>_all_pairs.csv, appendix): every pair of the 21 distinct strategies (210), Holm over the 210
   within each return kind (once-trained 15y/expanding named 15y).
Main tables: elastic net, LightGBM and the main NN size (06_evaluate.main_nn); the other sizes are appendix tables (the
`table` column says which).
"""

import argparse
import importlib.util
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = ["5y", "10y", "15y", "expanding"]
FREQS = ["once", "yearly"]
SHARES = [0.25, 0.30, 0.35]
VAL_PAIRS = [(0.25, 0.30), (0.30, 0.35), (0.25, 0.35)]
ADJACENT = [("5y", "10y"), ("10y", "15y"), ("15y", "expanding")]
REFERENCE = ("expanding", "yearly", 0.30)
NW_LAGS = 6
BLOCK, N_BOOT, SEED = 5, 5000, 42
KINDS = ("gross", "net")


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def setups():
    return [(w, f, v) for w in WINDOWS for f in FREQS for v in SHARES]


def label(s):
    return f"{s[0]} {s[1]} {round(s[2] * 100)}%"


def load_returns(res, model, ev):
    """{kind: DataFrame (ret_month x setup)} of the monthly long-short returns, from 06's net files."""
    out = {k: {} for k in KINDS}
    for s in setups():
        d = pd.read_parquet(Path(res) / "portfolios" / f"{ev.stem(model, *s)}_net.parquet")
        for k in KINDS:
            out[k][s] = d[k]
    frames = {k: pd.DataFrame(v) for k, v in out.items()}
    for k, f in frames.items():
        check(f.notna().all().all(), f"{model} {k}: months missing in some setup")
    return frames


def canon_map(frame):
    """Each setup -> the first setup with an identical return series (15y-once and expanding-once)."""
    first, canon = {}, {}
    for s in frame.columns:
        canon[s] = first.setdefault(frame[s].to_numpy().tobytes(), s)
    return canon


def nw_lrcov(u, lags=NW_LAGS):
    """Newey-West (Bartlett) long-run covariance of the rows of u (T x k, already centred), no small-sample factor."""
    u = np.asarray(u, float)
    T = len(u)
    S = u.T @ u / T
    for j in range(1, lags + 1):
        g = u[j:].T @ u[:-j] / T
        S += (1 - j / (lags + 1)) * (g + g.T)
    return S


def contrast(k):
    """(k-1) x k matrix of the restrictions mu_i - mu_1 = 0."""
    return np.hstack([-np.ones((k - 1, 1)), np.eye(k - 1)])


def wald(est, V):
    """Wald statistic that every element of est (k) is equal, covariance V (k x k): R est = 0."""
    R = contrast(len(est))
    RV = R @ V @ R.T
    r = R @ est
    return float(r @ np.linalg.solve(RV, r)), float(np.linalg.cond(RV))


def nw_t(d):
    """Mean of d with a Newey-West t (6 lags; statsmodels OLS on a constant)."""
    r = sm.OLS(np.asarray(d, float), np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
    return float(r.params[0]), float(r.tvalues[0])


def boot_wald_p(x, W, b=BLOCK, m=N_BOOT, seed=SEED, chunk=250):
    """Studentized circular block bootstrap p-value of the joint Wald test of equal means (as 06's lw_boot_p)."""
    T, k = x.shape
    l = T // b
    if l <= k:  # each draw's block covariance has rank <= l: too few blocks for k - 1 restrictions (e.g. a short test run)
        return np.nan
    mu = x.mean(0)
    R = contrast(k)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, T, size=(m, l))  # all draws first, so the result does not depend on the chunk size
    exceed = 0
    for c0 in range(0, m, chunk):
        st = starts[c0:c0 + chunk]
        idx = ((st[:, :, None] + np.arange(b)) % T).reshape(len(st), l * b)
        xs = x[idx]  # (draws, l*b, k)
        mus = xs.mean(1)
        zeta = (xs - mus[:, None, :]).reshape(len(st), l, b, k).sum(2) / np.sqrt(b)
        psi = np.einsum("mli,mlj->mij", zeta, zeta) / l
        V = psi / (l * b)
        r = (mus - mu) @ R.T  # (draws, k-1)
        RV = np.einsum("ij,mjk,lk->mil", R, V, R)
        ws = np.einsum("mi,mi->m", r, np.linalg.solve(RV, r[:, :, None])[:, :, 0])
        exceed += int((ws >= W).sum())
    return (exceed + 1) / (m + 1)


def joint_test(frame, canon, boot=True):
    """Wald test of equal means across the distinct strategies of one return kind."""
    distinct = [s for s in frame.columns if canon[s] == s]
    x = frame[distinct].to_numpy(float)
    T, k = x.shape
    mu = x.mean(0)
    V = nw_lrcov(x - mu) / T
    W, cond = wald(mu, V)
    return {"strategies": k, "months": T, "df": k - 1, "wald": W,
            "p_boot": boot_wald_p(x, W) if boot else np.nan, "p_chi2": float(chi2.sf(W, k - 1)),
            "boot_blocks": T // BLOCK, "cond_restricted_cov": cond,
            "mean_min_ann": 12 * mu.min(), "mean_max_ann": 12 * mu.max(), "mean_avg_ann": 12 * mu.mean()}


def family_pairs():
    """(family, a, b): the difference tested is a minus b."""
    out = []
    for w in WINDOWS:
        for v in SHARES:
            out.append(("yearly_vs_once", (w, "yearly", v), (w, "once", v)))
    for f in FREQS:
        for v in SHARES:
            for a, b in ADJACENT:
                out.append(("adjacent_windows", (a, f, v), (b, f, v)))
    for w in WINDOWS:
        for f in FREQS:
            for va, vb in VAL_PAIRS:
                out.append(("val_shares", (w, f, va), (w, f, vb)))
    for s in setups():
        if s != REFERENCE:
            out.append(("vs_reference", s, REFERENCE))
    return out


def holm_families(t, family_cols, pcol="p", out="p_holm"):
    """Holm within each family over the tests that are neither identical nor duplicates; duplicates share their
    twin's adjusted p (rows of one family with the same canonical pair)."""
    t[out] = np.nan
    live = ~t["identical"] & ~t["duplicate"]
    for _, idx in t[live].groupby(family_cols).groups.items():
        t.loc[idx, out] = multipletests(t.loc[idx, pcol], method="holm")[1]
    t[out] = t.groupby(family_cols + ["pair"])[out].transform("first")
    return t


def pair_table(frames, canon, stat, pairs):
    """One row per (family, a, b, kind) with stat(d) for the difference d = r_a - r_b (stat returns a dict).
    Identical pairs are not tested; duplicates are marked."""
    rows = []
    for fam, a, b in pairs:
        for k in KINDS:
            ca, cb = canon[k][a], canon[k][b]
            row = {"family": fam, "returns": k, "test": f"{label(a)} vs {label(b)}",
                   "a_window": a[0], "a_freq": a[1], "a_val": a[2],
                   "b_window": b[0], "b_freq": b[1], "b_val": b[2], "pair": repr((ca, cb)), "identical": ca == cb}
            if ca != cb:
                row.update(stat(frames[k][a] - frames[k][b]))
            rows.append(row)
    t = pd.DataFrame(rows)
    t["duplicate"] = ~t["identical"] & (t.groupby(["family", "returns", "pair"]).cumcount() > 0)
    return t


def mean_stat(d):
    m, tv = nw_t(d)
    return {"mean_diff_m": m, "mean_diff_ann": 12 * m, "t_nw": tv, "p": float(2 * norm.sf(abs(tv)))}


def finish(t):
    t = holm_families(t, ["family", "returns"])
    twin = t.groupby(["family", "returns", "pair"])["test"].transform("first")
    t["note"] = np.select([t["identical"], t["duplicate"]],
                          ["identical return series (same fit); not tested",
                           "same test as " + twin + " (other name of the same fit); counted once in Holm"], "")
    return t.drop(columns=["pair"])


def all_pairs_table(frames, canon, stat):
    rows = []
    for k in KINDS:
        distinct = [s for s in frames[k].columns if canon[k][s] == s]
        for a, b in itertools.combinations(distinct, 2):
            rows.append({"returns": k, "a": label(a), "b": label(b), **stat(frames[k][a] - frames[k][b])})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for k in KINDS:
        sel = t["returns"] == k
        t.loc[sel, "p_holm"] = multipletests(t.loc[sel, "p"], method="holm")[1]
        check(sel.sum() == 210, f"{k}: {sel.sum()} pairs, expected 210")
    return t


def self_check(frames, canon):
    """With two strategies, the joint Wald statistic equals the squared paired Newey-West t."""
    for k in KINDS:
        a, b = ("expanding", "yearly", 0.30), ("5y", "once", 0.30)
        x = frames[k][[a, b]]
        W = joint_test(x, {a: a, b: b}, boot=False)["wald"]
        _, tv = nw_t(x[a] - x[b])
        check(abs(W - tv ** 2) < 1e-8 * max(1, W), f"self-check: Wald {W} != t^2 {tv ** 2}")
    print("  self-check: two-strategy Wald = squared paired NW t (gross and net)  ok")


def table_role(model, ev, res):
    """main (enet, lgbm, the main NN size) or appendix; in a diagnostic results tree without every NN size's fit log
    (e.g. 08_seed_check.py's sub-ensembles) the role is not defined: "diagnostic"."""
    if model in ("enet", "lgbm"):
        return "main"
    if not ev.has_main_nn_tables(res):
        return "diagnostic"
    return "main" if model == ev.main_nn(res) else "appendix"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["enet", "lgbm", "nn1", "nn2", "nn3"])
    parser.add_argument("--results", default=str(ROOT / "results"))
    args = parser.parse_args()
    t0 = time.time()
    ev = load_src("06_evaluate")
    res = Path(args.results)
    tables = res / "tables"
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    for model in args.models:
        s0 = time.time()
        frames = load_returns(res, model, ev)
        canon = {k: canon_map(frames[k]) for k in KINDS}
        for k in KINDS:
            n = sum(canon[k][s] == s for s in setups())
            check(n == 21, f"{model} {k}: {n} distinct strategies, expected 21")
        self_check(frames, canon)
        role = table_role(model, ev, res)
        joint = pd.DataFrame([{"model": model, "table": role, "returns": k, **joint_test(frames[k], canon[k])}
                              for k in KINDS])
        pairs = finish(pair_table(frames, canon, mean_stat, family_pairs()))
        pairs.insert(0, "model", model)
        pairs.insert(1, "table", role)
        allp = all_pairs_table(frames, canon, mean_stat)
        allp.insert(0, "model", model)
        allp.insert(1, "table", "appendix")
        joint.to_csv(tables / f"14_{model}_joint.csv", index=False, float_format="%.6g")
        pairs.to_csv(tables / f"14_{model}_pairs.csv", index=False, float_format="%.6g")
        allp.to_csv(tables / f"14_{model}_all_pairs.csv", index=False, float_format="%.6g")
        print(f"\n{model} ({role}): joint test of equal means over 21 strategies (main p: block bootstrap; "
              "chi-square secondary)")
        print(joint[["returns", "wald", "df", "p_boot", "p_chi2", "cond_restricted_cov", "mean_min_ann",
                     "mean_max_ann"]].round(4).to_string(index=False))
        live = pairs[~pairs["identical"] & ~pairs["duplicate"]]
        print("  pairwise (distinct tests): significant at 5% after Holm, per family and returns")
        print(live.groupby(["family", "returns"]).agg(tests=("p", "size"), sig_raw=("p", lambda p: int((p < .05).sum())),
                                                      sig_holm=("p_holm", lambda p: int((p < .05).sum())),
                                                      mean_abs_diff_ann=("mean_diff_ann", lambda x: x.abs().mean()))
              .round(4).to_string())
        print(f"  all 210 pairs: Holm-significant gross {int(((allp['returns'] == 'gross') & (allp['p_holm'] < .05)).sum())},"
              f" net {int(((allp['returns'] == 'net') & (allp['p_holm'] < .05)).sum())}; {time.time() - s0:.0f}s")
    print(f"\nSaved {tables}/14_<model>_{{joint,pairs,all_pairs}}.csv; done in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
