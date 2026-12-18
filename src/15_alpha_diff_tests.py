"""Step 15: factor-adjusted differences between strategies, gross and net, per model.

Usage:
    python src/15_alpha_diff_tests.py [--models enet lgbm nn2 nn1 nn3] [--results results] [--ff-dir data/ff]

Are the differences between strategies explained by factor exposures? For the same pairs as 14_mean_tests.py (its four
families and all 210 pairs of the 21 distinct strategies), the monthly return difference d = r_a - r_b is regressed on
Fama-French 5 + momentum (Mkt-RF, SMB, HML, RMW, CMA, Mom; 06_evaluate.alpha_reg: OLS, Newey-West 6 lags):
  alpha of the difference (monthly and x 12), its t, two-sided normal p and Holm within each family and return kind
  (identical pairs not tested; duplicates counted once, as in 14); the six loadings of the difference with their t;
  the regression R^2; and the raw mean difference for comparison.
Joint test (15_<model>_joint.csv): are the alphas of the 21 distinct strategies equal? Each strategy is regressed on
the same factors; alpha_i = (1/T) sum_t w_t r_it with w_t = T [(X'X)^-1 x_t]_const, so the alpha vector's influence
function is h_t = w_t e_t (e: the residuals). Wald test of the 20 restrictions alpha_i - alpha_1 = 0 with the
Newey-West (Bartlett, 6 lags) covariance of h (no small-sample factor, as statsmodels' HAC); chi-square(20).
Self-check: with two strategies it equals the squared t of the difference regression.
Reads 06's monthly returns (<results>/portfolios/<model>_<setup>_net.parquet; net = after bidaskhl_21d half-spread
costs, an upper bound on costs) and the French factors in data/ff/. Writes 15_<model>_{joint,pairs,all_pairs}.csv.
"""

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

ROOT = Path(__file__).resolve().parent.parent


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def alpha_stat(ev, ff):
    def stat(d):
        a = ev.alpha_reg(d, ff)
        out = {"alpha_diff_m": a["alpha_m"], "alpha_diff_ann": a["alpha_ann"], "t_nw": a["alpha_t"],
               "p": float(2 * norm.sf(abs(a["alpha_t"]))), "r2": a["r2"], "mean_diff_ann": 12 * float(d.mean())}
        for f in ev.FACTORS:
            out[f"b_{f}"], out[f"t_{f}"] = a[f"b_{f}"], a[f"t_{f}"]
        return out
    return stat


def joint_alpha(x, F, nw_lrcov, wald):
    """Wald test that the alphas of the columns of x (T x k) on the factors F (T x 6) are equal."""
    T, k = x.shape
    X = np.column_stack([np.ones(T), F])
    A = np.linalg.inv(X.T @ X)
    B = A @ X.T @ x
    E = x - X @ B
    w = T * (X @ A)[:, 0]
    h = w[:, None] * E  # mean zero by construction
    V = nw_lrcov(h) / T
    W, cond = wald(B[0], V)
    return {"strategies": k, "months": T, "df": k - 1, "wald": W, "p_chi2": float(chi2.sf(W, k - 1)),
            "cond_restricted_cov": cond, "alpha_min_ann": 12 * B[0].min(), "alpha_max_ann": 12 * B[0].max(),
            "alpha_avg_ann": 12 * B[0].mean()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["enet", "lgbm", "nn1", "nn2", "nn3"])
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--ff-dir", default=str(ROOT / "data" / "ff"))
    args = parser.parse_args()
    t0 = time.time()
    ev, mt = load_src("06_evaluate"), load_src("14_mean_tests")
    res = Path(args.results)
    tables = res / "tables"
    pd.set_option("display.width", 250)
    for model in args.models:
        s0 = time.time()
        frames = mt.load_returns(res, model, ev)
        canon = {k: mt.canon_map(frames[k]) for k in mt.KINDS}
        months = frames["gross"].index
        ff = ev.load_factors(Path(args.ff_dir), months)
        F = ff.loc[months, ev.FACTORS].to_numpy(float)
        stat = alpha_stat(ev, ff)
        # self-check: two strategies -> Wald = squared t of the difference regression; and alpha_reg = 06's alphas
        a06 = pd.read_csv(tables / f"06_{model}_alphas.csv")
        a06["val_share"] = a06["val_share"].round(2)
        for k in mt.KINDS:
            a, b = ("expanding", "yearly", 0.30), ("5y", "once", 0.30)
            W = joint_alpha(frames[k][[a, b]].to_numpy(float), F, mt.nw_lrcov, mt.wald)["wald"]
            tv = stat(frames[k][a] - frames[k][b])["t_nw"]
            mt.check(abs(W - tv ** 2) < 1e-8 * max(1, W), f"self-check: Wald {W} != t^2 {tv ** 2}")
            for s in mt.setups():
                r = a06[(a06["window"] == s[0]) & (a06["freq"] == s[1]) & (a06["val_share"] == s[2]) & (a06["returns"] == k)]
                mt.check(len(r) == 1 and abs(ev.alpha_reg(frames[k][s], ff)["alpha_t"] - r["alpha_t"].iloc[0])
                         < 1e-5 * max(1, abs(r["alpha_t"].iloc[0])), f"{model} {s} {k}: alpha differs from 06")
        print(f"  self-check: two-strategy Wald = squared NW t of the difference alpha; alphas equal 06's  ok")
        role = mt.table_role(model, ev, res)
        joint = []
        for k in mt.KINDS:
            distinct = [s for s in frames[k].columns if canon[k][s] == s]
            joint.append({"model": model, "table": role, "returns": k,
                          **joint_alpha(frames[k][distinct].to_numpy(float), F, mt.nw_lrcov, mt.wald)})
        joint = pd.DataFrame(joint)
        pairs = mt.finish(mt.pair_table(frames, canon, stat, mt.family_pairs()))
        pairs.insert(0, "model", model)
        pairs.insert(1, "table", role)
        allp = mt.all_pairs_table(frames, canon, stat)
        allp.insert(0, "model", model)
        allp.insert(1, "table", "appendix")
        joint.to_csv(tables / f"15_{model}_joint.csv", index=False, float_format="%.6g")
        pairs.to_csv(tables / f"15_{model}_pairs.csv", index=False, float_format="%.6g")
        allp.to_csv(tables / f"15_{model}_all_pairs.csv", index=False, float_format="%.6g")
        print(f"\n{model} ({role}): joint test of equal FF5+Mom alphas over 21 strategies")
        print(joint[["returns", "wald", "df", "p_chi2", "cond_restricted_cov", "alpha_min_ann", "alpha_max_ann"]]
              .round(4).to_string(index=False))
        live = pairs[~pairs["identical"] & ~pairs["duplicate"]]
        print("  pairwise alpha of the difference (distinct tests):")
        print(live.groupby(["family", "returns"]).agg(
            tests=("p", "size"), sig_raw=("p", lambda p: int((p < .05).sum())),
            sig_holm=("p_holm", lambda p: int((p < .05).sum())),
            mean_abs_alpha_ann=("alpha_diff_ann", lambda x: x.abs().mean()),
            mean_abs_meandiff_ann=("mean_diff_ann", lambda x: x.abs().mean()), mean_r2=("r2", "mean"))
            .round(4).to_string())
        print(f"  all 210 pairs: Holm-significant gross {int(((allp['returns'] == 'gross') & (allp['p_holm'] < .05)).sum())},"
              f" net {int(((allp['returns'] == 'net') & (allp['p_holm'] < .05)).sum())}; {time.time() - s0:.0f}s")
    print(f"\nSaved {tables}/15_<model>_{{joint,pairs,all_pairs}}.csv; done in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
