"""Step 24 (robustness, added after the main results; pre-committed in CLAUDE.md, 2026-12-29): the long and the short leg.

Usage:
    python src/24_legs.py [--results results] [--ff-dir data/ff]

Reference setup (expanding, yearly, 30%), elastic net, LightGBM and the main NN size (06_evaluate.main_nn), gross of trading costs.
Reads 04's monthly returns (<results>/portfolios/<model>_<setup>_monthly.parquet); nothing is refit.

Legs, both in excess of the risk-free rate (04 uses ret_exc_lead1m, so the risk-free rate is not subtracted again):
    long        r - rf of the long decile (capped value weights)
    short       the return of the short position: -(r - rf) of the short decile; positive when those stocks lose against bills
    long_short  long + short
Per leg: mean (x 12), volatility (x sqrt 12), Sharpe ratio, Fama-French 5 + momentum alpha (x 12) with Newey-West (6 lags) t and the
six loadings (06_evaluate.alpha_reg). The regressions share the same factors, so the alphas of the legs add up to the long-short alpha
(checked), and a leg's share of it (alpha_share) = its alpha / the long-short alpha. A share can be outside 0-100% when the legs'
alphas have opposite signs. Writes <results>/tables/24_legs.csv.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
LEGS = ["long", "short", "long_short"]


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--ff-dir", default=str(ROOT / "data" / "ff"))
    args = parser.parse_args()
    ev = load_src("06_evaluate")
    res = Path(args.results)
    rows = []
    for m in ["enet", "lgbm", ev.main_nn(res, verbose=True)]:
        name = ev.stem(m, *ev.REFERENCE)
        d = pd.read_parquet(res / "portfolios" / f"{name}_monthly.parquet")[LEGS]
        d.index = d.index + pd.offsets.MonthEnd(1)  # formation month -> return month
        gross = pd.read_parquet(res / "portfolios" / f"{name}_net.parquet")["gross"]
        check(d.index.equals(gross.index) and np.allclose(d["long"] + d["short"], gross, atol=1e-12), f"{m}: legs != 06's gross return")
        ff = ev.load_factors(Path(args.ff_dir), d.index)
        a = {leg: ev.alpha_reg(d[leg], ff) for leg in LEGS}
        total = a["long_short"]["alpha_ann"]
        check(abs(a["long"]["alpha_ann"] + a["short"]["alpha_ann"] - total) < 1e-10, f"{m}: leg alphas do not add up")
        s06 = pd.read_csv(res / "tables" / f"06_{m}_summary.csv").round({"val_share": 2}).set_index(["window", "freq", "val_share"])
        check(abs(s06.loc[ev.REFERENCE, "alpha_gross_ann"] - total) < 1e-5
              and abs(s06.loc[ev.REFERENCE, "gross_sharpe"] - ev.sharpe(gross)) < 1e-5, f"{m}: long-short differs from 06")
        for leg in LEGS:
            x = d[leg]
            rows.append({"model": m, "leg": leg, "months": len(x), "mean_ann": 12 * x.mean(), "vol_ann": np.sqrt(12) * x.std(ddof=1),
                         "sharpe": ev.sharpe(x), "alpha_ann": a[leg]["alpha_ann"], "alpha_t": a[leg]["alpha_t"],
                         "alpha_p": 2 * norm.sf(abs(a[leg]["alpha_t"])), "alpha_share": a[leg]["alpha_ann"] / total, "r2": a[leg]["r2"],
                         **{f"{p}_{f}": a[leg][f"{p}_{f}"] for f in ev.FACTORS for p in ("b", "t")}})
    out = pd.DataFrame(rows)
    out.to_csv(res / "tables" / "24_legs.csv", index=False, float_format="%.6g")
    print("Checks: legs add up to 06's gross return and alpha; long-short equals 06's table  ok")
    pd.set_option("display.width", 250)
    print(out[["model", "leg", "months", "mean_ann", "vol_ann", "sharpe", "alpha_ann", "alpha_t", "alpha_p", "alpha_share", "r2"]
              + [f"b_{f}" for f in ev.FACTORS]].round(4).to_string(index=False))
    print(f"Saved {res}/tables/24_legs.csv")


if __name__ == "__main__":
    main()
