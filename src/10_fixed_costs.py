"""Step 10: robustness of net results to fixed trading costs (a separate table; the main 06 tables are unchanged).

Usage:
    python src/10_fixed_costs.py [--models enet lgbm] [--bp 10 25 50] [--results results] [--ff-dir data/ff]

For every setup of each model: the long-short portfolio's net Sharpe ratio and net alpha (Fama-French 5 + momentum,
Newey-West 6 lags, as in 06) with a fixed one-way cost of 10, 25 and 50 bp per unit traded, next to the spread-based
results from 06 (bidaskhl_21d half-spreads, an upper bound on costs): net Sharpe, net alpha and break-even multiple.
Trades are exactly 06's: the new weight minus the drifted previous weight, split by side, the initial purchase in the
first month (100% per side), and positions closed by a delisting cost nothing (the holder is paid out). The fixed
cost per month is bp x sum |trade|, computed with 06's spread_cost and a constant 'spread' of 2 x bp.
Also: the fixed cost at which the net mean is zero (break-even, in bp per unit traded = gross mean / mean traded) and
the implied average half-spread of 06's costs (mean spread cost / mean traded, in bp).
Reads <results>/portfolios/<model>_<setup>_{holdings,net}.parquet and 06_<model>_summary.csv; writes
<results>/tables/10_fixed_costs.csv (aggregates only; a run with --models replaces only those models' rows;
--replace rewrites the table from scratch).
"""

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["window", "freq", "val_share"]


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
    parser.add_argument("--models", nargs="+", default=["enet", "lgbm"])
    parser.add_argument("--bp", nargs="+", type=float, default=[10, 25, 50])
    parser.add_argument("--replace", action="store_true",
                        help="rewrite the tables from scratch: drop the rows of models (and windows) not in this run")
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--ff-dir", default=str(ROOT / "data" / "ff"))
    args = parser.parse_args()
    t0 = time.time()
    ev = load_src("06_evaluate")
    res = Path(args.results)
    rows, ff = [], None
    for model in args.models:
        s06 = pd.read_csv(res / "tables" / f"06_{model}_summary.csv")
        s06["val_share"] = s06["val_share"].round(2)
        for _, r in s06.iterrows():
            stem = ev.stem(model, r["window"], r["freq"], r["val_share"])
            hold = pd.read_parquet(res / "portfolios" / f"{stem}_holdings.parquet")
            hold["eom"] = pd.to_datetime(hold["eom"])
            net06 = pd.read_parquet(res / "portfolios" / f"{stem}_net.parquet")
            closed = hold["closed_by_delisting"].to_numpy(bool)
            unit = pd.Series(np.where(closed, 0.0, 2.0), index=hold.index)  # cost = unit/2 x |trade| = |trade|
            cost1, traded = ev.spread_cost(hold, unit)
            traded_total = cost1.sum(axis=1)  # sum |trade| per month (both sides), delisting closures excluded
            traded_total.index = traded_total.index + pd.offsets.MonthEnd(1)
            traded_total = traded_total.reindex(net06.index)
            check(traded_total.notna().all(), f"{stem}: months without trades")
            gross = net06["gross"]
            if ff is None:
                ff = ev.load_factors(Path(args.ff_dir), gross.index)
            row = {"model": model, "window": r["window"], "freq": r["freq"], "val_share": r["val_share"],
                   "gross_sharpe": ev.sharpe(gross), "gross_mean": gross.mean(), "traded_mean": traded_total.mean(),
                   "turnover": r["turnover"], "spread_net_sharpe": r["net_sharpe"], "spread_net_alpha_ann": r["alpha_net_ann"],
                   "spread_net_alpha_t": r["alpha_net_t"], "spread_cost_mean": r["cost_mean"],
                   "spread_breakeven_k": r["breakeven_k"],
                   "implied_half_spread_bp": net06["cost_total"].mean() / traded_total.mean() * 1e4,
                   "fixed_breakeven_bp": gross.mean() / traded_total.mean() * 1e4 if gross.mean() > 0 else np.nan}
            check(abs(row["gross_sharpe"] - r["gross_sharpe"]) < 1e-5, f"{stem}: gross Sharpe differs from 06")
            check(abs(ev.sharpe(net06["net"]) - r["net_sharpe"]) < 1e-5, f"{stem}: net Sharpe differs from 06")
            for bp in args.bp:
                net = gross - bp / 1e4 * traded_total
                a = ev.alpha_reg(net, ff)
                tag = f"{bp:g}bp"
                row.update({f"net_sharpe_{tag}": ev.sharpe(net), f"net_mean_{tag}": net.mean(),
                            f"net_alpha_ann_{tag}": a["alpha_ann"], f"net_alpha_t_{tag}": a["alpha_t"]})
            rows.append(row)
    out = pd.DataFrame(rows)
    out["note"] = np.where(out["freq"].eq("once") & out["window"].isin(["15y", "expanding"]),
                           "15y = expanding (same Dec 1989 fit)", "")
    out["cost_measure"] = "fixed one-way bp per unit traded; spread_*: bidaskhl_21d half-spread, an upper bound on costs"
    path = res / "tables" / "10_fixed_costs.csv"
    ev.merge_rows(path, out, ["model"], args.replace).to_csv(path, index=False, float_format="%.6g")  # other models' rows kept
    pd.set_option("display.width", 250)
    cols = (["model", "window", "freq", "val_share", "gross_sharpe", "spread_net_sharpe"]
            + [f"net_sharpe_{bp:g}bp" for bp in args.bp] + ["spread_breakeven_k", "fixed_breakeven_bp", "implied_half_spread_bp"])
    print(out[cols].round(3).to_string(index=False))
    print(f"\nSaved {path}; done in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
