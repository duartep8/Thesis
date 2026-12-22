"""Step 11: Part 2, the value of retraining (A vs C), from the saved yearly predictions (nothing is refit).

Usage:
    python src/11_part2.py [--models enet lgbm nn2] [--windows expanding 5 10 15] [--val 0.30]
                           [--panel data/panel.parquet] [--clean data/clean.parquet] [--results results] [--tag T] [--replace]

Each December b (b = test_start ... test_end - 1), for the yearly-retrained setup <window>, <val>:
  A = the model built in December b-1, unchanged (yearly predictions with age 1, build_year b-1)
  C = the model built in December b, retrained on all data so far (age 0, build_year b)
Both predict the 12 return months of year b+1 (portfolios formed at end-December b ... end-November b+1).

Start portfolio (main design, the author's decision of 2026-12-02): both arms start from the portfolio actually held when the
year begins: the retrained strategy's portfolio formed at end-November b (by the December b-1 model, age 0), drifted
to end-December b. That is A's own running portfolio, so A is "keep last year's model for another year" and C pays
the switch to the new model in its first month. Each arm then trades monthly on its own predictions (04's portfolio
on the 13-month signal; the first month only sets the start and is dropped). C's chain is then exactly the main
yearly strategy, which is checked month by month (gross, turnover, costs, net). Sensitivity: both arms start from
cash each December (both pay the initial purchase); only net results change.

Costs: 06's half-spread costs (bidaskhl_21d, an upper bound on costs; delisting closures cost nothing).

Per year and arm (11_part2_yearly.csv): annual compounded gross and net long-short return, mean monthly gross and
net return, gross and net Sharpe ratio over the 12 months (annualized), mean monthly turnover and cost and those of
the first month, cross-sectional R^2 (05_train.r2_cs, the main R^2), the conventional R^2 of Gu, Kelly & Xiu
(05_train.r2_oos, no demeaning; complementary, added 2026-12-22) and mean monthly rank IC; per year: the correlation of A's and
C's predictions (monthly Pearson and Spearman, averaged), the share of A's long (short) side also on C's long (short)
side, and the net results under the cash start.
Summary (11_part2_summary.csv): per measure, the mean of A, of C and of C - A over the years, with a Newey-West
t-statistic on the yearly differences (NW_LAGS = floor(4 (T/100)^(2/9)) = 3 for 35 years); and a Ledoit-Wolf test
(06: bootstrap and HAC p-values) on the monthly returns of C against A, gross, net and net under the cash start, with
Holm across the windows within each model and return kind (an addition).
Tables: <results>/tables/11_part2_{yearly,summary}<tag>.csv (main: enet, lgbm and the main NN size; --tag _nn_appendix
for the other NN sizes). A run replaces only the rows of its models and windows; the others are kept; --replace
rewrites the tables from scratch.
"""

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def nw_t(x, lags):
    x = np.asarray(x, float)
    res = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.tvalues[0])


def ann_sharpe(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * np.sqrt(12)


def run_arm(p04, ev, sig, panel, panel_spread, clean_spread, keep_months):
    """Portfolio, costs and net returns for one arm's signal; only the return months in keep_months are kept."""
    monthly, hold = p04.portfolio(sig, panel)
    spread, _ = ev.fill_spread(hold, panel_spread, clean_spread)
    net = ev.net_returns(monthly, hold, spread)
    turnover = monthly["turnover"].copy()
    turnover.index = turnover.index + pd.offsets.MonthEnd(1)
    net["turnover"] = turnover.reindex(net.index)
    check(set(keep_months) <= set(net.index), "an arm misses return months")
    return net.loc[keep_months], hold


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=None,
                        help="default: enet, lgbm and the main NN size (06_evaluate.main_nn)")
    parser.add_argument("--windows", nargs="+", default=["expanding", "5", "10", "15"])
    parser.add_argument("--val", type=float, default=0.30)
    parser.add_argument("--replace", action="store_true",
                        help="rewrite the tables from scratch: drop the rows of models (and windows) not in this run")
    parser.add_argument("--panel", default=str(ROOT / "data" / "panel.parquet"))
    parser.add_argument("--clean", default=str(ROOT / "data" / "clean.parquet"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--tag", default="", help="table name suffix, e.g. _nn_appendix for the NN sizes other than the main one")
    args = parser.parse_args()
    t0 = time.time()
    t, p04, ev = load_src("05_train"), load_src("04_portfolios"), load_src("06_evaluate")
    res = Path(args.results)
    if args.models is None:
        args.models = ["enet", "lgbm", ev.main_nn(res, verbose=True)]
    panel = p04.load_panel(args.panel, args.clean)
    panel_spread = panel[["id", "eom", "bidaskhl_21d_raw"]]
    clean_spread = pd.read_parquet(args.clean, columns=["id", "eom", "bidaskhl_21d"])
    clean_spread["eom"] = pd.to_datetime(clean_spread["eom"])
    target = panel[["id", "eom", "ret_exc_lead1m"]]

    yearly_rows, monthly_all = [], {}
    for model in args.models:
        for window in args.windows:
            wl = t.window_label(window)
            name = t.setup_name(window, args.val)
            preds = pd.read_parquet(res / "predictions" / model / f"{name}.parquet",
                                    columns=["id", "eom", "ret_month", "pred", "freq", "build_year", "age"])
            preds = preds[preds["freq"] == "yearly"]
            preds["eom"] = pd.to_datetime(preds["eom"])
            preds["ret_month"] = pd.to_datetime(preds["ret_month"])
            main = pd.read_parquet(res / "portfolios" / f"{model}_{name}_yearly_net.parquet")
            main_m = pd.read_parquet(res / "portfolios" / f"{model}_{name}_yearly_monthly.parquet")
            years = sorted(preds.loc[preds["age"] == 1, "ret_month"].dt.year.unique())
            arms = {k: [] for k in ("A", "C", "A_cash", "C_cash")}
            s0 = time.time()
            for Y in years:
                b = Y - 1
                start_eom = pd.Timestamp(f"{b}-11-30")
                sig_start = preds[(preds["build_year"] == b - 1) & (preds["age"] == 0) & (preds["eom"] == start_eom)]
                sig = {"A": preds[(preds["build_year"] == b - 1) & (preds["age"] == 1)],
                       "C": preds[(preds["build_year"] == b) & (preds["age"] == 0)]}
                check(len(sig_start) > 0, f"{model} {name} {Y}: no start portfolio signal")
                for k in ("A", "C"):
                    check((sig[k]["ret_month"].dt.year == Y).all() and sig[k]["ret_month"].dt.month.nunique() == 12,
                          f"{model} {name} {Y} {k}: not the 12 months of the year")
                keep = pd.DatetimeIndex(sorted(sig["C"]["ret_month"].unique()))
                sub = panel[(panel["eom"] >= start_eom) & (panel["eom"] <= keep[-1] - pd.offsets.MonthEnd(1))]
                out, holds = {}, {}
                for k in ("A", "C"):
                    cols = ["id", "eom", "pred"]
                    out[k], holds[k] = run_arm(p04, ev, pd.concat([sig_start[cols], sig[k][cols]]), sub, panel_spread,
                                               clean_spread, keep)
                    out[k + "_cash"], _ = run_arm(p04, ev, sig[k][cols], sub, panel_spread, clean_spread, keep)
                    check(np.allclose(out[k]["gross"], out[k + "_cash"]["gross"], rtol=0, atol=1e-14),
                          f"{model} {name} {Y} {k}: gross differs between starts")
                for k in arms:
                    arms[k].append(out[k])
                row = {"model": model, "window": wl, "val_share": args.val, "year": Y}
                for k in ("A", "C"):
                    d = out[k]
                    p = sig[k].merge(target, on=["id", "eom"], how="left")
                    ok = p["ret_exc_lead1m"].notna()
                    ic = p[ok].groupby("ret_month")[["pred", "ret_exc_lead1m"]].apply(
                        lambda g: g["pred"].rank().corr(g["ret_exc_lead1m"].rank()))
                    row.update({f"ret_annual_gross_{k}": float(np.prod(1 + d["gross"]) - 1),
                                f"ret_annual_net_{k}": float(np.prod(1 + d["net"]) - 1),
                                f"mean_gross_{k}": d["gross"].mean(), f"mean_net_{k}": d["net"].mean(),
                                f"sharpe_gross_{k}": ann_sharpe(d["gross"]), f"sharpe_net_{k}": ann_sharpe(d["net"]),
                                f"turnover_{k}": d["turnover"].mean(), f"turnover_first_{k}": d["turnover"].iloc[0],
                                f"cost_{k}": d["cost_total"].mean(), f"cost_first_{k}": d["cost_total"].iloc[0],
                                f"r2_cs_{k}": t.r2_cs(p.loc[ok, "ret_exc_lead1m"].to_numpy(float),
                                                      p.loc[ok, "pred"].to_numpy(float),
                                                      t.month_index(p.loc[ok, "ret_month"])),
                                f"r2_gkx_{k}": t.r2_oos(p.loc[ok, "ret_exc_lead1m"].to_numpy(float),
                                                        p.loc[ok, "pred"].to_numpy(float)),
                                f"ic_{k}": ic.mean(),
                                f"mean_net_cash_{k}": out[k + "_cash"]["net"].mean(),
                                f"sharpe_net_cash_{k}": ann_sharpe(out[k + "_cash"]["net"])})
                cols = ["id", "eom", "pred"]
                pear, spear, _ = ev.pred_corrs(sig["A"][cols].sort_values(["eom", "id"], ignore_index=True),
                                               sig["C"][cols].sort_values(["eom", "id"], ignore_index=True))
                form = keep - pd.offsets.MonthEnd(1)
                ha = holds["A"][holds["A"]["eom"].isin(form)]
                hc = holds["C"][holds["C"]["eom"].isin(form)]
                row.update({"pred_pearson_AC": pear, "pred_spearman_AC": spear,
                            "overlap_long_AC": ev.side_overlap(ha, hc, True),
                            "overlap_short_AC": ev.side_overlap(ha, hc, False)})
                yearly_rows.append(row)
            series = {k: pd.concat(v) for k, v in arms.items()}
            # C's chain is the main yearly strategy
            m = main.loc[series["C"].index]
            tm = main_m["turnover"].copy()
            tm.index = tm.index + pd.offsets.MonthEnd(1)
            for col in ("gross", "cost_total", "net"):
                check(np.allclose(series["C"][col], m[col], rtol=0, atol=1e-12),
                      f"{model} {name}: C's {col} differs from the main yearly strategy")
            check(np.allclose(series["C"]["turnover"], tm.loc[series["C"].index], rtol=0, atol=1e-12),
                  f"{model} {name}: C's turnover differs from the main yearly strategy")
            monthly_all[(model, wl)] = series
            print(f"{model} {name}: {len(years)} years ({years[0]}-{years[-1]}); C reproduces the main yearly strategy "
                  f"(gross, turnover, costs, net); {time.time() - s0:.0f}s", flush=True)

    yearly = pd.DataFrame(yearly_rows)
    measures = ["ret_annual_gross", "ret_annual_net", "mean_gross", "mean_net", "sharpe_gross", "sharpe_net", "turnover",
                "turnover_first", "cost", "cost_first", "r2_cs", "r2_gkx", "ic", "mean_net_cash", "sharpe_net_cash"]
    for m in measures:
        yearly[f"{m}_C_minus_A"] = yearly[f"{m}_C"] - yearly[f"{m}_A"]
    rows = []
    for (model, wl), g in yearly.groupby(["model", "window"], sort=False):
        T = len(g)
        lags = int(np.floor(4 * (T / 100) ** (2 / 9)))
        for m in measures:
            d = g[f"{m}_C_minus_A"]
            rows.append({"model": model, "window": wl, "val_share": args.val, "test": "yearly C - A", "measure": m,
                         "years": T, "nw_lags": lags, "mean_A": g[f"{m}_A"].mean(), "mean_C": g[f"{m}_C"].mean(),
                         "mean_C_minus_A": d.mean(), "nw_t": nw_t(d, lags), "years_C_better": int((d > 0).sum())})
        for m in ("pred_pearson_AC", "pred_spearman_AC", "overlap_long_AC", "overlap_short_AC"):
            rows.append({"model": model, "window": wl, "val_share": args.val, "test": "yearly A vs C", "measure": m,
                         "years": T, "mean_C_minus_A": np.nan, "mean_A": np.nan, "mean_C": np.nan, "level": g[m].mean(),
                         "min": g[m].min(), "max": g[m].max()})
        s = monthly_all[(model, wl)]
        for label, a, c, col in (("gross", "A", "C", "gross"), ("net", "A", "C", "net"),
                                 ("net, cash start", "A_cash", "C_cash", "net")):
            ra, rc = s[a][col].to_numpy(), s[c][col].to_numpy()
            lw = ev.lw_test(rc, ra)
            rows.append({"model": model, "window": wl, "val_share": args.val, "test": "Ledoit-Wolf, monthly C vs A",
                         "measure": label, "months": len(ra), "sharpe_A": ann_sharpe(ra), "sharpe_C": ann_sharpe(rc),
                         "sharpe_C_minus_A": ann_sharpe(rc) - ann_sharpe(ra), "p_boot": lw["p_boot"], "p_hac": lw["p_hac"]})
    summary = pd.DataFrame(rows)
    summary["start_portfolio"] = "main: the retrained strategy's end-November portfolio (A's own)"
    tables = res / "tables"
    # a partial run (some models or windows) replaces only its own rows; Holm across the windows is then recomputed
    # over every window in the merged table
    keys = ["model", "window"]
    yearly = ev.merge_rows(tables / f"11_part2_yearly{args.tag}.csv", yearly, keys, args.replace)
    summary = ev.merge_rows(tables / f"11_part2_summary{args.tag}.csv", summary, keys, args.replace)
    lw_rows = summary["test"] == "Ledoit-Wolf, monthly C vs A"
    if "p_holm_windows" not in summary:
        summary["p_holm_windows"] = np.nan
    cols = [c for c in summary.columns if c != "p_holm_windows"]  # p_holm_windows right after p_hac, in every table
    cols.insert(cols.index("p_hac") + 1, "p_holm_windows")
    summary = summary[cols]
    # recomputed for this run's models only (kept models keep their values, computed from unrounded p-values)
    for _, idx in summary[lw_rows & summary["model"].isin(args.models)].groupby(["model", "measure"]).groups.items():
        summary.loc[idx, "p_holm_windows"] = multipletests(summary.loc[idx, "p_boot"], method="holm")[1]
    yearly.to_csv(tables / f"11_part2_yearly{args.tag}.csv", index=False, float_format="%.6g")
    summary.to_csv(tables / f"11_part2_summary{args.tag}.csv", index=False, float_format="%.6g")
    summary = summary[summary["model"].isin(args.models)]  # print this run's models only
    lw_rows = summary["test"] == "Ledoit-Wolf, monthly C vs A"
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    y = summary[summary["test"] == "yearly C - A"]
    print("\nMean of C - A over the years (Newey-West t):")
    print(y.pivot_table(index="measure", columns=["model", "window"], values="mean_C_minus_A", sort=False).round(4).to_string())
    print(y.pivot_table(index="measure", columns=["model", "window"], values="nw_t", sort=False).round(2).to_string())
    print("\nLedoit-Wolf, monthly C vs A:")
    print(summary[lw_rows][["model", "window", "measure", "sharpe_A", "sharpe_C", "sharpe_C_minus_A", "p_boot", "p_hac",
                            "p_holm_windows"]].round(4).to_string(index=False))
    print("\nA vs C agreement (mean over years):")
    print(summary[summary["test"] == "yearly A vs C"].pivot_table(index="measure", columns=["model", "window"],
                                                                  values="level", sort=False).round(3).to_string())
    print(f"\nSaved {tables}/11_part2_{{yearly,summary}}{args.tag}.csv; done in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
