"""Step 19: robustness diagnostics for the GKX replication (reads saved outputs only; never refits; the pre-committed
specification and the main tables of 17/18 are unchanged).

Usage:
    python src/19_gkx_robustness.py [--panel data/gkx_panel.parquet] [--clean data/clean.parquet] [--results results]
                                    [--ff data/ff] [--lambda-model enet_h_lam1e-06]

Decile H-L portfolios as in 18 (eligible = not delisting during month t; deciles by prediction, ties by 04's key;
EW, or VW on uncapped me at t; a held missing return counts as 0 unless a variant says otherwise). Each variant re-sorts
the deciles within its own eligible set; the predictions are unchanged.
  1. Missing returns: held stock-months (deciles 1 and 10, all-stock sort) with a missing return, by leg, the part that
     comes from 03's suspect-return rule, and their EW / VW weight. Variants: missing returns at -30%; suspect returns at
     their raw (pre-rule) value.
  2. Legs: long (decile 10), short (the return of shorting decile 1, i.e. -D1) and H-L; mean, sd (monthly) and Sharpe
     (x sqrt 12), H-L FF5 + momentum alpha (NW 6), for every variant and period.
  3. Filters (extra rows): price at t >= $5 (JKP's prc, raw); size at t >= NYSE 20th percentile (JKP's size_grp in small,
     large, mega: NYSE breakpoints, JKP documentation, Table 2); both; top 1,000. Agreement of size_grp with our own
     NYSE 20th percentile (crsp_exchcd = 1 stocks in clean.parquet) is reported.
  4. Periods: 1987-2016, 1987-2001, 2002-2016 (the same monthly series, split).
  5. Benchmark: a pure short-term-reversal sort (signal -ret_1_0, JKP's raw month-t return), same variants; and the
     average monthly correlation of each model's prediction with -ret_1_0's rank.
  6. Composition of the EW legs: share of micro and nano stocks (below the NYSE 20th percentile), median price.
  7. Importance averaged over the 30 builds: GBRT+H gain shares; ENet+H standardised coefficients
     (coef x sd(x) / sd(y) over the build's training rows), mean |.|, mean signed, builds nonzero.
  8. ENet+H lambda grid extended to 1e-6 (sensitivity, 17 --lambda-min 1e-6) next to the main ENet+H: chosen lambda,
     nonzero characteristics per build; R^2 (GKX, cs) for all / top / bottom 1,000; H-L Sharpe EW / VW.
  11. One-month skip (bid-ask bounce check; extra rows with holding = 'one-month skip' in gkx_robust_portfolios.csv):
     18's skip_month, deciles formed at t held over t+2, for every signal in the base, price >= $5 and >= NYSE p20
     variants; its 1987-2016 period starts in February 1987.
  10. Spanning: each model's H-L regressed on FF5 + momentum and the pure-reversal H-L (same variant and weighting),
     NW 6: alpha, reversal loading, R^2 (gkx_robust_spanning.csv).
  9. Timing checks: ret_exc_lead1m (t) against ret_exc (t+1) of the same stock (alignment); ret_1_0 (t) against
     ret_exc (t) and ret_exc_lead1m (t).
Outputs in <results>/tables: gkx_robust_{missing,portfolios,composition,importance,lambda_builds,lambda,timing}.csv.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PERIODS = {"1987-2016": (1987, 2016), "1987-2001": (1987, 2001), "2002-2016": (2002, 2016)}
ABOVE_P20 = ["small", "large", "mega"]
SKIP_VARIANTS = ["base", "price >= $5", "size >= NYSE p20"]


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T05, E06, E18 = load_src("05_train"), load_src("06_evaluate"), load_src("18_gkx_evaluate")


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def sr(x):
    return E06.sharpe(x) if len(x) > 2 and np.std(x) > 0 else np.nan


def leg_stats(ret, ff, period):
    lo, hi = PERIODS[period]
    keep = (ret.index.year >= lo) & (ret.index.year <= hi)
    r = ret[keep]
    long, short, hl = r[10], -r[1], r["HL"]
    a = E18.hl_stats(hl, ff)
    return {"months": len(r), "hl_mean": hl.mean(), "hl_sd": hl.std(ddof=1), "hl_sharpe": sr(hl),
            "hl_alpha_m": a["alpha_m"], "hl_alpha_t": a["alpha_t"],
            "long_mean": long.mean(), "long_sd": long.std(ddof=1), "long_sharpe": sr(long),
            "short_mean": short.mean(), "short_sd": short.std(ddof=1), "short_sharpe": sr(short)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", default=str(ROOT / "data" / "gkx_panel.parquet"))
    parser.add_argument("--clean", default=str(ROOT / "data" / "clean.parquet"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--ff", default=str(ROOT / "data" / "ff"))
    parser.add_argument("--lambda-model", default="enet_h_lam1e-06")
    args = parser.parse_args()
    res = Path(args.results)
    tables = res / "tables"
    models = ["enet_h", "gbrt_h"]
    lam_file = res / "predictions" / "gkx" / f"{args.lambda_model}.parquet"
    if lam_file.exists():
        models.append(args.lambda_model)
    preds = {}
    for m in models:
        f = res / "predictions" / "gkx" / f"{m}.parquet"
        man = json.loads(f.with_name(f.stem + ".manifest.json").read_text())
        check(man["panel_sha256"] == T05.file_sha256(args.panel) and man["universe"] == "all"
              and (man["test_start"], man["test_end"]) == (1987, 2016), f"{m}: manifest does not match the main run")
        p = pd.read_parquet(f, columns=["id", "eom", "pred", "build_year"])
        p["eom"] = pd.to_datetime(p["eom"])
        preds[m] = p
    lo, hi = pd.Timestamp("1986-12-31"), pd.Timestamp("2016-11-30")
    cols = ["id", "eom", "ret_exc_lead1m", "ret_exc_lead1m_raw", "ret_exc_lead1m_suspect", "me", "delisted", "top1000",
            "bottom1000", "size_grp", "ret_1_0"]
    panel = pd.read_parquet(args.panel, columns=cols, filters=[("eom", ">=", lo.date()), ("eom", "<=", hi.date())])
    panel = panel.rename(columns={"ret_1_0": "ret_1_0_rank"})
    panel["eom"] = pd.to_datetime(panel["eom"])
    con = duckdb.connect()
    raw = con.execute(f"""SELECT id, eom, prc, ret_1_0 FROM read_parquet('{args.clean}')
                          WHERE eom BETWEEN DATE '{lo.date()}' AND DATE '{hi.date()}'""").df()
    raw["eom"] = pd.to_datetime(raw["eom"])
    panel = panel.merge(raw, on=["id", "eom"], how="left", validate="1:1")
    panel["ret_month"] = panel["eom"] + pd.offsets.MonthEnd(1)
    elig = panel[~panel["delisted"].astype(bool)].copy()
    ff = E06.load_factors(Path(args.ff), pd.DatetimeIndex(sorted(elig["ret_month"].unique())))

    # NYSE 20th percentile check: JKP's size_grp against our own breakpoint
    nyse = con.execute(f"""
        WITH c AS (SELECT c.id, c.eom, c.me, r.crsp_exchcd FROM read_parquet('{args.clean}') c
                   JOIN (SELECT id, eom, crsp_exchcd FROM read_parquet('{ROOT}/data/raw_parquet/*.parquet')
                         WHERE excntry = 'USA' AND source_crsp = 1) r ON r.id = c.id AND r.eom = c.eom
                   WHERE c.eom BETWEEN DATE '{lo.date()}' AND DATE '{hi.date()}')
        SELECT eom, quantile_cont(me, 0.2) AS p20 FROM c WHERE crsp_exchcd = 1 GROUP BY eom""").df()
    nyse["eom"] = pd.to_datetime(nyse["eom"])
    e2 = elig.merge(nyse, on="eom", how="left")
    agree = float(((e2["me"] >= e2["p20"]) == e2["size_grp"].isin(ABOVE_P20)).mean())

    variants = {
        "base": lambda d: d,
        "missing returns at -30%": lambda d: d.assign(ret_exc_lead1m=d["ret_exc_lead1m"].fillna(-0.30)),
        "suspect returns at raw value": lambda d: d.assign(ret_exc_lead1m=np.where(
            d["ret_exc_lead1m_suspect"], d["ret_exc_lead1m_raw"], d["ret_exc_lead1m"])),
        "price >= $5": lambda d: d[d["prc"] >= 5],
        "size >= NYSE p20": lambda d: d[d["size_grp"].isin(ABOVE_P20)],
        "price >= $5 and size >= NYSE p20": lambda d: d[(d["prc"] >= 5) & d["size_grp"].isin(ABOVE_P20)],
        "top 1000": lambda d: d[d["top1000"]],
    }
    signals = {m: preds[m] for m in models}
    rev = elig[["id", "eom"]].assign(pred=-elig["ret_1_0"])
    signals["reversal (-ret_1_0)"] = rev[rev["pred"].notna()]

    rows, comp, miss, series = [], [], [], {}
    for name, sig in signals.items():
        d0 = elig.merge(sig[["id", "eom", "pred"]], on=["id", "eom"], how="inner", validate="1:1")
        if name in preds:
            check(len(d0) == len(elig), f"{name}: eligible rows without a prediction")
        for vname, f in variants.items():
            if name == args.lambda_model and vname != "base":
                continue
            dv = f(d0)
            dd = E18.deciles(dv)
            # composition of the EW legs (count shares)
            if vname in ("base", "price >= $5", "size >= NYSE p20"):
                for dec, leg in ((10, "long"), (1, "short")):
                    g = dd[dd["decile"] == dec]
                    comp.append({"signal": name, "variant": vname, "leg": leg,
                                 "stocks_per_month": g.groupby("eom").size().mean(),
                                 "share_micro_nano": float((~g["size_grp"].isin(ABOVE_P20)).mean()),
                                 "share_nano": float((g["size_grp"] == "nano").mean()),
                                 "share_price_below_5": float((g["prc"] < 5).mean()),
                                 "median_price": float(g["prc"].median()), "median_me": float(g["me"].median()),
                                 "mean_ret_1_0": float(g["ret_1_0"].mean())})
            if vname == "base":
                held = dd[dd["decile"].isin([1, 10])].copy()
                held["w_ew"] = 1 / held.groupby(["eom", "decile"])["id"].transform("size")
                held["w_vw"] = held["me"] / held.groupby(["eom", "decile"])["me"].transform("sum")
                months = held["eom"].nunique()
                for dec, leg in ((10, "long"), (1, "short")):
                    g = held[held["decile"] == dec]
                    mm = g["ret_exc_lead1m"].isna()
                    miss.append({"signal": name, "leg": leg, "held_stock_months": len(g), "missing": int(mm.sum()),
                                 "missing_share": float(mm.mean()),
                                 "missing_from_suspect_rule": int((mm & g["ret_exc_lead1m_suspect"]).sum()),
                                 "missing_ew_weight_per_month": float(g.loc[mm, "w_ew"].sum() / months),
                                 "missing_vw_weight_per_month": float(g.loc[mm, "w_vw"].sum() / months),
                                 "suspect_raw_mean": float(g.loc[g["ret_exc_lead1m_suspect"], "ret_exc_lead1m_raw"].mean())
                                 if g["ret_exc_lead1m_suspect"].any() else np.nan})
            for wgt in ("EW", "VW"):
                ret, pred, hl = E18.portfolios(dd, wgt)
                series[(name, vname, wgt)] = ret["HL"]
                for per in PERIODS:
                    rows.append({"signal": name, "variant": vname, "weighting": wgt, "holding": "no skip", "period": per,
                                 "stocks_per_month": dd.groupby("eom").size().mean(), **leg_stats(ret, ff, per)})
                if vname in SKIP_VARIANTS:  # one-month skip (bid-ask bounce check), extra rows
                    hs = E18.skip_month(dd, panel)
                    ret_s = E18.portfolios(hs, wgt)[0]
                    for per in PERIODS:
                        rows.append({"signal": name, "variant": vname, "weighting": wgt, "holding": "one-month skip",
                                     "period": per, "stocks_per_month": hs.groupby("eom").size().mean(),
                                     **leg_stats(ret_s, ff, per)})
        print(f"{name}: done", flush=True)
    port = pd.DataFrame(rows)

    # spanning: each model's H-L on FF5 + momentum and the pure-reversal H-L of the same variant and weighting
    import statsmodels.api as sm
    span = []
    for m in models:
        for vname in ("base", "price >= $5", "size >= NYSE p20"):
            for wgt in ("EW", "VW"):
                if (m, vname, wgt) not in series:
                    continue
                y = series[(m, vname, wgt)]
                X = ff.loc[y.index, E06.FACTORS].assign(REV=series[("reversal (-ret_1_0)", vname, wgt)])
                fit = sm.OLS(y.to_numpy(), sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": E06.NW_LAGS})
                span.append({"signal": m, "variant": vname, "weighting": wgt, "alpha_m": fit.params["const"],
                             "alpha_t": fit.tvalues["const"], "beta_rev": fit.params["REV"], "t_rev": fit.tvalues["REV"],
                             "r2": fit.rsquared})

    # average correlation of the predictions with the reversal signal
    corr_rows = []
    for m in models:
        d0 = elig.merge(preds[m][["id", "eom", "pred"]], on=["id", "eom"])
        c = d0.groupby("eom").apply(lambda g: g["pred"].corr(-g["ret_1_0_rank"]), include_groups=False)
        corr_rows.append({"signal": m, "mean_monthly_corr_with_minus_ret_1_0_rank": float(c.mean()),
                          "min": float(c.min()), "max": float(c.max())})

    # importance averaged over builds
    imp_rows = []
    gimp = pd.read_csv(tables / "gkx_gbrt_h_importance.csv")
    g = gimp.groupby("feature").agg(mean_gain_share=("gain_share", "mean")).reset_index()
    rank1 = gimp.loc[gimp.groupby("build_year")["gain_share"].idxmax(), "feature"].value_counts()
    g["builds_rank1"] = g["feature"].map(rank1).fillna(0).astype(int)
    g = g.sort_values("mean_gain_share", ascending=False).reset_index(drop=True)
    for i, r in g.head(10).iterrows():
        imp_rows.append({"model": "gbrt_h", "rank": i + 1, "feature": r["feature"], "measure": "mean gain share",
                         "value": r["mean_gain_share"], "builds_rank1": r["builds_rank1"]})
    # ENet standardised coefficients: sd of each feature and of y over each build's training rows
    eimp = pd.read_csv(tables / "gkx_enet_h_importance.csv")
    feats = list(eimp.loc[eimp["build_year"] == eimp["build_year"].min(), "feature"])
    agg = ", ".join(f'sum("{c}") AS "s_{c}", sum(power("{c}", 2)) AS "q_{c}"' for c in feats)
    mom = con.execute(f"""SELECT eom, count(*) AS n, sum(ret_exc_lead1m) AS sy, sum(power(ret_exc_lead1m, 2)) AS qy, {agg}
                          FROM read_parquet('{args.panel}') WHERE ret_exc_lead1m IS NOT NULL GROUP BY eom""").df()
    mom["eom"] = pd.to_datetime(mom["eom"])
    mom["ret_month"] = mom["eom"] + pd.offsets.MonthEnd(1)
    std_rows = []
    for b in sorted(eimp["build_year"].unique()):
        t = mom[mom["ret_month"] <= pd.Timestamp(f"{b - 12}-12-31")]
        n = t["n"].sum()
        sd_y = np.sqrt(t["qy"].sum() / n - (t["sy"].sum() / n) ** 2)
        sd_x = np.array([np.sqrt(max(t[f"q_{c}"].sum() / n - (t[f"s_{c}"].sum() / n) ** 2, 0.0)) for c in feats])
        e = eimp[eimp["build_year"] == b].set_index("feature").loc[feats, "coef"].to_numpy()
        std_rows.append(pd.DataFrame({"build_year": b, "feature": feats, "std_coef": e * sd_x / sd_y}))
    std = pd.concat(std_rows)
    both = std.merge(eimp[["build_year", "feature", "std_coef"]], on=["build_year", "feature"], suffixes=("", "_17"))
    check(len(both) == len(eimp) and np.abs(both["std_coef"] - both["std_coef_17"]).max() < 1e-5,
          "standardised coefficients differ from 17's")
    std_sum = std.assign(abs_std=std["std_coef"].abs()).groupby("feature").agg(
        mean_abs_std_coef=("abs_std", "mean"), mean_std_coef=("std_coef", "mean"),
        builds_nonzero=("std_coef", lambda s: int((s != 0).sum()))).reset_index()
    tot = std_sum["mean_abs_std_coef"].sum()
    std_sum = std_sum.sort_values("mean_abs_std_coef", ascending=False).reset_index(drop=True)
    top_by_build = std.assign(a=std["std_coef"].abs()).sort_values(["build_year", "a"], ascending=[True, False]) \
        .groupby("build_year").head(1)["feature"].value_counts()
    for i, r in std_sum.head(10).iterrows():
        imp_rows.append({"model": "enet_h", "rank": i + 1, "feature": r["feature"],
                         "measure": "mean |standardised coefficient|", "value": r["mean_abs_std_coef"],
                         "mean_signed": r["mean_std_coef"], "share_of_total": r["mean_abs_std_coef"] / tot,
                         "builds_nonzero": r["builds_nonzero"], "builds_rank1": int(top_by_build.get(r["feature"], 0))})
    for r in imp_rows:
        if r["model"] == "gbrt_h":
            r["share_of_total"] = r["value"]
    imp = pd.DataFrame(imp_rows)

    # lambda sensitivity
    lam_rows, lam_builds = [], pd.DataFrame()
    if args.lambda_model in models:
        fm = pd.read_csv(tables / "gkx_enet_h_fits.csv")
        fx = pd.read_csv(tables / f"gkx_{args.lambda_model}_fits.csv")
        lam_builds = fm[["build_year", "lam", "n_used", "val_r2", "at_edge"]].merge(
            fx[["build_year", "lam", "n_used", "val_r2", "at_edge"]], on="build_year", suffixes=("_main", "_ext"))
        full = panel[panel["ret_exc_lead1m"].notna()]
        for m in ["enet_h", args.lambda_model]:
            d = full.merge(preds[m], on=["id", "eom"])
            d["ret_month"] = d["eom"] + pd.offsets.MonthEnd(1)
            row = {"model": m}
            for s in ("all", "top1000", "bottom1000"):
                ds = d if s == "all" else d[d[s]]
                y, f = ds["ret_exc_lead1m"].to_numpy(), ds["pred"].to_numpy()
                row[f"r2_gkx_{s}"] = T05.r2_oos(y, f)
                row[f"r2_cs_{s}"] = T05.r2_cs(y, f, T05.month_index(ds["ret_month"]))
            for wgt in ("EW", "VW"):
                x = port[(port["signal"] == m) & (port["variant"] == "base") & (port["weighting"] == wgt)
                         & (port["period"] == "1987-2016") & (port["holding"] == "no skip")].iloc[0]
                row[f"hl_sharpe_{wgt}"], row[f"hl_mean_{wgt}"] = x["hl_sharpe"], x["hl_mean"]
            b = lam_builds
            sfx = "_main" if m == "enet_h" else "_ext"
            row.update({"lam_median": b[f"lam{sfx}"].median(), "lam_min": b[f"lam{sfx}"].min(),
                        "builds_at_lower_edge": int((b[f"lam{sfx}"] <= (1e-4 if m == "enet_h" else 1e-6) * 1.0001).sum()),
                        "nonzero_median": b[f"n_used{sfx}"].median(), "nonzero_min": b[f"n_used{sfx}"].min(),
                        "nonzero_max": b[f"n_used{sfx}"].max(),
                        "builds_same_lambda": int(np.isclose(b["lam_main"], b["lam_ext"], rtol=1e-9).sum())})
            lam_rows.append(row)

    # timing checks on the whole panel (1960-2016)
    tim = con.execute(f"""
        WITH p AS (SELECT id, eom, ret_exc_lead1m_raw AS lead, ret_exc_lead1m_jkp AS lead_jkp FROM read_parquet('{args.panel}')),
             c AS (SELECT id, eom, ret_exc, ret_1_0 FROM read_parquet('{args.clean}'))
        SELECT count(*) AS pairs,
               avg((abs(p.lead_jkp - n.ret_exc) < 1e-8)::int) AS share_jkp_lead_equals_next_ret_exc,
               avg((abs(p.lead - n.ret_exc) < 1e-8)::int) AS share_lead_equals_next_ret_exc,
               corr(p.lead, n.ret_exc) AS corr_lead_next_ret_exc
        FROM p JOIN c n ON n.id = p.id AND n.eom = last_day(p.eom + INTERVAL 1 MONTH)
        WHERE p.lead IS NOT NULL AND n.ret_exc IS NOT NULL""").df().iloc[0].to_dict()
    tim2 = con.execute(f"""
        SELECT corr(c.ret_1_0, c.ret_exc) AS corr_ret_1_0_ret_exc_same_month,
               corr(c.ret_1_0, p.ret_exc_lead1m) AS corr_ret_1_0_next_month_return
        FROM read_parquet('{args.clean}') c JOIN read_parquet('{args.panel}') p ON p.id = c.id AND p.eom = c.eom
        WHERE c.ret_1_0 IS NOT NULL AND c.ret_exc IS NOT NULL AND p.ret_exc_lead1m IS NOT NULL""").df().iloc[0].to_dict()
    timing = pd.DataFrame([{**tim, **tim2, "size_grp_agrees_with_own_nyse_p20": agree,
                            **{f"corr_{r['signal']}_with_minus_ret_1_0_rank": r["mean_monthly_corr_with_minus_ret_1_0_rank"]
                               for r in corr_rows}}]).T.reset_index()
    timing.columns = ["check", "value"]

    port.to_csv(tables / "gkx_robust_portfolios.csv", index=False, float_format="%.6g")
    pd.DataFrame(miss).to_csv(tables / "gkx_robust_missing.csv", index=False, float_format="%.6g")
    pd.DataFrame(comp).to_csv(tables / "gkx_robust_composition.csv", index=False, float_format="%.6g")
    imp.to_csv(tables / "gkx_robust_importance.csv", index=False, float_format="%.6g")
    if lam_rows:
        lam_builds.to_csv(tables / "gkx_robust_lambda_builds.csv", index=False, float_format="%.6g")
        pd.DataFrame(lam_rows).to_csv(tables / "gkx_robust_lambda.csv", index=False, float_format="%.6g")
    timing.to_csv(tables / "gkx_robust_timing.csv", index=False, float_format="%.6g")
    pd.DataFrame(span).to_csv(tables / "gkx_robust_spanning.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 250)
    print(port[port["variant"].isin(SKIP_VARIANTS)].pivot_table(
        index=["signal", "variant", "weighting"], columns=["holding", "period"], values="hl_sharpe").round(3).to_string())
    show = port[(port["period"] == "1987-2016") & (port["holding"] == "no skip")].set_index(["signal", "variant", "weighting"])[
        ["stocks_per_month", "hl_mean", "hl_sharpe", "long_mean", "long_sharpe", "short_mean", "short_sharpe", "hl_alpha_t"]]
    print(show.round(4).to_string())
    print(port[(port["variant"] == "base") & (port["holding"] == "no skip")].pivot_table(index=["signal", "weighting"], columns="period",
                                                          values="hl_sharpe").round(3).to_string())
    print(pd.DataFrame(miss).round(5).to_string(index=False))
    print(pd.DataFrame(comp).round(3).to_string(index=False))
    print(imp.round(4).to_string(index=False))
    if lam_rows:
        print(pd.DataFrame(lam_rows).round(5).T.to_string())
    print(timing.to_string(index=False))
    print(pd.DataFrame(span).round(4).to_string(index=False))
    print(f"Wrote gkx_robust_* tables to {tables}")


if __name__ == "__main__":
    main()
