"""Step 18: evaluation of the Gu, Kelly & Xiu (2020) replication (reads 16's panel and 17's predictions; never refits).

Usage:
    python src/18_gkx_evaluate.py [--panel data/gkx_panel.parquet] [--results results] [--clean data/clean.parquet]
                                  [--models enet_h gbrt_h] [--ff data/ff] [--variant _sqval]

--variant _sqval evaluates 17's squared-error sensitivity in the same way: predictions <model>_sqval, tables gkx_sqval_*.

Test period: return months 1987-2016 (from 17's manifests). Pre-committed in CLAUDE.md ("GKX replication").
  - R^2: GKX's pooled R^2oos = 1 - sum (y - f)^2 / sum y^2 (eq. 19; the headline of this comparison) and our r2_cs,
    for all stocks, the top 1,000 and the bottom 1,000 by me (each month), all from the one all-stock model (p. 2252);
    pooled and per test year. Rows with a target only.
  - Deciles: each month the eligible stocks (prediction, return month in the test period, not delisting during month t,
    known at t) are sorted by prediction, ties broken by 04's seeded key; decile d = the stocks at positions
    [n (d-1)/10, n d/10). Value weights: me at t, uncapped; equal weights. A held missing return counts as 0 (04).
    Per decile and H-L (= decile 10 - decile 1): Pred (weighted mean prediction), Avg, SD (monthly, %), Sharpe (x sqrt 12).
    Also within the top 1,000 (ours; no GKX counterpart) and without microcaps (>= NYSE 20th percentile by JKP's size_grp;
    GKX's IA Table A.10).
  - H-L also (GKX Table 8): max drawdown on cumulative log returns (max over t1 <= t2 of Y_t1 - Y_t2), the worst monthly
    return, turnover (GKX p. 2268: mean over months of sum_i |w_i,t+1 - w_i,t (1 + r_i,t+1) / (1 + sum_j w_j,t r_j,t+1)|
    with w the H-L weights, +1 long and -1 short; also with each side scaled to 0.5, which GKX's levels suggest), FF5 + momentum alpha (monthly %, NW 6 lags), its R^2 and the
    annualised information ratio (alpha / residual sd x sqrt 12).
  - One-month skip (bid-ask bounce check; extra rows, gkx_hl_skip.csv): deciles formed at t held over t+2 (see
    skip_month), all stocks and >= NYSE p20, EW and VW, next to the no-skip H-L over the same months.
  - Diebold-Mariano (GKX eq. 20): d_t = mean over stocks of e_ENet^2 - e_GBRT^2, DM = mean(d) / NW(6) se; positive means
    GBRT+H is more accurate (GKX Table 3: 1.40). All, top and bottom 1,000.
  - GKX comparison table with table and page references.
  - Month-label diagnostics (CLAUDE.md, fixed before the run) and their four triggers. Ranks: GBRT+H by gain, ENet+H by
    |standardised coefficient| (coef x sd(x) / sd(y), training rows). The first trigger is defined by gain, so ENet+H's
    count is descriptive. The missing-group trigger uses 17's upper bound (zero_gain_share_ub: all splits at 0); 17's
    direct measure (missing_excess) is reported next to it.
  - Size decomposition (v2, descriptive; gkx_size_r2.csv), for all, top and bottom 1,000: the R^2 of a constant forecast
    (each build's training mean); the slope of y on f without intercept and the R^2 at that ex-post scale; the within-month
    slope; and R^2 = within + between, within = sum[d^2 - (d - p)^2] / sum y^2 (d, p: y, f demeaned within the month and
    sample), between = sum n [ybar^2 - (ybar - fbar)^2] / sum y^2.
Outputs in <results>/tables: gkx_r2.csv, gkx_r2_yearly.csv, gkx_portfolios.csv, gkx_hl.csv, gkx_dm.csv,
gkx_size_r2.csv, gkx_comparison.{csv,md}, gkx_month_label_builds.csv, gkx_month_label_watch.csv, gkx_month_label_summary.csv; monthly H-L
returns (aggregates) gkx_hl_monthly.csv.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
WATCH = ["ni_inc8q", "f_score", "div12m_me", "lti_gr1a", "sti_gr1a", "eqpo_me", "rd_sale", "rd_me", "inv_gr1a", "rd5_at"]
ONE_SIDED = ["div12m_me"]  # never negative; 89% of its test rows at 0 are real zero dividends, not missing values: its
# missing_excess is the jump between non-payers and the lowest payers, not a measure of the missing group
TRIGGER_N_BUILDS, MIN_DISTINCT, FEW_TREES, BETWEEN_SHARE = 5, 50, 20, 0.5

# GKX (2020) numbers, percent (RFS 33(5); IA = Internet Appendix); every number checked against the PDFs on 2026-12-26
GKX = [
    # measure, sample, enet_h, gbrt_h, source
    ("R2oos", "all", 0.11, 0.34, "Table 1, p. 2250"),
    ("R2oos", "top1000", 0.25, 0.52, "Table 1, p. 2250"),
    ("R2oos", "bottom1000", 0.20, 0.32, "Table 1, p. 2250"),
    ("H-L Pred (monthly %)", "VW", 1.70, 1.56, "Table 7, p. 2266"),
    ("H-L Avg (monthly %)", "VW", 0.60, 0.99, "Table 7, p. 2266"),
    ("H-L SD (monthly %)", "VW", 5.37, 4.22, "Table 7, p. 2266"),
    ("H-L Sharpe (annual)", "VW", 0.39, 0.81, "Table 7, p. 2266"),
    ("H-L Pred (monthly %)", "EW", 1.76, 1.68, "IA Table A.9, p. 25"),
    ("H-L Avg (monthly %)", "EW", 2.11, 2.14, "IA Table A.9, p. 25"),
    ("H-L SD (monthly %)", "EW", 5.50, 4.28, "IA Table A.9, p. 25"),
    ("H-L Sharpe (annual)", "EW", 1.33, 1.73, "IA Table A.9, p. 25"),
    ("Max drawdown (%)", "VW", 60.71, 48.75, "Table 8, p. 2267"),
    ("Worst month (%)", "VW", 27.40, 21.83, "Table 8, p. 2267"),
    ("Turnover (%)", "VW", 151.59, 143.53, "Table 8, p. 2267"),
    ("Turnover, each side scaled to 0.5 (%)", "VW", 151.59, 143.53, "Table 8, p. 2267 (GKX-comparable scaling)"),
    ("FF5+Mom alpha (monthly %)", "VW", -0.23, 0.66, "Table 8, p. 2267"),
    ("FF5+Mom alpha t", "VW", -0.89, 3.11, "Table 8, p. 2267"),
    ("FF5+Mom R2 (%)", "VW", 28.04, 20.68, "Table 8, p. 2267"),
    ("Information ratio", "VW", -0.17, 0.61, "Table 8, p. 2267"),
    ("Max drawdown (%)", "EW", 33.70, 37.19, "Table 8, p. 2267"),
    ("Worst month (%)", "EW", 32.35, 22.34, "Table 8, p. 2267"),
    ("Turnover (%)", "EW", 142.78, 134.24, "Table 8, p. 2267"),
    ("Turnover, each side scaled to 0.5 (%)", "EW", 142.78, 134.24, "Table 8, p. 2267 (GKX-comparable scaling)"),
    ("FF5+Mom alpha (monthly %)", "EW", 1.32, 1.87, "Table 8, p. 2267"),
    ("FF5+Mom alpha t", "EW", 4.77, 8.19, "Table 8, p. 2267"),
    ("FF5+Mom R2 (%)", "EW", 20.89, 11.19, "Table 8, p. 2267"),
    ("Information ratio", "EW", 0.93, 1.60, "Table 8, p. 2267"),
    ("H-L Pred (monthly %)", "EW, >= NYSE p20 stocks", 1.70, 1.57, "IA Table A.10, p. 26 (*)"),
    ("H-L Avg (monthly %)", "EW, >= NYSE p20 stocks", 1.27, 1.58, "IA Table A.10, p. 26 (*)"),
    ("H-L SD (monthly %)", "EW, >= NYSE p20 stocks", 4.90, 3.86, "IA Table A.10, p. 26 (*)"),
    ("H-L Sharpe (annual)", "EW, >= NYSE p20 stocks", 0.90, 1.42, "IA Table A.10, p. 26 (*)"),
]
GKX_A10 = ("(*) IA Table A.10 excludes stocks below the 20th percentile of NYSE size. Its title says \"Equally Weighted, Excluding "
           "Microcaps\" but its note says \"All portfolios are value weighted\". The main text (p. 2265) says it \"reports "
           "equal-weight portfolio results\", so it is read as equal-weighted.")
GKX_DM = (1.40, "Table 3, p. 2253 (ENet+H row, GBRT+H column)")
GKX_FIG3 = "Fig. 3, p. 2251: ENet+H typically < 5 features in the first 10 test years, 20-40 after 2000 (p. 2250); GBRT+H about 30, rising to 50"


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T05, E06 = load_src("05_train"), load_src("06_evaluate")


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def nw_mean(x, lags=6):
    x = np.asarray(x, float)
    res = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.params[0]), float(res.tvalues[0])


def r2_rows(d, model, sample, by_year=False):
    out = []
    groups = d.groupby(d["ret_month"].dt.year) if by_year else [("all", d)]
    for key, g in groups:
        y, f = g["ret_exc_lead1m"].to_numpy(), g["pred"].to_numpy()
        m = T05.month_index(g["ret_month"])
        out.append({"model": model, "sample": sample, **({"year": key} if by_year else {}), "rows": len(g),
                    "r2_gkx": T05.r2_oos(y, f), "r2_cs": T05.r2_cs(y, f, m)})
    return out


def size_rows(d, model, sample):
    """The size decomposition (module docstring); d has ret_exc_lead1m, pred, const and ret_month."""
    y, f, c = (d[k].to_numpy(np.float64) for k in ("ret_exc_lead1m", "pred", "const"))
    m = pd.factorize(d["ret_month"])[0]
    n = np.bincount(m)
    ybar, fbar, cbar = (np.bincount(m, weights=v) / n for v in (y, f, c))
    dy, df, yy = y - ybar[m], f - fbar[m], float(y @ y)
    within = float(dy @ dy - (dy - df) @ (dy - df)) / yy
    between = float((n * (ybar ** 2 - (ybar - fbar) ** 2)).sum()) / yy
    r2 = T05.r2_oos(y, f)
    check(abs(within + between - r2) < 1e-10, "within + between differ from the R^2")
    return {"model": model, "sample": sample, "rows": len(d), "r2_gkx": r2, "within": within, "between": between,
            "r2_constant": T05.r2_oos(y, c), "slope": float(f @ y / (f @ f)), "r2_best_scale": float((f @ y) ** 2 / (f @ f) / yy),
            "slope_within": float(df @ dy / (df @ df)), "corr_within": float(df @ dy / np.sqrt((df @ df) * (dy @ dy))),
            "within_best_scale": float((df @ dy) ** 2 / (df @ df)) / yy,
            "mean_y": y.mean(), "mean_pred": f.mean(), "mean_const": c.mean(), "sd_y": y.std(),
            "sd_pred_within": float(np.sqrt(df @ df / len(d)))}


def deciles(d):
    """Adds 'decile' (1..10) to the eligible rows d (one month or many), ties by 04's seeded key."""
    key = pd.DataFrame({"id": d["id"].astype("int64").to_numpy(),
                        "month": (d["eom"].dt.year * 12 + d["eom"].dt.month).astype("int64").to_numpy()})
    d = d.assign(tie=pd.util.hash_pandas_object(key, index=False, hash_key=f"{SEED:016d}").to_numpy())
    d = d.sort_values(["eom", "pred", "tie"], kind="mergesort")
    n = d.groupby("eom")["id"].transform("size").to_numpy()
    pos = d.groupby("eom").cumcount().to_numpy()
    d["decile"] = np.floor(pos * 10 / n).astype(int) + 1
    return d


def portfolios(d, weighting):
    """Monthly decile returns and predictions, and the H-L weights for turnover."""
    d = d.copy()
    d["r"] = d["ret_exc_lead1m"].fillna(0.0)
    d["w0"] = d["me"] if weighting == "VW" else 1.0
    d["w"] = d["w0"] / d.groupby(["eom", "decile"])["w0"].transform("sum")
    d["wr"], d["wp"] = d["w"] * d["r"], d["w"] * d["pred"]
    dec = d.groupby(["ret_month", "decile"])[["wr", "wp"]].sum().unstack("decile")
    ret, pred = dec["wr"], dec["wp"]
    ret["HL"], pred["HL"] = ret[10] - ret[1], pred[10] - pred[1]
    hl = d[d["decile"].isin([1, 10])][["id", "ret_month", "decile", "w", "r"]].copy()
    hl["w"] = np.where(hl["decile"] == 10, hl["w"], -hl["w"])
    return ret, pred, hl


def turnover_gkx(hl, scale=1.0):
    """GKX p. 2268, on the H-L weights (long +1, short -1; scale 0.5: each side 0.5, gross exposure 1)."""
    months = sorted(hl["ret_month"].unique())
    by = {m: g.set_index("id") for m, g in hl.groupby("ret_month")}
    tos = []
    for a, b in zip(months[:-1], months[1:]):
        ga, gb = by[a].assign(w=lambda g: g["w"] * scale), by[b].assign(w=lambda g: g["w"] * scale)
        drift = ga["w"] * (1 + ga["r"]) / (1 + (ga["w"] * ga["r"]).sum())
        both = pd.concat([drift.rename("old"), gb["w"].rename("new")], axis=1).fillna(0.0)
        tos.append(np.abs(both["new"] - both["old"]).sum())
    return float(np.mean(tos))


def skip_month(dd, panel):
    """One-month skip (bid-ask bounce check): deciles formed at t (dd, from deciles()) are opened at the end of t+1 and held
    over month t+2. A stock without a row at t+1, or delisting during t+1 (known at the end of t+1), cannot be bought and
    is dropped; value weights use me at t+1; a missing month-t+2 return counts as 0 (04). Returns rows ready for
    portfolios(): eom = t (the decile's formation month), ret_month = t+2. Formation months whose t+1 row is outside the
    panel are dropped."""
    nxt = panel[["id", "eom", "me", "ret_exc_lead1m", "delisted"]].rename(
        columns={"eom": "eom_next", "me": "me_next", "ret_exc_lead1m": "ret_next", "delisted": "delisted_next"})
    h = dd.drop(columns=["me", "ret_exc_lead1m"]).assign(eom_next=dd["eom"] + pd.offsets.MonthEnd(1))
    h = h[h["eom_next"] <= panel["eom"].max()].merge(nxt, on=["id", "eom_next"], how="inner", validate="1:1")
    h = h[~h["delisted_next"].astype(bool)]
    return h.assign(me=h["me_next"], ret_exc_lead1m=h["ret_next"], ret_month=h["eom"] + pd.offsets.MonthEnd(2))


def hl_stats(r, ff):
    y = np.log1p(r.to_numpy())
    cum = np.concatenate([[0.0], np.cumsum(y)])
    maxdd = float(np.max(np.maximum.accumulate(cum) - cum))
    X = sm.add_constant(ff.loc[r.index, E06.FACTORS])
    res = sm.OLS(r.to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": E06.NW_LAGS})
    alpha = float(res.params["const"])
    resid_sd = float(np.std(res.resid, ddof=X.shape[1]))
    return {"max_drawdown": maxdd, "worst_month": float(-r.min()), "alpha_m": alpha, "alpha_t": float(res.tvalues["const"]),
            "ff_r2": float(res.rsquared), "info_ratio": alpha / resid_sd * np.sqrt(12)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", default=str(ROOT / "data" / "gkx_panel.parquet"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--clean", default=str(ROOT / "data" / "clean.parquet"))
    parser.add_argument("--models", nargs="+", default=["enet_h", "gbrt_h"])
    parser.add_argument("--ff", default=str(ROOT / "data" / "ff"))
    parser.add_argument("--variant", choices=["", "_sqval"], default="", help="17's sensitivity to evaluate")
    args = parser.parse_args()
    var = args.variant
    pre = f"gkx{var}"  # table prefix
    res = Path(args.results)
    tables = res / "tables"
    preds, manifests = {}, {}
    for m in args.models:
        f = res / "predictions" / "gkx" / f"{m}{var}.parquet"
        manifests[m] = json.loads(f.with_name(f.stem + ".manifest.json").read_text())
        check(manifests[m]["panel_sha256"] == T05.file_sha256(args.panel), f"{m}: predictions are from another panel")
        p = pd.read_parquet(f)
        p["eom"], p["ret_month"] = pd.to_datetime(p["eom"]), pd.to_datetime(p["ret_month"])
        preds[m] = p
    t0, t1 = {manifests[m]["test_start"] for m in args.models}, {manifests[m]["test_end"] for m in args.models}
    universe = {manifests[m]["universe"] for m in args.models}
    check(len(t0) == len(t1) == len(universe) == 1, "models differ in test period or universe")
    t0, t1, universe = t0.pop(), t1.pop(), universe.pop()
    lo, hi = pd.Timestamp(f"{t0 - 1}-12-31"), pd.Timestamp(f"{t1}-11-30")
    panel = pd.read_parquet(args.panel, columns=["id", "eom", "ret_exc_lead1m", "me", "delisted", "top1000", "bottom1000",
                                                 "size_grp"],
                            filters=[("eom", ">=", lo.date()), ("eom", "<=", hi.date())])
    panel["eom"] = pd.to_datetime(panel["eom"])
    if universe == "top1000":
        panel = panel[panel["top1000"]]
    samples = ["all", "top1000", "bottom1000"] if universe == "all" else ["top1000"]
    ff = E06.load_factors(Path(args.ff), pd.DatetimeIndex(sorted(preds[args.models[0]]["ret_month"].unique())))

    r2, r2y, port, hls, hlm, data, skip, size = [], [], [], [], [], {}, [], []
    tag = "" if universe == "all" else "_top1000"
    for m in args.models:
        d = panel.merge(preds[m][["id", "eom", "ret_month", "pred", "build_year"]], on=["id", "eom"], how="left",
                        validate="1:1")
        check(d["pred"].notna().all(), f"{m}: panel rows without a prediction in the test period")
        data[m] = d
        dy = d[d["ret_exc_lead1m"].notna()]
        fits = pd.read_csv(tables / f"gkx_{m}{var}{tag}_fits.csv")
        dy = dy.assign(const=dy["build_year"].map(fits.set_index("build_year")["train_mean"]))
        for s in samples:
            sub = dy if s == "all" else dy[dy[s]]
            size.append(size_rows(sub, m, s))
            r2 += r2_rows(sub, m, s)
            r2y += r2_rows(sub, m, s, by_year=True)
        elig = d[~d["delisted"].astype(bool)]
        above = elig[elig["size_grp"].isin(["small", "large", "mega"])]
        sets = {"all": elig, "top1000": elig[elig["top1000"]], ">= NYSE p20": above} if universe == "all" else \
            {"top1000": elig[elig["top1000"]]}
        for s, e in sets.items():
            dd = deciles(e)
            for wgt in ("EW", "VW"):
                ret, pred, hl = portfolios(dd, wgt)
                for col in ret.columns:
                    x = ret[col]
                    port.append({"model": m, "sample": s, "weighting": wgt, "portfolio": str(col),
                                 "pred": float(pred[col].mean()), "avg": float(x.mean()), "sd": float(x.std(ddof=1)),
                                 "sharpe": E06.sharpe(x)})
                hls.append({"model": m, "sample": s, "weighting": wgt, "months": len(ret), "pred": float(pred["HL"].mean()),
                            "avg": float(ret["HL"].mean()), "sd": float(ret["HL"].std(ddof=1)),
                            "sharpe": E06.sharpe(ret["HL"]), **hl_stats(ret["HL"], ff), "turnover": turnover_gkx(hl),
                            "turnover_half": turnover_gkx(hl, 0.5)})
                hlm.append(ret["HL"].rename(f"{m}_{s.replace('>= NYSE p20', 'nyse_p20')}_{wgt}"))
        # one-month skip (extra rows; the main portfolios above are unchanged): all stocks and >= NYSE p20
        for s, e in (("all", elig), (">= NYSE p20", above)):
            if universe != "all":
                break
            dd = deciles(e)
            hs = skip_month(dd, panel)
            for wgt in ("EW", "VW"):
                r_skip = portfolios(hs, wgt)[0]["HL"]
                r_base = portfolios(dd, wgt)[0]["HL"]
                r_base = r_base[r_base.index >= r_skip.index.min()]
                for k, r in (("no skip (same months)", r_base), ("one-month skip", r_skip)):
                    a = hl_stats(r, ff)
                    skip.append({"model": m, "sample": s, "weighting": wgt, "holding": k, "months": len(r),
                                 "first": r.index.min().strftime("%Y-%m"), "last": r.index.max().strftime("%Y-%m"),
                                 "avg": float(r.mean()), "sd": float(r.std(ddof=1)), "sharpe": E06.sharpe(r),
                                 "alpha_m": a["alpha_m"], "alpha_t": a["alpha_t"]})
        print(f"{m}: R2 and portfolios done", flush=True)

    # Diebold-Mariano
    dm = []
    if set(args.models) >= {"enet_h", "gbrt_h"}:
        e = data["enet_h"][["id", "eom", "ret_month", "ret_exc_lead1m", "pred", "top1000", "bottom1000"]].merge(
            data["gbrt_h"][["id", "eom", "pred"]], on=["id", "eom"], suffixes=("_enet", "_gbrt"))
        e = e[e["ret_exc_lead1m"].notna()]
        e["d"] = (e["ret_exc_lead1m"] - e["pred_enet"]) ** 2 - (e["ret_exc_lead1m"] - e["pred_gbrt"]) ** 2
        for s in samples:
            sub = e if s == "all" else e[e[s]]
            dt = sub.groupby("ret_month")["d"].mean()
            mean, t = nw_mean(dt.to_numpy(), E06.NW_LAGS)
            dm.append({"sample": s, "months": len(dt), "mean_d": mean, "dm_stat": t,
                       "gkx": GKX_DM[0] if s == "all" else np.nan, "gkx_source": GKX_DM[1] if s == "all" else ""})

    r2, r2y, port, hls = map(pd.DataFrame, (r2, r2y, port, hls))
    r2.to_csv(tables / f"{pre}_r2.csv", index=False, float_format="%.6g")
    r2y.to_csv(tables / f"{pre}_r2_yearly.csv", index=False, float_format="%.6g")
    port.to_csv(tables / f"{pre}_portfolios.csv", index=False, float_format="%.6g")
    hls.to_csv(tables / f"{pre}_hl.csv", index=False, float_format="%.6g")
    pd.concat(hlm, axis=1).to_csv(tables / f"{pre}_hl_monthly.csv", float_format="%.6g")
    pd.DataFrame(dm).to_csv(tables / f"{pre}_dm.csv", index=False, float_format="%.6g")
    pd.DataFrame(size).to_csv(tables / f"{pre}_size_r2.csv", index=False, float_format="%.6g")
    skip = pd.DataFrame(skip)
    if len(skip):
        skip.to_csv(tables / f"{pre}_hl_skip.csv", index=False, float_format="%.6g")

    # comparison with GKX
    comp = []
    for meas, sample, g_en, g_gb, src in GKX:
        row = {"measure": meas, "sample": sample, "gkx_enet_h": g_en, "gkx_gbrt_h": g_gb, "source": src}
        for m in args.models:
            if meas == "R2oos":
                v = r2.loc[(r2["model"] == m) & (r2["sample"] == sample), "r2_gkx"]
                v = 100 * v.iloc[0] if len(v) else np.nan
            else:
                wgt, _, sub = sample.removesuffix(" stocks").partition(", ")  # "EW" or "EW, >= NYSE p20 stocks"
                h = hls[(hls["model"] == m) & (hls["sample"] == (sub or ("all" if universe == "all" else "top1000")))
                        & (hls["weighting"] == wgt)]
                if not len(h):
                    v = np.nan
                else:
                    h = h.iloc[0]
                    v = {"H-L Pred (monthly %)": 100 * h["pred"], "H-L Avg (monthly %)": 100 * h["avg"],
                         "H-L SD (monthly %)": 100 * h["sd"], "H-L Sharpe (annual)": h["sharpe"],
                         "Max drawdown (%)": 100 * h["max_drawdown"], "Worst month (%)": 100 * h["worst_month"],
                         "Turnover (%)": 100 * h["turnover"],
                         "Turnover, each side scaled to 0.5 (%)": 100 * h["turnover_half"], "FF5+Mom alpha (monthly %)": 100 * h["alpha_m"],
                         "FF5+Mom alpha t": h["alpha_t"], "FF5+Mom R2 (%)": 100 * h["ff_r2"],
                         "Information ratio": h["info_ratio"]}[meas]
            row[f"ours_{m}"] = v
        comp.append(row)
    if dm:
        comp.append({"measure": "DM GBRT+H vs ENet+H (positive = GBRT better)", "sample": "all", "gkx_enet_h": np.nan,
                     "gkx_gbrt_h": GKX_DM[0], "source": GKX_DM[1],
                     "ours_gbrt_h": dm[0]["dm_stat"], "ours_enet_h": np.nan})
    if len(skip):
        for s in ("all", ">= NYSE p20"):
            for wgt in ("EW", "VW"):
                for meas, col, scale in (("H-L Avg (monthly %)", "avg", 100), ("H-L Sharpe (annual)", "sharpe", 1)):
                    for k in (["one-month skip"] if s == "all" else ["no skip (same months)", "one-month skip"]):
                        row = {"measure": f"{meas}, {k}", "sample": f"{wgt}, {s} stocks",
                               "source": "ours: sorted at t, held over t+2 (bid-ask bounce check); GKX report no skip"
                               if k == "one-month skip" else "ours: no skip, the skip rows' months (Feb 1987-Dec 2016); GKX's "
                               "IA Table A.10 is in the full-period rows above"}
                        for m in args.models:
                            x = skip[(skip["model"] == m) & (skip["sample"] == s) & (skip["weighting"] == wgt)
                                     & (skip["holding"] == k)]
                            row[f"ours_{m}"] = scale * x[col].iloc[0]
                        comp.append(row)
    for m in args.models:
        r2cs = r2.loc[(r2["model"] == m) & (r2["sample"] == samples[0]), "r2_cs"].iloc[0]
        comp.append({"measure": "r2_cs (ours, %)", "sample": samples[0], "source": "not reported by GKX",
                     f"ours_{m}": 100 * r2cs})
    comp = pd.DataFrame(comp)
    cols = ["measure", "sample", "gkx_enet_h"] + (["ours_enet_h"] if "enet_h" in args.models else []) + ["gkx_gbrt_h"] + \
        (["ours_gbrt_h"] if "gbrt_h" in args.models else []) + ["source"]
    comp = comp.reindex(columns=cols)
    comp.to_csv(tables / f"{pre}_comparison.csv", index=False, float_format="%.4g")
    md = ["# Replication of Gu, Kelly & Xiu (2020): ours next to theirs"
          + (" (sensitivity: choices by validation squared error)" if var else ""), "",
          f"Test period {t0}-{t1}; fitted on {'all stocks' if universe == 'all' else 'the top 1,000 only'}. "
          "Percent unless marked. Sources: GKX (2020) RFS 33(5) and its Internet Appendix (IA). "
          "Differences in design: `gkx_differences.md`.", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in comp.iterrows():
        md.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v))
                                    for v in r.values) + " |")
    md += ["", GKX_A10, "", GKX_FIG3]
    (tables / f"{pre}_comparison.md").write_text("\n".join(md) + "\n")

    # ------------------------------------------------------------------ month-label diagnostics
    chars = [l.strip() for l in (ROOT / "src" / "characteristics_153.txt").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    con = duckdb.connect()
    nan_cols = ", ".join(f'count(*) FILTER (WHERE c."{c}" IS NULL) AS "{c}"' for c in chars)
    uni = "AND g.top1000" if universe == "top1000" else ""
    miss = con.execute(f"""
        SELECT c.eom, count(*) AS n, count(*) FILTER (WHERE g.ret_exc_lead1m IS NOT NULL) AS n_target, {nan_cols},
               {", ".join(f'count(*) FILTER (WHERE c."{c}" IS NULL AND g.ret_exc_lead1m IS NOT NULL) AS "t_{c}"' for c in chars)}
        FROM read_parquet('{args.clean}') c JOIN read_parquet('{args.panel}') g ON g.id = c.id AND g.eom = c.eom
        WHERE TRUE {uni} GROUP BY c.eom ORDER BY c.eom""").df()
    miss["eom"] = pd.to_datetime(miss["eom"])
    miss["ret_month"] = miss["eom"] + pd.offsets.MonthEnd(1)
    miss_share = miss[chars].div(miss["n"], axis=0)
    miss["avg_missing"] = miss_share.mean(axis=1)
    builds_rows, watch_rows, summary = [], [], []
    for m in args.models:
        fits = pd.read_csv(tables / f"gkx_{m}{var}{tag}_fits.csv")
        imp = pd.read_csv(tables / f"gkx_{m}{var}{tag}_importance.csv")
        d = data[m]
        monthly = d.groupby("ret_month").agg(pred_mean=("pred", "mean"), ret_mean=("ret_exc_lead1m", "mean"))
        monthly = monthly.join(miss.set_index("ret_month")["avg_missing"])
        dy = d[d["ret_exc_lead1m"].notna()]
        for _, f in fits.iterrows():
            b = int(f["build_year"])
            ib = imp[imp["build_year"] == b].copy()
            g = dy[dy["build_year"] == b]
            mo = monthly[monthly.index.year == b + 1]
            train = miss[(miss["ret_month"] <= pd.Timestamp(f"{b - 12}-12-31"))]
            miss_train = {c: train[f"t_{c}"].sum() / train["n_target"].sum() for c in chars}
            if m == "gbrt_h":
                ib["score"] = ib["gain_share"]
            else:
                ib["score"] = ib["std_coef"].abs()
            ib = ib.sort_values("score", ascending=False, kind="mergesort").reset_index(drop=True)
            ib["rank"] = np.arange(1, len(ib) + 1)
            top3 = list(ib["feature"].head(3))
            third = ib["score"].iloc[2] if len(ib) >= 3 else 0.0
            row = {"model": m, "build_year": b, **{k: f[k] for k in fits.columns if k in (
                "lam", "depth", "learning_rate", "n_trees", "n_used", "distinct_test_min", "distinct_test_median",
                "between_month_share", "val_r2", "val_r2_huber", "at_edge", "at_cap", "few_trees")},
                "r2_gkx_test": T05.r2_oos(g["ret_exc_lead1m"].to_numpy(), g["pred"].to_numpy()),
                "r2_cs_test": T05.r2_cs(g["ret_exc_lead1m"].to_numpy(), g["pred"].to_numpy(), T05.month_index(g["ret_month"])),
                "top1": top3[0], "top2": top3[1], "top3": top3[2],
                "top10": ";".join(ib["feature"].head(10)),
                "watch_in_top3": ";".join(c for c in top3 if c in WATCH),
                "corr_missing_pred_year": float(mo["avg_missing"].corr(mo["pred_mean"]))}
            row["r2_gap"] = row["r2_gkx_test"] - row["r2_cs_test"]
            if m == "gbrt_h":
                zg = ib.dropna(subset=["zero_gain_share_ub"])
                row["zero_splits_in_top3"] = ";".join(
                    zg.loc[(zg["zero_gain_share_ub"] > 0) & (zg["zero_gain_share_ub"] >= third), "feature"])
                if len(zg):
                    k = zg["zero_gain_share_ub"].idxmax()
                    row["max_zero_char"], row["max_zero_gain_share_ub"] = zg.loc[k, "feature"], zg.loc[k, "zero_gain_share_ub"]
                    row["total_zero_gain_share_ub"] = float(zg["zero_gain_share_ub"].sum())
                k = ib["missing_excess"].idxmax()
                row["max_excess_char"], row["max_missing_excess"] = ib.loc[k, "feature"], ib.loc[k, "missing_excess"]
                k = ib.loc[~ib["feature"].isin(ONE_SIDED), "missing_excess"].idxmax()
                row["max_excess_char_two_sided"], row["max_missing_excess_two_sided"] = ib.loc[k, "feature"], ib.loc[k, "missing_excess"]
            builds_rows.append(row)
            for c in WATCH:
                w = ib[ib["feature"] == c].iloc[0]
                watch_rows.append({"model": m, "build_year": b, "feature": c, "score": w["score"], "rank": int(w["rank"]),
                                   "missing_share_train": miss_train[c],
                                   "zero_gain_share_ub": w.get("zero_gain_share_ub", np.nan),
                                   "missing_excess": w.get("missing_excess", np.nan)})
        bdf = pd.DataFrame([r for r in builds_rows if r["model"] == m])
        wdf = pd.DataFrame([r for r in watch_rows if r["model"] == m])
        top3 = wdf[(wdf["rank"] <= 3) & (wdf["score"] > 0)]
        top3_counts = top3.groupby("feature").size().sort_values(ascending=False)
        crit = [("watch characteristic in top 3 by gain in >= 5 builds (builds per feature)" if m == "gbrt_h" else
                 "watch characteristic in top 3 by |standardised coefficient| (builds per feature; descriptive, the trigger is "
                 "defined by gain)", ", ".join(f"{c} {n}" for c, n in top3_counts.items()) or "none",
                 bool(len(top3_counts) and top3_counts.max() >= TRIGGER_N_BUILDS) if m == "gbrt_h" else None),
                ("fewer than 50 distinct predictions in a test month (min over builds)",
                 int(bdf["distinct_test_min"].min()), bool(bdf["distinct_test_min"].min() < MIN_DISTINCT))]
        if m == "gbrt_h":
            few = bdf[(bdf["n_trees"] < FEW_TREES) & (bdf["between_month_share"] > BETWEEN_SHARE)]
            crit.append(("chosen fit with < 20 trees and between-month share > 50% (builds)", len(few), len(few) > 0))
            fills = pd.Series([c for v in bdf["zero_splits_in_top3"].fillna("") for c in v.split(";") if c])
            fc = fills.value_counts()
            crit.append(("splits at 0 of one characteristic (upper bound on its missing-group splits) in top 3 by gain in >= 5 "
                         "builds (max builds, feature)", f"{int(fc.max()) if len(fc) else 0} ({fc.idxmax() if len(fc) else '-'})",
                         bool(len(fc) and fc.max() >= TRIGGER_N_BUILDS)))
            for tail, label in (("_two_sided", "without div12m_me"), ("", "with div12m_me, whose group at 0 is mostly real zero "
                                                                      "dividends")):
                k = bdf[f"max_missing_excess{tail}"].idxmax()
                crit.append((f"largest missing-group excess of one characteristic, in sd of the test predictions, {label} (median "
                             "over builds / max: feature, build)", f"{bdf[f'max_missing_excess{tail}'].median():.3f} / "
                             f"{bdf.loc[k, f'max_missing_excess{tail}']:.3f}: {bdf.loc[k, f'max_excess_char{tail}']}, "
                             f"{bdf.loc[k, 'build_year']}", None))
        for name, value, trig in crit:
            summary.append({"model": m, "criterion": name, "value": value, "triggered": trig})
        ms = monthly.dropna()
        summary += [
            {"model": m, "criterion": "corr over test months: avg missing share vs mean prediction",
             "value": round(float(ms["avg_missing"].corr(ms["pred_mean"])), 4), "triggered": None},
            {"model": m, "criterion": "corr over test months: avg missing share vs mean return",
             "value": round(float(ms["avg_missing"].corr(ms["ret_mean"])), 4), "triggered": None},
            {"model": m, "criterion": "corr over test months: mean prediction vs mean return (market timing)",
             "value": round(float(ms["pred_mean"].corr(ms["ret_mean"])), 4), "triggered": None},
            {"model": m, "criterion": "median between-month share of prediction variance",
             "value": round(float(bdf["between_month_share"].median()), 4), "triggered": None}]
        if m == "enet_h":
            summary.append({"model": m, "criterion": "nonzero characteristics per build (min / median / max); " + GKX_FIG3,
                            "value": f"{int(bdf['n_used'].min())} / {bdf['n_used'].median():g} / {int(bdf['n_used'].max())}",
                            "triggered": None})
        else:
            summary.append({"model": m, "criterion": "characteristics used per build (min / median / max); " + GKX_FIG3,
                            "value": f"{int(bdf['n_used'].min())} / {bdf['n_used'].median():g} / {int(bdf['n_used'].max())}",
                            "triggered": None})
    pd.DataFrame(builds_rows).to_csv(tables / f"{pre}_month_label_builds.csv", index=False, float_format="%.6g")
    pd.DataFrame(watch_rows).to_csv(tables / f"{pre}_month_label_watch.csv", index=False, float_format="%.6g")
    summ = pd.DataFrame(summary)
    summ.to_csv(tables / f"{pre}_month_label_summary.csv", index=False)
    print(f"\nSize decomposition (R2 parts in %):\n{(pd.DataFrame(size).set_index(['model', 'sample'])[['r2_gkx', 'within', 'between', 'r2_constant', 'r2_best_scale', 'within_best_scale']] * 100).round(3).to_string()}")
    print(pd.DataFrame(size).set_index(["model", "sample"])[["slope", "slope_within", "mean_y", "mean_pred", "mean_const", "sd_y", "sd_pred_within"]].round(4).to_string())
    persists = summ["triggered"].fillna(False).astype(bool).any()
    print(f"\nR2 (%):\n{(r2.set_index(['model', 'sample'])[['r2_gkx', 'r2_cs']] * 100).round(3).to_string()}")
    print(f"\nH-L:\n{hls.set_index(['model', 'sample', 'weighting'])[['avg', 'sd', 'sharpe', 'alpha_t', 'turnover']].round(3).to_string()}")
    if dm:
        print(f"\nDM:\n{pd.DataFrame(dm).round(3).to_string(index=False)}")
    print(f"\nMonth-label diagnostics:\n{summ.to_string(index=False)}")
    print(f"\nMONTH-LABEL PROBLEM {'PERSISTS' if persists else 'NOT FOUND'} (pre-committed triggers)")
    print(f"Wrote {pre}_* tables to {tables}")


if __name__ == "__main__":
    main()
