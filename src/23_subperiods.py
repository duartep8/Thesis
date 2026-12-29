"""Step 23 (robustness, added after the main results; pre-committed in CLAUDE.md, 2026-12-29): the two halves of the test period.

Usage:
    python src/23_subperiods.py [--results results] [--ff-dir data/ff]

Reads only saved outputs: 06's monthly gross and net long-short returns (<results>/portfolios/<model>_<setup>_net.parquet) and the
French factors. Nothing is refit. Models: elastic net, LightGBM and the main NN size (06_evaluate.main_nn).

Periods: the return months are split once, into two halves of equal length (full run: 1990-2007 and 2008-2025, 216 months each,
checked), next to the full period. The halves are slices of the full monthly series, so the second one has no new initial purchase.

Measures: gross and net annualised Sharpe ratio (net = after bidaskhl_21d half-spreads, an upper bound on costs) and the gross
Fama-French 5 + momentum alpha (x 12, Newey-West 6 lags), estimated within each period. Definitions and tests are 06's: differences
of Sharpe ratios with the Ledoit-Wolf bootstrap p, alpha of a return difference with the two-sided normal p of its t (as 15).

Outputs (<results>/tables/, aggregates only; one row per measure and period; period "change" = second half minus first half with
z = change / sqrt(se1^2 + se2^2), HAC standard errors, the halves treated as independent; raw p, descriptive):
    23_subperiods_reference.csv      each model at the reference setup (expanding, yearly, 30%)
    23_subperiods_models.csv         model differences at the reference setup (b minus a, as 09); raw p and Holm over the pairs
    23_subperiods_yearly_once.csv    yearly minus once, the 12 window x share tests per model; Holm over the 12, per measure and period
    23_subperiods_yearly_once_avg.csv  their average over the three shares per window (as 09), and the number of positive differences
"""

import argparse
import importlib.util
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
MEASURES = ["gross_sharpe", "net_sharpe", "gross_alpha_ann"]


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def periods(months):
    """{name: months}: the full period and its two halves of equal length."""
    check(len(months) % 2 == 0, "odd number of months: no equal halves")
    h = len(months) // 2
    out = {"full": months, "first": months[:h], "second": months[h:]}
    if len(months) == 432:
        check(f"{out['first'][-1]:%Y-%m}" == "2007-12" and f"{out['second'][0]:%Y-%m}" == "2008-01", "split is not 2007/2008")
    return out


def sharpe_se(ev, x):
    """HAC standard error (06's prewhitened QS) of an annualised Sharpe ratio (delta method, as for the differences)."""
    x = np.asarray(x, float)
    mu, g = x.mean(), (x ** 2).mean()
    v = g - mu ** 2
    grad = np.array([g / v ** 1.5, -mu / (2 * v ** 1.5)])
    y = np.column_stack([x - mu, x ** 2 - g])
    return float(np.sqrt(grad @ ev.hac_psi(y) @ grad / len(x)) * np.sqrt(12))


def alpha(ev, ff, y):
    a = ev.alpha_reg(y, ff)
    return {"value": a["alpha_ann"], "se": a["alpha_ann"] / a["alpha_t"], "t": a["alpha_t"],
            "p": float(2 * norm.sf(abs(a["alpha_t"])))}


def level_rows(ev, ff, d, pers):
    rows = []
    for per, m in pers.items():
        for k in ("gross", "net"):
            x = d.loc[m, k]
            rows.append({"measure": f"{k}_sharpe", "period": per, "value": ev.sharpe(x), "se": sharpe_se(ev, x)})
        rows.append({"measure": "gross_alpha_ann", "period": per, **alpha(ev, ff, d.loc[m, "gross"])})
    return rows


def diff_rows(ev, ff, a, b, pers):
    """a minus b."""
    rows = []
    for per, m in pers.items():
        for k in ("gross", "net"):
            x, y = a.loc[m, k], b.loc[m, k]
            t = ev.lw_test(x, y)
            check(not t["identical"], "identical series")
            rows.append({"measure": f"{k}_sharpe", "period": per, "value_a": ev.sharpe(x), "value_b": ev.sharpe(y),
                         "value": ev.sharpe(x) - ev.sharpe(y), "se": t["se_m"] * np.sqrt(12), "p": t["p_boot"], "p_hac": t["p_hac"]})
        rows.append({"measure": "gross_alpha_ann", "period": per, "value_a": alpha(ev, ff, a.loc[m, "gross"])["value"],
                     "value_b": alpha(ev, ff, b.loc[m, "gross"])["value"], **alpha(ev, ff, a.loc[m, "gross"] - b.loc[m, "gross"])})
    return rows


def add_change(t, keys):
    """Append the change between the halves (second - first) of each measure, with a z test."""
    w = t[t["period"] != "full"].pivot(index=keys + ["measure"], columns="period", values=["value", "se"])
    c = pd.DataFrame({"value": w["value", "second"] - w["value", "first"],
                      "se": np.sqrt(w["se", "first"] ** 2 + w["se", "second"] ** 2)}).reset_index()
    c["period"], c["t"] = "change", c["value"] / c["se"]
    c["p"] = 2 * norm.sf(c["t"].abs())
    out = pd.concat([t, c], ignore_index=True)
    order = {k: list(dict.fromkeys(t[k])) for k in keys}
    out["measure"] = pd.Categorical(out["measure"], MEASURES)
    out["period"] = pd.Categorical(out["period"], ["full", "first", "second", "change"])
    for k in keys:
        out[k] = pd.Categorical(out[k], order[k])
    out = out.sort_values(keys + ["measure", "period"], ignore_index=True)
    for k in keys + ["measure", "period"]:
        out[k] = out[k].astype(object)
    return out


def holm(t, family):
    """Holm within each family, not for the change rows (descriptive, raw p)."""
    t["p_holm"] = np.nan
    for _, i in t[t["period"] != "change"].groupby(family).groups.items():
        t.loc[i, "p_holm"] = multipletests(t.loc[i, "p"], method="holm")[1]
    return t


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--ff-dir", default=str(ROOT / "data" / "ff"))
    args = parser.parse_args()
    t0 = time.time()
    ev = load_src("06_evaluate")
    res = Path(args.results)
    tables = res / "tables"
    models = ["enet", "lgbm", ev.main_nn(res, verbose=True)]
    data = {(m, w, f, v): pd.read_parquet(res / "portfolios" / f"{ev.stem(m, w, f, v)}_net.parquet")
            for m in models for w in ev.WINDOW_ORDER for f in ev.FREQS for v in (0.25, 0.30, 0.35)}
    months = data[(models[0], *ev.REFERENCE)].index
    check(all(d.index.equals(months) for d in data.values()), "setups cover different months")
    pers = periods(months)
    ff = ev.load_factors(Path(args.ff_dir), months)
    for name, m in pers.items():
        print(f"  {name:<7}{m[0]:%Y-%m} to {m[-1]:%Y-%m} ({len(m)} months)")

    ref = add_change(pd.DataFrame([{"model": m, **r} for m in models
                                   for r in level_rows(ev, ff, data[(m, *ev.REFERENCE)], pers)]), ["model"])
    pairs = pd.DataFrame([{"pair": f"{b} - {a}", **r} for a, b in itertools.combinations(models, 2)
                          for r in diff_rows(ev, ff, data[(b, *ev.REFERENCE)], data[(a, *ev.REFERENCE)], pers)])
    pairs = holm(add_change(pairs, ["pair"]), ["measure", "period"])
    yo = pd.DataFrame([{"model": m, "window": w, "val_share": v, **r} for m in models for w in ev.WINDOW_ORDER
                       for v in (0.25, 0.30, 0.35)
                       for r in diff_rows(ev, ff, data[(m, w, "yearly", v)], data[(m, w, "once", v)], pers)])
    yo = holm(add_change(yo, ["model", "window", "val_share"]), ["model", "measure", "period"])
    avg = (yo.groupby(["model", "window", "measure", "period"], sort=False)["value"]
           .agg(mean_diff="mean", min_diff="min", max_diff="max", n_positive=lambda x: int((x > 0).sum())).reset_index())

    # the full period must reproduce the saved main tables
    for m in models:
        s06 = pd.read_csv(tables / f"06_{m}_summary.csv").round({"val_share": 2}).set_index(["window", "freq", "val_share"])
        r = ref[(ref["model"] == m) & (ref["period"] == "full")].set_index("measure")
        for col, ours in (("gross_sharpe", "gross_sharpe"), ("net_sharpe", "net_sharpe"), ("alpha_gross_ann", "gross_alpha_ann")):
            check(abs(s06.loc[ev.REFERENCE, col] - r.loc[ours, "value"]) < 1e-5, f"{m}: {ours} differs from 06")
        check(abs(s06.loc[ev.REFERENCE, "alpha_gross_t"] - r.loc["gross_alpha_ann", "t"]) < 1e-4, f"{m}: alpha t differs from 06")
        full = yo[(yo["model"] == m) & (yo["period"] == "full")]
        t06 = pd.read_csv(tables / f"06_{m}_sharpe_tests.csv")
        t06 = t06[(t06["group"] == "yearly_vs_once") & (t06["missing_version"] == "baseline")]
        t15 = pd.read_csv(tables / f"15_{m}_pairs.csv")
        t15 = t15[(t15["family"] == "yearly_vs_once") & (t15["returns"] == "gross")]
        for meas, t, col, pcol in (("gross_sharpe", t06[t06["returns"] == "gross"], "diff", "p_boot"),
                                   ("net_sharpe", t06[t06["returns"] == "net"], "diff", "p_boot"),
                                   ("gross_alpha_ann", t15, "alpha_diff_ann", "p")):
            j = full[full["measure"] == meas].merge(t.assign(val_share=t["a_val"].round(2)), left_on=["window", "val_share"],
                                                    right_on=["a_window", "val_share"], suffixes=("", "_saved"))
            p_saved, holm_saved = j[pcol if pcol not in full.columns else f"{pcol}_saved"], j["p_holm_saved"]
            check(len(j) == 12 and np.allclose(j["value"], j[col], atol=1e-5) and np.allclose(j["p"], p_saved, atol=1e-5)
                  and np.allclose(j["p_holm"], holm_saved, atol=1e-4), f"{m} {meas}: yearly vs once differs from the saved tests")
    print("  check: the full period reproduces 06's reference numbers and 06/15's yearly-vs-once tests (values, p, Holm)  ok")

    for name, t in (("reference", ref), ("models", pairs), ("yearly_once", yo), ("yearly_once_avg", avg)):
        t.to_csv(tables / f"23_subperiods_{name}.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print("\nReference setup (expanding, yearly, 30%); alpha per year with NW t")
    print(ref.round(4).to_string(index=False))
    print("\nModel differences at the reference setup")
    print(pairs.round(4).to_string(index=False))
    print("\nYearly minus once: average over the three validation shares per window")
    print(avg.pivot(index=["model", "measure", "window"], columns="period", values="mean_diff")[["full", "first", "second", "change"]]
          .round(3).to_string())
    print("\nYearly minus once: tests with raw p < 5% (change rows: raw p only)")
    print(yo[yo["p"] < 0.05].round(4).to_string(index=False))
    print("\nHolm-significant yearly-vs-once tests per model, measure and period (of 12)")
    print(yo[yo["period"] != "change"].groupby(["model", "measure", "period"], sort=False)["p_holm"]
          .agg(lambda p: int((p < 0.05).sum())).unstack("period").to_string())
    print(f"\nSaved {tables}/23_subperiods_*.csv; done in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
