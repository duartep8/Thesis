"""Step 9: main effects of the training choices, the window x frequency interaction, and model comparisons.

Usage:
    python src/09_main_effects.py [--models enet lgbm nn2] [--results results] [--replace]
    python src/09_main_effects.py --models nn1 nn3 --compare-with enet lgbm --tag _nn_appendix

Main tables: the elastic net, LightGBM and the main NN size (06_evaluate.main_nn: the pre-committed rule, applied to the
10-member ensemble). The other NN sizes go to the appendix tables (--tag _nn_appendix), compared with the elastic net and LightGBM.

Reads only saved outputs: <results>/tables/05_<model>_summary.csv (r2_cs, the main R^2, and oos_r2, Gu, Kelly & Xiu's),
06_<model>_summary.csv (gross and net Sharpe ratios), 06_<model>_sharpe_tests.csv, and the monthly gross and net
long-short returns in <results>/portfolios/<model>_<setup>_net.parquet (for the Ledoit-Wolf tests). Nothing is refit,
nothing is ranked, and no best setup is picked: every number is an average or a count over the whole grid.
A run with --models replaces only those models' rows in the tables; the others are kept. --replace rewrites the tables
from scratch (no stale rows of a model that is no longer run).

No table of marginal means (removed 2026-12-18, independent review): with 15y-once = expanding-once counted once, the
levels of a choice average over different sets of windows (once: 3 distinct windows, yearly: 4), so differences of
marginal means do not match the paired effects, and no single weighting matches all of them. The paired effects below
are the measure; 09_interaction.csv shows the yearly and once levels per window.

15y-once and expanding-once are the same December 1989 fit. They count as one fit: a paired comparison whose two
setups are the same fits as another pair's (e.g. 15y once 25% vs 30% and expanding once 25% vs 30%) counts once, and
a pair of identical fits (15y once vs expanding once) is left out (0 by construction).

Outputs (aggregates only, in <results>/tables/):
  09_main_effects.csv     per model, measure and step of one choice (once -> yearly; 5y -> 10y -> 15y -> expanding;
                          25% -> 30% -> 35%), with the other choices held fixed: n distinct pairs, mean, median, sd,
                          min, max and the number of positive changes
  09_interaction.csv      yearly minus once for each window x validation share and the average per window, with 06's
                          yearly-vs-once p-values (bootstrap and Holm)
  09_model_comparison_setups.csv  per pair of models (model_b minus model_a; pairs in MODEL_ORDER: lgbm - enet,
                          nn2 - enet, nn2 - lgbm) and setup, with Ledoit-Wolf tests (gross and net; Holm over the 21
                          distinct setups within each pair)
  09_model_comparison.csv per pair: the reference setup (expanding, yearly, 30%) with its Ledoit-Wolf test; wins setup
                          by setup (of 24 and of the 21 distinct); averages over the 21 distinct setups
Every table name takes --tag (e.g. 09_main_effects_nn_appendix.csv).
"""

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["window", "freq", "val_share"]
WINDOWS = ["5y", "10y", "15y", "expanding"]
FREQS = ["once", "yearly"]
SHARES = [0.25, 0.30, 0.35]
MEASURES = ["gross_sharpe", "net_sharpe", "r2_cs", "r2_gkx"]
REFERENCE = ("expanding", "yearly", 0.30)


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def canon(s):
    """The fit behind a setup: expanding-once is the 15y-once fit."""
    w, f, v = s
    return ("15y", f, v) if (w == "expanding" and f == "once") else s


def load_model(res, model):
    s05 = pd.read_csv(res / "tables" / f"05_{model}_summary.csv")
    s06 = pd.read_csv(res / "tables" / f"06_{model}_summary.csv")
    check("r2_cs" in s05, f"05_{model}_summary.csv has no r2_cs (rerun 05_train.py)")
    for d in (s05, s06):
        d["val_share"] = d["val_share"].round(2)
    m = s05[KEYS + ["r2_cs", "oos_r2"]].rename(columns={"oos_r2": "r2_gkx"}).merge(
        s06[KEYS + ["gross_sharpe", "net_sharpe"]], on=KEYS, validate="1:1")
    check(len(m) == 24, f"{model}: {len(m)} setups, expected 24")
    return {tuple(r[KEYS]): r for _, r in m.iterrows()}


def steps():
    """(choice, step label, list of (to-setup, from-setup) pairs)."""
    out = [("frequency", "once -> yearly", [((w, "yearly", v), (w, "once", v)) for w in WINDOWS for v in SHARES])]
    for a, b in zip(WINDOWS[:-1], WINDOWS[1:]):
        out.append(("window", f"{a} -> {b}", [((b, f, v), (a, f, v)) for f in FREQS for v in SHARES]))
    out.append(("window", "5y -> expanding", [(("expanding", f, v), ("5y", f, v)) for f in FREQS for v in SHARES]))
    for a, b in [(0.25, 0.30), (0.30, 0.35), (0.25, 0.35)]:
        out.append(("val_share", f"{a:.0%} -> {b:.0%}", [((w, f, b), (w, f, a)) for w in WINDOWS for f in FREQS]))
    return out


def distinct_pairs(pairs):
    """Drop pairs of identical fits; keep one of pairs that repeat another under the other name."""
    seen, keep, n_identical = set(), [], 0
    for a, b in pairs:
        ca, cb = canon(a), canon(b)
        if ca == cb:
            n_identical += 1
            continue
        if (ca, cb) in seen:
            continue
        seen.add((ca, cb))
        keep.append((a, b))
    return keep, n_identical


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=None,
                        help="default: enet, lgbm and the main NN size (06_evaluate.main_nn)")
    parser.add_argument("--compare-with", nargs="*", default=[],
                        help="models compared with --models but not reported themselves (e.g. enet lgbm for the appendix)")
    parser.add_argument("--tag", default="", help="table name suffix, e.g. _nn_appendix")
    parser.add_argument("--replace", action="store_true",
                        help="rewrite the tables from scratch: drop the rows of models (and windows) not in this run")
    parser.add_argument("--results", default=str(ROOT / "results"))
    args = parser.parse_args()
    t0 = time.time()
    res = Path(args.results)
    ev = load_src("06_evaluate")
    if args.models is None:
        args.models = ["enet", "lgbm", ev.main_nn(res, verbose=True)]
    data = {m: load_model(res, m) for m in args.models}
    setups = [(w, f, v) for w in WINDOWS for f in FREQS for v in SHARES]
    distinct = [s for s in setups if canon(s) == s]
    check(len(distinct) == 21, "expected 21 distinct fits")

    # main effects
    eff = []
    for model in args.models:
        d = data[model]
        for choice, label, pairs in steps():
            keep, n_ident = distinct_pairs(pairs)
            for meas in MEASURES:
                diff = np.array([d[a][meas] - d[b][meas] for a, b in keep])
                eff.append({"model": model, "choice": choice, "step": label, "measure": meas, "n_pairs": len(keep),
                            "identical_pairs_left_out": n_ident, "mean": diff.mean(), "median": np.median(diff),
                            "sd": diff.std(ddof=1) if len(diff) > 1 else np.nan, "min": diff.min(), "max": diff.max(),
                            "n_positive": int((diff > 0).sum())})
    eff = pd.DataFrame(eff)

    # window x frequency interaction: yearly - once
    inter = []
    for model in args.models:
        d = data[model]
        tests = pd.read_csv(res / "tables" / f"06_{model}_sharpe_tests.csv")
        tests = tests[(tests["group"] == "yearly_vs_once") & (tests["missing_version"] == "baseline")]
        tests["a_val"] = tests["a_val"].round(2)
        for w in WINDOWS:
            for meas in MEASURES:
                diffs = []
                for v in SHARES:
                    y, o = d[(w, "yearly", v)][meas], d[(w, "once", v)][meas]
                    row = {"model": model, "window": w, "val_share": f"{v:.2f}", "measure": meas, "yearly": y,
                           "once": o, "yearly_minus_once": y - o}
                    kind = {"gross_sharpe": "gross", "net_sharpe": "net"}.get(meas)
                    if kind:
                        t = tests[(tests["returns"] == kind) & (tests["a_window"] == w) & (tests["a_val"] == v)]
                        check(len(t) == 1, f"{model} {w} {v}: no unique yearly-vs-once test")
                        # 06's tables hold 6 significant digits: relative rounding error <= 5e-6 in each value
                        check(abs(t["diff"].iloc[0] - (y - o)) <= 1e-5 * (abs(y) + abs(o) + abs(y - o)) + 1e-12,
                              f"{model} {w} {v}: 06 difference differs")
                        row.update({"p_boot": t["p_boot"].iloc[0], "p_holm": t["p_holm"].iloc[0]})
                    inter.append(row)
                    diffs.append(y - o)
                inter.append({"model": model, "window": w, "val_share": "average", "measure": meas,
                              "yearly": np.mean([d[(w, "yearly", v)][meas] for v in SHARES]),
                              "once": np.mean([d[(w, "once", v)][meas] for v in SHARES]),
                              "yearly_minus_once": np.mean(diffs)})
    inter = pd.DataFrame(inter)
    if "once" in inter:
        inter["note"] = np.where(inter["window"].isin(["15y", "expanding"]),
                                 "once: the same Dec 1989 fit for 15y and expanding", "")

    # model comparisons: b minus a for each pair (a before b in MODEL_ORDER) with at least one model of this run
    comp_tables, summary_tables = [], []
    all_models = list(dict.fromkeys(args.models + args.compare_with))
    for m in all_models:
        if m not in data:
            data[m] = load_model(res, m)
    order = {m: i for i, m in enumerate(ev.MODEL_ORDER)}
    pairs = [(a, b) for a in all_models for b in all_models
             if order[a] < order[b] and (a in args.models or b in args.models)]
    series = {}
    for model in all_models:
        for s in setups:
            series[(model, s)] = pd.read_parquet(
                res / "portfolios" / f"{model}_{s[0]}_val{round(s[2] * 100)}_{s[1]}_net.parquet")
    for ma, mb in pairs:
        da, db = data[ma], data[mb]
        comp_rows, summary_rows = [], []
        for s in setups:
            row = {"model_a": ma, "model_b": mb, "window": s[0], "freq": s[1], "val_share": s[2],
                   "distinct": canon(s) == s}
            for meas in MEASURES:
                row[f"{meas}_a"], row[f"{meas}_b"] = da[s][meas], db[s][meas]
                row[f"{meas}_diff"] = db[s][meas] - da[s][meas]
            for kind in ("gross", "net"):
                b_, a_ = series[(mb, s)][kind], series[(ma, s)][kind]
                check(a_.index.equals(b_.index), f"{s}: months differ between models")
                t = ev.lw_test(b_.to_numpy(), a_.to_numpy())
                for m_, x in ((ma, a_), (mb, b_)):
                    check(abs(ev.sharpe(x) - data[m_][s][f"{kind}_sharpe"]) < 1e-5, f"{s}: {m_} {kind} Sharpe differs from 06")
                row.update({f"p_boot_{kind}": t["p_boot"], f"p_hac_{kind}": t["p_hac"]})
            comp_rows.append(row)
        comp = pd.DataFrame(comp_rows)
        for kind in ("gross", "net"):
            comp[f"p_holm_{kind}"] = np.nan
            dmask = comp["distinct"]
            comp.loc[dmask, f"p_holm_{kind}"] = multipletests(comp.loc[dmask, f"p_boot_{kind}"], method="holm")[1]
            # expanding-once shares the 15y-once test
            for i in comp.index[~dmask]:
                w, f, v = comp.loc[i, KEYS]
                twin = comp[(comp["window"] == "15y") & (comp["freq"] == f) & (comp["val_share"] == v)]
                comp.loc[i, f"p_holm_{kind}"] = twin[f"p_holm_{kind}"].iloc[0]
        ref = comp[(comp["window"] == REFERENCE[0]) & (comp["freq"] == REFERENCE[1]) & (comp["val_share"] == REFERENCE[2])].iloc[0]
        base = {"model_a": ma, "model_b": mb}
        for meas in MEASURES:
            kind = {"gross_sharpe": "gross", "net_sharpe": "net"}.get(meas)
            summary_rows.append({**base, "comparison": "reference setup (expanding, yearly, 30%)", "measure": meas,
                                 "value_a": ref[f"{meas}_a"], "value_b": ref[f"{meas}_b"], "b_minus_a": ref[f"{meas}_diff"],
                                 "p_boot_lw": ref[f"p_boot_{kind}"] if kind else np.nan,
                                 "p_hac_lw": ref[f"p_hac_{kind}"] if kind else np.nan})
        for meas in MEASURES:
            kind = {"gross_sharpe": "gross", "net_sharpe": "net"}.get(meas)
            for label, sub in (("all 24 setups", comp), ("21 distinct setups", comp[comp["distinct"]])):
                sig = (sub[f"p_holm_{kind}"] < 0.05) if kind else None
                summary_rows.append({**base, "comparison": f"setup by setup: model_b wins, {label}", "measure": meas,
                                     "n_setups": len(sub), "b_wins": int((sub[f"{meas}_diff"] > 0).sum()),
                                     "b_wins_holm_5pct": int(((sub[f"{meas}_diff"] > 0) & sig).sum()) if kind else np.nan,
                                     "a_wins_holm_5pct": int(((sub[f"{meas}_diff"] < 0) & sig).sum()) if kind else np.nan})
            sub = comp[comp["distinct"]]
            summary_rows.append({**base, "comparison": "average over the 21 distinct setups", "measure": meas,
                                 "n_setups": len(sub), "value_a": sub[f"{meas}_a"].mean(), "value_b": sub[f"{meas}_b"].mean(),
                                 "b_minus_a": sub[f"{meas}_diff"].mean(), "median_diff": sub[f"{meas}_diff"].median()})
        comp_tables.append(comp)
        summary_tables.append(pd.DataFrame(summary_rows))

    tables = res / "tables"
    tag = args.tag
    for name, table in (("09_main_effects", eff), ("09_interaction", inter)):
        path = tables / f"{name}{tag}.csv"
        ev.merge_rows(path, table, ["model"], args.replace).to_csv(path, index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print("Main effects (mean paired change; distinct pairs):")
    print(eff.pivot_table(index=["choice", "step"], columns=["measure", "model"], values="mean", sort=False).round(4).to_string())
    print("\nYearly minus once, average over validation shares:")
    print(inter[inter["val_share"] == "average"].pivot_table(index="window", columns=["measure", "model"],
                                                            values="yearly_minus_once", sort=False).round(4).to_string())
    if comp_tables:
        comp, comparison = pd.concat(comp_tables, ignore_index=True), pd.concat(summary_tables, ignore_index=True)
        for name, table in (("09_model_comparison_setups", comp), ("09_model_comparison", comparison)):
            path = tables / f"{name}{tag}.csv"
            ev.merge_rows(path, table, ["model_a", "model_b"], args.replace).to_csv(path, index=False, float_format="%.6g")
        print("\nModel comparisons (b minus a):")
        print(comparison.round(4).to_string(index=False))
    print(f"\nSaved {tables}/09_*{tag}.csv; done in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
