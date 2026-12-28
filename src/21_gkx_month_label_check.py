"""Step 21: are v2's GBRT+H results driven by month labels? (GKX replication; pre-committed in CLAUDE.md, 2026-12-27)

Usage:
    python src/21_gkx_month_label_check.py ties    [--panel data/gkx_panel.parquet] [--clean data/clean.parquet] [--results results]
    python src/21_gkx_month_label_check.py compare [--panel ...] [--results results] [--ff data/ff]
    python src/21_gkx_month_label_check.py insample [--panel ...] [--clean ...] [--results results]
    python src/21_gkx_month_label_check.py panelcheck|market|fixed [--panel ...] [--panel-tf data/gkx_panel_tf.parquet] [...]

ties: the tied values left in the 147 characteristics that 16 ranks each month (v2 is unchanged by this; a disclosure). Per
  characteristic, over the months 1960-01 to 2016-11: the largest group of stocks with the same raw value, as a share of the
  non-missing rows, and that group's scaled value 2 (r - 1) / (n - 1) - 1 (average rank). If the scaled value differs by month,
  it identifies the month for the stocks of the group. Writes gkx_ties.csv.
compare: GBRT+H refit on the target demeaned within each month (17 --demean-target, gbrt_h_dm) against v2 (gbrt_h), only on
  measures that do not depend on the month's level: r2_cs, mean monthly rank IC (Spearman, average ranks), EW and VW H-L Sharpe
  ratios (18's portfolios); all stocks and stocks >= NYSE p20; 1987-2016 (the rule) and 1988-2016 (reported). Decision rule
  (CLAUDE.md): "similar" if all eight differences are within TOL, otherwise "different" (ambiguous: the target changed too).
  Next to it: Ledoit-Wolf tests (06), rank correlation of the predictions, chosen settings, gain shares of TIED.
  Writes gkx_demeaned.{csv,md}, gkx_demeaned_builds.csv.
insample (POST HOC, added after compare was seen; saved models only, no refit; it does not change compare's verdict): do v2's
  models use the tied groups to fit the months' mean returns in training? For BUILDS, the month means of the predictions on the
  build's own training rows against the month means of the returns (weighted by stocks), (a) as fitted, and with the scaled
  value of each month's largest tied group replaced by that group's average over the training months, so that it no longer
  differs by month: (b) for chcsho_12m, (c) for every characteristic with a median tied share >= 5% (gkx_ties.csv). In the test months
  the correlation as fitted is in gkx_month_label_summary.csv. Writes gkx_insample.csv.
Fixed-ties sensitivity (pre-committed 2026-12-28: GBRT+H on the raw target with the 15 tied values at 0 in every month,
16 --fix-ties and 17 --fixed-ties, gbrt_h_tf):
panelcheck: the new panel equals v2's in every other column; in the 15, the order within each month is v2's, the tied value and
  the missing rows are at 0. Writes gkx_ties_fixed.csv: the group now at 0 and the largest group still tied elsewhere.
market: correlation over months of the month's mean prediction with its mean return over all stocks, each build on its own
  training rows, for v2, ties fixed and demeaned; each month once, and weighted by stocks (as insample). Writes gkx_market_corr.csv.
fixed: v2, ties fixed, demeaned target and GKX side by side, and the pre-committed reading (compare's measures and tolerances).
  Needs compare and market. Writes gkx_fixed_ties.{csv,md}, gkx_fixed_ties_rule.csv, gkx_fixed_ties_builds.csv.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TIED = ["chcsho_12m", "eqnetis_at", "inv_gr1a", "eqnpo_me", "eqnpo_12m", "age"]
TOL = {"r2_cs (%)": 0.05, "rank IC": 0.005, "H-L Sharpe, EW": 0.10, "H-L Sharpe, VW": 0.10}
BUILDS = [1990, 1995, 2000, 2005, 2010, 2015]
SAMPLES = ["all", ">= NYSE p20"]
THREE = {"gbrt_h": "v2", "gbrt_h_tf": "ties fixed", "gbrt_h_dm": "demeaned"}
READING = {1: "CLOSE TO THE DEMEANED RESULTS: the ties are the main cause of the gap between v2 and the demeaned target.",
           2: "CLOSE TO V2: the target is the main cause of the gap between v2 and the demeaned target.",
           3: "IN BETWEEN: both the ties and the target contribute to the gap between v2 and the demeaned target.",
           4: "NONE OF THE THREE READINGS APPLIES: at least one measure lies outside the range from v2 to the demeaned results by "
              "more than its tolerance."}


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T05, E06, E18 = load_src("05_train"), load_src("06_evaluate"), load_src("18_gkx_evaluate")
check = E18.check


def ties(args):
    tables = Path(args.results) / "tables"
    tr = pd.read_csv(tables / "gkx_transform.csv")
    ranked = list(tr.loc[tr["treatment"].str.startswith("rank"), "characteristic"])
    con = duckdb.connect()
    con.execute("SET memory_limit = '5GB'")
    rows = []
    for c in ranked:
        m = con.execute(f"""
            WITH d AS (SELECT eom, "{c}" AS v FROM read_parquet('{args.clean}')
                       WHERE "{c}" IS NOT NULL AND eom BETWEEN DATE '1960-01-01' AND DATE '2016-11-30'),
                 g AS (SELECT eom, v, count(*) AS k FROM d GROUP BY eom, v),
                 t AS (SELECT eom, arg_max(v, k) AS v, max(k) AS k, sum(k) AS n FROM g GROUP BY eom)
            SELECT t.eom, t.v, t.k, t.n, sum(g.k) FILTER (WHERE g.v < t.v) AS below
            FROM t JOIN g ON g.eom = t.eom GROUP BY t.eom, t.v, t.k, t.n ORDER BY t.eom""").df()
        m = m[m["n"] > 1]
        share = m["k"] / m["n"]
        x = 2 * (m["below"].fillna(0) + (m["k"] + 1) / 2 - 1) / (m["n"] - 1) - 1
        if c == TIED[0]:  # our scaled value = the panel's
            p = con.execute(f"""SELECT p.eom, avg(p."{c}") AS x, max(p."{c}") - min(p."{c}") AS spread
                                FROM read_parquet('{args.panel}') p JOIN read_parquet('{args.clean}') r USING (id, eom)
                                JOIN m ON m.eom = r.eom AND m.v = r."{c}" GROUP BY p.eom ORDER BY p.eom""").df()
            check(p["spread"].max() == 0 and np.abs(p["x"].to_numpy() - x.to_numpy()).max() < 1e-6,
                  "the tied group's scaled value differs from the panel's")
        big = share >= 0.05
        rows.append({"characteristic": c, "tied_share_median": share.median(), "tied_share_p90": share.quantile(0.9),
                     "tied_share_max": share.max(), "months": len(m), "months_tied_share_ge_5pct": int(big.sum()),
                     "scaled_value_min": x[big].min(), "scaled_value_max": x[big].max(), "scaled_value_sd": x[big].std(),
                     "distinct_scaled_values": int(x[big].round(6).nunique()), "share_months_raw_value_0": float((m["v"] == 0).mean())})
    out = pd.DataFrame(rows).sort_values("tied_share_median", ascending=False, ignore_index=True)
    gain = pd.read_csv(tables / "gkx_gbrt_h_importance.csv").groupby("feature")["gain_share"].mean()
    out["gain_share_v2"] = out["characteristic"].map(gain)
    out.to_csv(tables / "gkx_ties.csv", index=False, float_format="%.6g")
    print(out.head(25).round(4).to_string())
    print(f"{len(out)} ranked characteristics; median tied share >= 5%: {int((out['tied_share_median'] >= 0.05).sum())}, "
          f">= 1%: {int((out['tied_share_median'] >= 0.01).sum())}")


def monthly_rank_corr(d, a, b):
    """Spearman correlation of columns a and b within each month (average ranks)."""
    g = d.groupby("ret_month")
    x, y = g[a].rank(), g[b].rank()
    x, y = x - x.groupby(d["ret_month"]).transform("mean"), y - y.groupby(d["ret_month"]).transform("mean")
    s = lambda v: v.groupby(d["ret_month"]).sum()
    return s(x * y) / np.sqrt(s(x * x) * s(y * y))


def compare(args):
    res = Path(args.results)
    tables = res / "tables"
    pred, man = {}, {}
    for m in ("gbrt_h", "gbrt_h_dm"):
        f = res / "predictions" / "gkx" / f"{m}.parquet"
        man[m] = json.loads(f.with_name(f.stem + ".manifest.json").read_text())
        pred[m] = pd.read_parquet(f, columns=["id", "eom", "ret_month", "pred"]).rename(columns={"pred": m})
    same = [k for k in man["gbrt_h"] if k not in ("model", "created", "git_commit", "git_dirty_src")]
    check(all(man["gbrt_h"][k] == man["gbrt_h_dm"][k] for k in same), "the two runs differ in more than the target")
    check(man["gbrt_h"]["panel_sha256"] == T05.file_sha256(args.panel) and "target" in man["gbrt_h_dm"], "wrong panel or target")
    d = pred["gbrt_h"].merge(pred["gbrt_h_dm"].drop(columns="ret_month"), on=["id", "eom"], validate="1:1")
    check(len(d) == len(pred["gbrt_h"]) == len(pred["gbrt_h_dm"]), "the two runs predict different rows")
    d["eom"], d["ret_month"] = pd.to_datetime(d["eom"]), pd.to_datetime(d["ret_month"])
    panel = pd.read_parquet(args.panel, columns=["id", "eom", "ret_exc_lead1m", "me", "delisted", "size_grp"],
                            filters=[("eom", ">=", d["eom"].min().date()), ("eom", "<=", d["eom"].max().date())])
    panel["eom"] = pd.to_datetime(panel["eom"])
    d = d.merge(panel, on=["id", "eom"], how="left", validate="1:1")
    check(d["me"].notna().all(), "predictions without a panel row")
    hl_v2 = pd.read_csv(tables / "gkx_hl.csv")
    rows = []
    for s in SAMPLES:
        ds = d if s == "all" else d[d["size_grp"].isin(["small", "large", "mega"])]
        dy = ds[ds["ret_exc_lead1m"].notna()]
        ic, hl = {}, {}
        for m in pred:
            ic[m] = monthly_rank_corr(dy, m, "ret_exc_lead1m")
            check(ic[m].notna().all(), f"{m}: a month with constant predictions")
            dd = E18.deciles(ds[~ds["delisted"].astype(bool)].assign(pred=lambda x: x[m]))
            for w in ("EW", "VW"):
                hl[m, w] = E18.portfolios(dd, w)[0]["HL"]
        for w in ("EW", "VW"):
            ref = hl_v2[(hl_v2["model"] == "gbrt_h") & (hl_v2["sample"] == s) & (hl_v2["weighting"] == w)]["sharpe"].iloc[0]
            check(abs(E06.sharpe(hl["gbrt_h", w]) - ref) < 1e-4, f"v2's Sharpe ratio differs from 18's ({s}, {w})")
        corr = monthly_rank_corr(ds, "gbrt_h", "gbrt_h_dm")
        for start in (1987, 1988):
            g = dy[dy["ret_month"].dt.year >= start]
            y, mo = g["ret_exc_lead1m"].to_numpy(), T05.month_index(g["ret_month"])
            vals = {"r2_cs (%)": {m: 100 * T05.r2_cs(y, g[m].to_numpy(), mo) for m in pred},
                    "rank IC": {m: ic[m][ic[m].index.year >= start].mean() for m in pred}}
            cut = {k: v[v.index.year >= start] for k, v in hl.items()}
            for w in ("EW", "VW"):
                vals[f"H-L Sharpe, {w}"] = {m: E06.sharpe(cut[m, w]) for m in pred}
            for k, v in vals.items():
                diff = v["gbrt_h_dm"] - v["gbrt_h"]
                r = {"period": f"{start}-2016", "sample": s, "measure": k, "v2": v["gbrt_h"], "demeaned": v["gbrt_h_dm"],
                     "difference": diff, "tolerance": TOL[k], "within": bool(abs(diff) <= TOL[k])}
                if "Sharpe" in k:
                    w = k[-2:]
                    r |= {"lw_p_boot": E06.lw_test(cut["gbrt_h_dm", w], cut["gbrt_h", w])["p_boot"],
                          "hl_return_corr": cut["gbrt_h_dm", w].corr(cut["gbrt_h", w])}
                rows.append(r | {"mean_rank_corr_of_predictions": corr[corr.index.year >= start].mean()})
    out = pd.DataFrame(rows)
    out.to_csv(tables / "gkx_demeaned.csv", index=False, float_format="%.6g")
    main = out[out["period"] == "1987-2016"]
    check(len(main) == 8, "eight comparisons expected")
    similar = bool(main["within"].all())

    fits = {m: pd.read_csv(tables / f"gkx_{m}_fits.csv").set_index("build_year") for m in pred}
    imp = {m: pd.read_csv(tables / f"gkx_{m}_importance.csv").pivot(index="build_year", columns="feature", values="gain_share")
           for m in pred}
    cols = ["depth", "learning_rate", "n_trees", "n_used", "xi", "val_r2_huber", "distinct_test_min", "between_month_share"]
    b = pd.concat([fits[m][cols].add_suffix(f"_{t}") for m, t in (("gbrt_h", "v2"), ("gbrt_h_dm", "dm"))] +
                  [imp[m][TIED].add_prefix("gain_").add_suffix(f"_{t}") for m, t in (("gbrt_h", "v2"), ("gbrt_h_dm", "dm"))], axis=1)
    b.to_csv(tables / "gkx_demeaned_builds.csv", float_format="%.6g")
    share = pd.DataFrame({"v2": imp["gbrt_h"].mean(), "demeaned": imp["gbrt_h_dm"].mean()})
    top = share.sort_values("v2", ascending=False).head(10).index.union(share.sort_values("demeaned", ascending=False).head(10).index)

    f = lambda x, k: "" if pd.isna(x) else f"{x:.4f}" if k == "rank IC" else f"{x:.2f}"
    md = ["# Month-label sensitivity: GBRT+H on a month-demeaned target against v2", "",
          "Pre-committed in CLAUDE.md (2026-12-27); written by `src/21_gkx_month_label_check.py`. Only measures that do not depend on "
          "the month's level. LW p: Ledoit–Wolf test of equal Sharpe ratios (06's block bootstrap).", "",
          "| period | sample | measure | v2 | demeaned target | difference | tolerance | within | LW p |", "|" + "---|" * 9]
    for r in out.itertuples():
        d_ = f"{r.difference:+.4f}" if r.measure == "rank IC" else f"{r.difference:+.2f}"
        md.append(f"| {r.period} | {r.sample} | {r.measure} | {f(r.v2, r.measure)} | {f(r.demeaned, r.measure)} | {d_} | "
                  f"±{r.tolerance:g} | {'yes' if r.within else 'no'} | {f(r.lw_p_boot, '')} |")
    verdict = ("SIMILAR: all 8 differences (1987-2016) are within the tolerances, so month labels do not drive v2's portfolios."
               if similar else f"DIFFERENT: {int((~main['within']).sum())} of 8 differences (1987-2016) are outside the "
               "tolerances. Ambiguous: the target changed as well as the value of a month label.")
    md += ["", f"**{verdict}**", "", "Mean gain share, % (the ten largest in either fit; * = tied values that vary by month):", "",
           "| characteristic | v2 | demeaned target |", "|---|---|---|"]
    for c in share.loc[top].sort_values("v2", ascending=False).index.tolist() + [c for c in TIED if c not in top]:
        md.append(f"| `{c}`{' *' if c in TIED else ''} | {100 * share.loc[c, 'v2']:.1f} | {100 * share.loc[c, 'demeaned']:.1f} |")
    (tables / "gkx_demeaned.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(out[["period", "sample", "measure", "difference", "lw_p_boot", "hl_return_corr", "mean_rank_corr_of_predictions"]].round(4).to_string())
    print(b[[c for c in b if not c.startswith("gain_")]].round(4).to_string())


def insample(args):
    import lightgbm as lgb
    t17 = load_src("17_gkx_train")
    res = Path(args.results)
    tables = res / "tables"
    man = json.loads((res / "predictions" / "gkx" / "gbrt_h.manifest.json").read_text())
    check(man["panel_sha256"] == T05.file_sha256(args.panel), "wrong panel")
    X, meta, feats = t17.load_panel(args.panel, max(BUILDS) - 12, "all")  # every build's training rows
    y = meta["ret_exc_lead1m"].to_numpy(np.float64)
    n_y = int((~np.isnan(y)).sum())
    X, y, m = X[:n_y], y[:n_y], T05.month_index(meta["ret_month"])[:n_y]
    t = pd.read_csv(tables / "gkx_ties.csv")
    tied = list(t.loc[t["tied_share_median"] >= 0.05, "characteristic"])
    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'")
    where = {}  # rows of each month's largest tied group, per characteristic
    for c in dict.fromkeys(tied + ["chcsho_12m"]):
        q = con.execute(f"""
            WITH d AS (SELECT p.eom, p."{c}" AS x FROM read_parquet('{args.panel}') p JOIN read_parquet('{args.clean}') r
                       USING (id, eom) WHERE r."{c}" IS NOT NULL),
                 g AS (SELECT eom, x, count(*) AS k FROM d GROUP BY eom, x)
            SELECT eom, arg_max(x, k) AS x FROM g GROUP BY eom HAVING max(k) > 0.01 * sum(k)""").df()
        q["eom"] = pd.to_datetime(q["eom"])
        q["m"] = T05.month_index(q["eom"] + pd.offsets.MonthEnd(1))
        val = np.full(m.max() + 1, np.nan, dtype=np.float32)
        q = q[q["m"] <= m.max()]
        val[q["m"].to_numpy()] = q["x"].to_numpy(np.float32)
        where[c] = np.flatnonzero(X[:, feats.index(c)] == val[m])
    rows = []

    def record(b, label, f, k):
        n = np.bincount(m[:k])
        ok = n > 0
        n, fb, yb = n[ok], (np.bincount(m[:k], weights=f)[ok] / n[ok]), (np.bincount(m[:k], weights=y[:k])[ok] / n[ok])
        a, r = fb - np.average(fb, weights=n), yb - np.average(yb, weights=n)
        w = lambda u, v: float((n * u * v).sum())
        rows.append({"build_year": b, "inputs": label, "train_months": int(ok.sum()),
                     "corr_month_means": w(a, r) / np.sqrt(w(a, a) * w(r, r)), "sd_month_mean_pred": np.sqrt(w(a, a) / n.sum()),
                     "sd_month_mean_ret": np.sqrt(w(r, r) / n.sum()),
                     "between_month_share": w(a, a) / float(((f - f.mean()) ** 2).sum())})

    for b in BUILDS:
        k = int((m <= (b - 12) * 12 + 11).sum())
        check(np.all(m[:k] <= (b - 12) * 12 + 11), "training rows not contiguous")
        bst = lgb.Booster(model_file=str(res / "models" / "gkx" / f"gbrt_h_{b}.txt"))
        record(b, "as fitted", bst.predict(X[:k]), k)
        for label, cs in (("chcsho_12m's tied value fixed", ["chcsho_12m"]), (f"all {len(tied)} tied values fixed", tied)):
            old = {}
            for c in cs:
                j, idx = feats.index(c), where[c][where[c] < k]
                old[c] = (j, idx, X[idx, j].copy())
                X[idx, j] = old[c][2].mean(dtype=np.float64)
            record(b, label, bst.predict(X[:k]), k)
            for j, idx, v in old.values():
                X[idx, j] = v
        print(f"build {b}: done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(tables / "gkx_insample.csv", index=False, float_format="%.6g")
    print(out.round(4).to_string(index=False))
    print(out.groupby("inputs", sort=False)[["corr_month_means", "sd_month_mean_pred", "between_month_share"]].mean().round(4).to_string())


def panelcheck(args):
    import pyarrow.parquet as pq
    t16 = load_src("16_gkx_panel")
    names = pq.ParquetFile(args.panel).schema_arrow.names
    check(names == pq.ParquetFile(args.panel_tf).schema_arrow.names, "the two panels have different columns")
    fixed = list(t16.FIXED_TIES)
    t = pd.read_csv(Path(args.results) / "tables" / "gkx_ties.csv")
    if not args.test:
        check(set(fixed) == set(t.loc[t["tied_share_median"] >= 0.05, "characteristic"]), "FIXED_TIES are not the 15 of gkx_ties.csv")
    for c in names:
        if c not in fixed:
            check(pq.read_table(args.panel, columns=[c]).equals(pq.read_table(args.panel_tf, columns=[c])), f"{c} differs from v2")
    con = duckdb.connect()
    con.execute("SET memory_limit = '5GB'")
    rows = []
    for c in fixed:
        d = con.execute(f"""SELECT a.eom, r."{c}" AS v, a."{c}" AS x0, b."{c}" AS x1 FROM read_parquet('{args.panel}') a
                            JOIN read_parquet('{args.panel_tf}') b USING (id, eom) JOIN read_parquet('{args.clean}') r USING (id, eom)
                            ORDER BY a.eom, r."{c}" """).df()
        check(len(d) == pq.ParquetFile(args.panel).metadata.num_rows, "rows lost in the join")
        check((d.loc[d["v"].isna(), "x1"] == 0).all(), f"{c}: missing not at 0")
        o = d[d["v"].notna()]
        m = T05.month_index(pd.to_datetime(o["eom"]))
        same = np.diff(m) == 0
        dv, d0, d1 = (np.diff(o[k].to_numpy(np.float64))[same] for k in ("v", "x0", "x1"))
        check(((dv > 0) == (d1 > 0)).all() and (d1 >= 0).all(), f"{c}: order within a month changed")
        check(((d0 > 0) == (d1 > 0)).all(), f"{c}: order within a month differs from v2's")
        g = o.groupby(["eom", "v"]).agg(k=("x1", "size"), x=("x1", "first")).reset_index()
        g["share"] = g["k"] / g.groupby("eom")["k"].transform("sum")
        at0 = g[g["x"] == 0].set_index("eom")
        check(at0.index.is_unique, f"{c}: two raw values at 0")
        top = g.groupby("eom")["k"].max()
        if c == "age":
            check(len(at0) == g["eom"].nunique() and (at0["k"] == top).all(), "age: the most common age is not at 0")
        else:
            check((at0["v"] == 0).all() and (g.loc[g["v"] == 0, "x"] == 0).all(), f"{c}: raw 0 not at 0")
        rest = g[g["x"] != 0].sort_values("k").groupby("eom").tail(1)
        rows.append({"characteristic": c, "tied_value": "most common age" if c == "age" else "0", "position": 0,
                     "tied_share_median": at0["share"].median(), "missing_share": float(d["v"].isna().mean()),
                     "share_below": float((o["x1"] < 0).mean()), "share_above": float((o["x1"] > 0).mean()),
                     "largest_other_tie_median": rest["share"].median(), "largest_other_tie_max": rest["share"].max(),
                     "tied_values_used": int(at0["v"].nunique())})
    out = pd.DataFrame(rows)
    out.to_csv(Path(args.results) / "tables" / "gkx_ties_fixed.csv", index=False, float_format="%.6g")
    print(out.round(4).to_string(index=False))
    print(f"PANEL CHECK OK: {len(names) - len(fixed)} columns identical to v2's, {len(fixed)} remapped, order kept, tied values at 0")


def corr_w(a, b, n):
    a, b = a - np.average(a, weights=n), b - np.average(b, weights=n)
    return float((n * a * b).sum() / np.sqrt((n * a * a).sum() * (n * b * b).sum()))


def market(args):
    import lightgbm as lgb
    t17 = load_src("17_gkx_train")
    res, tables = Path(args.results), Path(args.results) / "tables"
    rows = []
    for panel, models in ((args.panel, ["gbrt_h", "gbrt_h_dm"]), (args.panel_tf, ["gbrt_h_tf"])):
        for k in models:
            man = json.loads((res / "predictions" / "gkx" / f"{k}.manifest.json").read_text())
            check(man["panel_sha256"] == T05.file_sha256(panel), f"{k}: wrong panel")
        last = man["test_end"] - 1
        X, meta, _ = t17.load_panel(panel, last - 12, "all")
        y = meta["ret_exc_lead1m"].to_numpy(np.float64)
        n_y = int((~np.isnan(y)).sum())
        y, m = y[:n_y], T05.month_index(meta["ret_month"])[:n_y]
        check((np.diff(m) >= 0).all(), "training rows not in month order")
        for b in range(man["test_start"] - 1, last + 1):
            end = int(np.searchsorted(m, (b - 12) * 12 + 11, side="right"))
            n = np.bincount(m[:end])
            ok = n > 0
            ret = np.bincount(m[:end], weights=y[:end])[ok] / n[ok]
            for k in models:
                f = lgb.Booster(model_file=str(res / "models" / "gkx" / f"{k}_{b}.txt")).predict(X[:end])
                fm = np.bincount(m[:end], weights=f)[ok] / n[ok]
                rows.append({"model": k, "build_year": b, "train_months": int(ok.sum()), "corr": corr_w(fm, ret, np.ones(ok.sum())),
                             "corr_weighted": corr_w(fm, ret, n[ok])})
        print(f"{panel}: done", flush=True)
        del X
    out = pd.DataFrame(rows)
    old = pd.read_csv(tables / "gkx_insample.csv")
    old = old[old["inputs"] == "as fitted"].set_index("build_year")["corr_month_means"]
    new = out[out["model"] == "gbrt_h"].set_index("build_year")["corr_weighted"].reindex(old.index)
    check((new - old).abs().max() < 1e-4, "v2's training correlations differ from gkx_insample.csv")
    out.to_csv(tables / "gkx_market_corr.csv", index=False, float_format="%.6g")
    print(out.pivot(index="build_year", columns="model", values="corr").round(3).to_string())
    print(out.groupby("model")[["corr", "corr_weighted"]].agg(["mean", "median"]).round(3).to_string())


def fixed(args):
    res, tables = Path(args.results), Path(args.results) / "tables"
    man = {k: json.loads((res / "predictions" / "gkx" / f"{k}.manifest.json").read_text()) for k in THREE}
    free = {"model", "created", "git_commit", "git_dirty_src", "panel_sha256"}
    for k in ("gbrt_h_tf", "gbrt_h_dm"):
        diff = {x for x in man["gbrt_h"].keys() | man[k].keys() if man["gbrt_h"].get(x) != man[k].get(x)} - free
        check(diff == {"tied_values" if k == "gbrt_h_tf" else "target"}, f"{k} differs from v2 in {diff}")
        check(man[k]["panel_sha256"] == T05.file_sha256(args.panel_tf if k == "gbrt_h_tf" else args.panel), f"{k}: wrong panel")
    d = None
    for k in THREE:
        q = pd.read_parquet(res / "predictions" / "gkx" / f"{k}.parquet", columns=["id", "eom", "ret_month", "pred"])
        q = q.rename(columns={"pred": k})
        d = q if d is None else d.merge(q.drop(columns="ret_month"), on=["id", "eom"], validate="1:1")
        check(len(d) == len(q), "the runs predict different rows")
    d["eom"], d["ret_month"] = pd.to_datetime(d["eom"]), pd.to_datetime(d["ret_month"])
    panel = pd.read_parquet(args.panel, columns=["id", "eom", "ret_exc_lead1m", "me", "delisted", "size_grp", "top1000", "bottom1000"],
                            filters=[("eom", ">=", d["eom"].min().date()), ("eom", "<=", d["eom"].max().date())])
    panel["eom"] = pd.to_datetime(panel["eom"])
    d = d.merge(panel, on=["id", "eom"], how="left", validate="1:1")
    check(d["me"].notna().all(), "predictions without a panel row")
    ff = E06.load_factors(Path(args.ff), pd.DatetimeIndex(sorted(d["ret_month"].unique())))
    gkx = {(a, b): v for a, b, _, v, _ in E18.GKX}
    side, rule = [], []  # the side-by-side table; the pre-committed comparison

    def add(sample, measure, vals, g=np.nan):
        side.append({"sample": sample, "measure": measure, **{THREE[k]: v for k, v in vals.items()}, "GKX": g})

    for s in SAMPLES:
        ds = d if s == "all" else d[d["size_grp"].isin(["small", "large", "mega"])]
        dy = ds[ds["ret_exc_lead1m"].notna()]
        y, mo = dy["ret_exc_lead1m"].to_numpy(), T05.month_index(dy["ret_month"])
        yr = dy["ret_month"].dt.year.to_numpy()
        ic = {k: monthly_rank_corr(dy, k, "ret_exc_lead1m") for k in THREE}
        hl, st = {}, {}
        for k in THREE:
            check(ic[k].notna().all(), f"{k}: a month with constant predictions")
            dd = E18.deciles(ds[~ds["delisted"].astype(bool)].assign(pred=lambda x: x[k]))
            for w in ("EW", "VW"):
                ret, _, legs = E18.portfolios(dd, w)
                hl[k, w] = ret["HL"]
                st[k, w] = {"avg": 100 * ret["HL"].mean(), "sd": 100 * ret["HL"].std(ddof=1), "sharpe": E06.sharpe(ret["HL"]),
                            "turn": 100 * E18.turnover_gkx(legs, 0.5), **E18.hl_stats(ret["HL"], ff)}
        r2 = lambda a, k: 100 * T05.r2_cs(y[a], dy[k].to_numpy()[a], mo[a])
        for start in (1987, 1988):
            a = yr >= start
            vals = {"r2_cs (%)": {k: r2(a, k) for k in THREE},
                    "rank IC": {k: ic[k][ic[k].index.year >= start].mean() for k in THREE}}
            cut = {q: v[v.index.year >= start] for q, v in hl.items()}
            for w in ("EW", "VW"):
                vals[f"H-L Sharpe, {w}"] = {k: E06.sharpe(cut[k, w]) for k in THREE}
            for q, v in vals.items():
                v2, tf, dm = v["gbrt_h"], v["gbrt_h_tf"], v["gbrt_h_dm"]
                r = {"period": f"{start}-2016", "sample": s, "measure": q, "v2": v2, "ties_fixed": tf, "demeaned": dm,
                     "tolerance": TOL[q], "near_v2": bool(abs(tf - v2) <= TOL[q]), "near_demeaned": bool(abs(tf - dm) <= TOL[q]),
                     "between": bool(min(v2, dm) - TOL[q] <= tf <= max(v2, dm) + TOL[q]), "gap_closed": (tf - v2) / (dm - v2)}
                if "Sharpe" in q:
                    r |= {"lw_p_vs_v2": E06.lw_test(cut["gbrt_h_tf", q[-2:]], cut["gbrt_h", q[-2:]])["p_boot"],
                          "lw_p_vs_demeaned": E06.lw_test(cut["gbrt_h_tf", q[-2:]], cut["gbrt_h_dm", q[-2:]])["p_boot"]}
                rule.append(r)
            if start == 1987:
                add(s, "r2_cs (%)", vals["r2_cs (%)"])
                add(s, "rank IC", vals["rank IC"])
        if s == "all":
            for lab, sub in (("all stocks", dy), ("top 1,000", dy[dy["top1000"]]), ("bottom 1,000", dy[dy["bottom1000"]])):
                key = {"all stocks": "all", "top 1,000": "top1000", "bottom 1,000": "bottom1000"}[lab]
                add(s, f"pooled R2 (%), {lab}", {k: 100 * T05.r2_oos(sub["ret_exc_lead1m"].to_numpy(), sub[k].to_numpy())
                                                 for k in ("gbrt_h", "gbrt_h_tf")}, gkx["R2oos", key])
        for w in ("EW", "VW"):
            g = lambda name: gkx.get((name, w if s == "all" else f"{w}, >= NYSE p20 stocks"), np.nan)
            for lab, col, scale, name in (("H-L mean (monthly %)", "avg", 1, "H-L Avg (monthly %)"),
                                          ("H-L SD (monthly %)", "sd", 1, "H-L SD (monthly %)"),
                                          ("H-L Sharpe", "sharpe", 1, "H-L Sharpe (annual)"),
                                          ("FF5+Mom alpha (monthly %)", "alpha_m", 100, "FF5+Mom alpha (monthly %)"),
                                          ("FF5+Mom alpha t", "alpha_t", 1, "FF5+Mom alpha t"),
                                          ("turnover, 0.5 a side (%)", "turn", 1, "Turnover, each side scaled to 0.5 (%)")):
                add(s, f"{w} {lab}", {k: scale * st[k, w][col] for k in THREE}, g(name))
    rule = pd.DataFrame(rule)
    # v2 and the demeaned run as reported before
    old = pd.read_csv(tables / "gkx_demeaned.csv")
    j = rule.merge(old, on=["period", "sample", "measure"], suffixes=("", "_old"), validate="1:1")
    check(len(j) == len(rule) == 16 and max((j["v2"] - j["v2_old"]).abs().max(), (j["demeaned"] - j["demeaned_old"]).abs().max()) < 1e-5,
          "v2 or the demeaned numbers differ from gkx_demeaned.csv")
    ref = pd.read_csv(tables / "gkx_hl.csv")
    ref = ref[ref["model"] == "gbrt_h"].set_index(["sample", "weighting"])
    look = pd.DataFrame(side)
    for s in SAMPLES:
        for w in ("EW", "VW"):
            for lab, col, scale in (("H-L Sharpe", "sharpe", 1), ("FF5+Mom alpha (monthly %)", "alpha_m", 100), ("FF5+Mom alpha t", "alpha_t", 1)):
                v = look.loc[(look["sample"] == s) & (look["measure"] == f"{w} {lab}"), "v2"].iloc[0]
                check(abs(v - scale * ref.loc[(s, w), col]) < 1e-3 * max(1, abs(v)), f"v2's {lab} differs from 18's ({s}, {w})")
    # the month's mean prediction against the market
    dy = d[d["ret_exc_lead1m"].notna()]
    g = dy.groupby("ret_month")
    n, ret, pm = g.size(), g["ret_exc_lead1m"].mean(), g[list(THREE)].mean()
    mc = pd.read_csv(tables / "gkx_market_corr.csv")
    tr = mc.groupby("model")["corr"].mean()
    six = mc[mc["build_year"].isin(BUILDS)].groupby("model")["corr_weighted"].mean()
    add("all", "corr. mean prediction-market, training (mean of the builds)", tr.to_dict())
    add("all", "corr. mean prediction-market, training (six builds, stock-weighted)", six.to_dict())
    add("all", "corr. mean prediction-market, test months", {k: corr_w(pm[k], ret, np.ones(len(n))) for k in THREE})
    side = pd.DataFrame(side)
    side.to_csv(tables / "gkx_fixed_ties.csv", index=False, float_format="%.6g")
    rule.to_csv(tables / "gkx_fixed_ties_rule.csv", index=False, float_format="%.6g")

    main = rule[rule["period"] == "1987-2016"]
    check(len(main) == 8, "eight comparisons expected")
    outcome = 1 if main["near_demeaned"].all() else 2 if main["near_v2"].all() else 3 if main["between"].all() else 4

    fits = {k: pd.read_csv(tables / f"gkx_{k}_fits.csv").set_index("build_year") for k in THREE}
    imp = {k: pd.read_csv(tables / f"gkx_{k}_importance.csv").pivot(index="build_year", columns="feature", values="gain_share") for k in THREE}
    cols = ["depth", "learning_rate", "n_trees", "n_used", "xi", "val_r2_huber", "distinct_test_min", "between_month_share"]
    short = {"gbrt_h": "_v2", "gbrt_h_tf": "_tf", "gbrt_h_dm": "_dm"}
    b = pd.concat([fits[k][cols].add_suffix(short[k]) for k in THREE], axis=1)
    b.to_csv(tables / "gkx_fixed_ties_builds.csv", float_format="%.6g")
    share = pd.DataFrame({THREE[k]: 100 * imp[k].mean() for k in THREE})
    fifteen = list(load_src("16_gkx_panel").FIXED_TIES)

    def num(x, q):
        return "" if pd.isna(x) else f"{x:.4f}" if q == "rank IC" else f"{x:.2f}"
    md = ["# GBRT+H: v2, ties fixed, demeaned target and GKX", "",
          "Pre-committed in CLAUDE.md (2026-12-28); written by `src/21_gkx_month_label_check.py fixed`. v2 is the main replication; the "
          "other two are sensitivities. Test months 1987–2016. The demeaned predictions carry no month level, so they have no pooled R². "
          "Alphas: FF5 + momentum, NW 6 lags. GKX ≥ NYSE p20: IA Table A.10, read as equal-weighted (see `gkx_comparison.md`); GKX report "
          "no alphas and no value-weighted numbers there. Market: the month's mean return over all stocks.", "",
          "| sample | measure | v2 | ties fixed | demeaned target | GKX |", "|" + "---|" * 6]
    for _, r in side.iterrows():
        md.append(f"| {r['sample']} | {r['measure']} | " + " | ".join(num(r[c], r["measure"]) for c in ("v2", "ties fixed", "demeaned", "GKX")) + " |")
    md += ["", "## The pre-committed reading", "",
           "| period | sample | measure | v2 | ties fixed | demeaned | tolerance | near v2 | near demeaned | between | gap closed | LW p vs v2 | LW p vs demeaned |",
           "|" + "---|" * 13]
    yn = lambda x: "yes" if x else "no"
    for r in rule.itertuples():
        md.append(f"| {r.period} | {r.sample} | {r.measure} | {num(r.v2, r.measure)} | {num(r.ties_fixed, r.measure)} | "
                  f"{num(r.demeaned, r.measure)} | ±{r.tolerance:g} | {yn(r.near_v2)} | {yn(r.near_demeaned)} | {yn(r.between)} | "
                  f"{100 * r.gap_closed:.0f}% | " + " | ".join("" if pd.isna(x) else f"{x:.3f}" for x in (r.lw_p_vs_v2, r.lw_p_vs_demeaned)) + " |")
    md += ["", f"**Outcome {outcome} of 4. {READING[outcome]}**", "",
           "Mean gain share, % (the 15 remapped characteristics, *, and the ten largest in any fit):", "",
           "| characteristic | v2 | ties fixed | demeaned target |", "|---|---|---|---|"]
    top = set(fifteen).union(*(share[c].nlargest(10).index for c in share))
    for c in share.loc[list(top)].sort_values("v2", ascending=False).index:
        md.append(f"| `{c}`{' *' if c in fifteen else ''} | " + " | ".join(f"{x:.1f}" for x in share.loc[c]) + " |")
    md.append("| all 15 * | " + " | ".join(f"{x:.1f}" for x in share.loc[fifteen].sum()) + " |")
    (tables / "gkx_fixed_ties.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(b.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["ties", "compare", "insample", "panelcheck", "market", "fixed"])
    parser.add_argument("--panel", default=str(ROOT / "data" / "gkx_panel.parquet"))
    parser.add_argument("--panel-tf", default=str(ROOT / "data" / "gkx_panel_tf.parquet"))
    parser.add_argument("--ff", default=str(ROOT / "data" / "ff"))
    parser.add_argument("--test", action="store_true", help="panelcheck on the test panel: its own 5% list need not be the 15")
    parser.add_argument("--clean", default=str(ROOT / "data" / "clean.parquet"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    args = parser.parse_args()
    {"ties": ties, "compare": compare, "insample": insample, "panelcheck": panelcheck, "market": market, "fixed": fixed}[args.step](args)


if __name__ == "__main__":
    main()
