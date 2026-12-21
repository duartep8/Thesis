"""Step 7c: check that tuning by the cross-sectional R^2 picks the same settings as the protocol's validation R^2.

Usage:
    python src/07c_r2cs_tuning_check.py [--models enet lgbm] [--panel data/panel.parquet] [--results results]
                                        [--test-start 1990]
    python src/07c_r2cs_tuning_check.py --r2-table [--models enet lgbm] [--results results]

The protocol's validation R^2 (05_train.validation_scorer): predictions demeaned within each validation month (over
its validation rows) plus c, the training part's average raw return, against the raw target:
    R2_gkx = 1 - sum (y - p - c)^2 / sum y^2,   p = f - mean_month(f).
The cross-sectional R^2 (05_train.r2_cs) demeans the target too, d = y - mean_month(y):
    R2_cs = 1 - sum (d - p)^2 / sum d^2.
Within a month, d and p both sum to zero over the same rows, so sum (y - p - c)^2 = sum (d - p)^2 + K with
K = sum_m n_m (mean_m(y) - c)^2, which does not depend on the model. Hence
    R2_gkx = 1 - ((1 - R2_cs) sum d^2 + K) / sum y^2,
a strictly increasing affine map: every ranking of grid points, LightGBM's best iteration (early stopping) and so the
tree-count edge rule are the same under both. The near-constant rule does not use R^2.

This script checks it empirically with 05's own tune(), at the first build (December test_start - 1), for every
distinct tuning window of each model: once with 05's scorer and once with the cross-sectional scorer (LightGBM's
early stopping follows the scorer passed; the neural network's too). Per tuning it records whether the chosen settings
(n_trees or n_epochs and the edge-rule trigger included) are identical, whether the grid points (keyed by every grid
setting, GRID_SETTINGS) have the same early-stopping count (n_trees or n_epochs) and the same order, the
largest violation of the affine identity over the grid points, and whether the choice matches 05's summary.
Writes <results>/tables/07c_r2cs_tuning_check.csv (aggregates only; a run with --models replaces only those models'
rows; --replace rewrites the table from scratch). The column same_n_trees_all_points holds the comparison of the early-stopping count (n_trees or n_epochs).

--r2-table: no tuning; writes <results>/tables/r2_cs_vs_gkx.csv from the 05 summaries (after 05 has added r2_cs):
per model and setup, the cross-sectional R^2 (main) next to Gu, Kelly & Xiu's (secondary) and their difference.
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# every setting that identifies a grid point, for any model (enet: l1_ratio, alpha; lgbm: learning_rate, num_leaves,
# min_child_samples; nn: learning_rate, l1)
GRID_SETTINGS = ("l1_ratio", "alpha", "learning_rate", "num_leaves", "min_child_samples", "l1")
# the early-stopping count of a grid point (lgbm: trees, nn: epochs; enet has none)
STOP_COUNTS = ("n_trees", "n_epochs")


def grid_key(r):
    return tuple((k, r[k]) for k in GRID_SETTINGS if k in r)


def stop_count(r):
    return tuple(r.get(k) for k in STOP_COUNTS)


def r2_table(args):
    rows = []
    for name in args.models:
        s = pd.read_csv(Path(args.results) / "tables" / f"05_{name}_summary.csv")
        if "r2_cs" not in s:
            sys.exit(f"05_{name}_summary.csv has no r2_cs: rerun 05_train.py first")
        s = s[["model", "window", "freq", "val_share", "r2_cs", "oos_r2", "note"]].rename(columns={"oos_r2": "r2_gkx"})
        s["cs_minus_gkx"] = s["r2_cs"] - s["r2_gkx"]
        rows.append(s)
    out = pd.concat(rows, ignore_index=True)
    path = Path(args.results) / "tables" / "r2_cs_vs_gkx.csv"
    load_src("06_evaluate").merge_rows(path, out, ["model"], args.replace).to_csv(path, index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print(out.drop(columns="note").to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"Saved {path}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["enet", "lgbm"])
    parser.add_argument("--panel", default=str(ROOT / "data" / "panel.parquet"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--test-start", type=int, default=1990)
    parser.add_argument("--r2-table", action="store_true", help="only write r2_cs_vs_gkx.csv from the 05 summaries")
    parser.add_argument("--replace", action="store_true",
                        help="rewrite the tables from scratch: drop the rows of models (and windows) not in this run")
    args = parser.parse_args()
    t0 = time.time()
    if args.r2_table:
        return r2_table(args)
    t = load_src("05_train")
    chars = [l.strip() for l in t.CHARS_153_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
    data, _ = t.load_data(args.panel, chars)
    X, y, y_dm, has_y, m_idx, first_idx = (data[k] for k in ("X", "y", "y_dm", "has_y", "m_idx", "first_idx"))
    b = args.test_start - 1
    out_rows = []
    for name in args.models:
        model = t.MODELS[name]()
        summary = pd.read_csv(Path(args.results) / "tables" / f"05_{name}_summary.csv")
        done = {}
        for window in t.WINDOWS:
            for val in t.VAL_SHARES:
                # the same window arithmetic as 05_train.run_setup
                lo = first_idx if window == "expanding" else (b + 1 - int(window)) * 12
                hi = b * 12 + 11
                n_val = int(np.floor(val * (hi - lo + 1) + 0.5))
                split = hi - n_val
                tr = has_y & (m_idx >= lo) & (m_idx <= split)
                va = has_y & (m_idx > split) & (m_idx <= hi)
                c = float(y[tr].mean())
                key = (lo, split, hi)
                setup = t.setup_name(window, val)
                if key not in done:
                    s0 = time.time()
                    yv, mv = y[va], m_idx[va]
                    gkx = t.validation_scorer(yv, mv, c)
                    cs = {"r2": lambda f, yv=yv, mv=mv: t.r2_cs(yv, f, mv), "min_distinct": gkx["min_distinct"]}
                    set_g, rows_g = model.tune(X[tr], y_dm[tr], X[va], y_dm[va], t.SEED, gkx)
                    set_c, rows_c = model.tune(X[tr], y_dm[tr], X[va], y_dm[va], t.SEED, cs)
                    d = t.demean_by_month(yv, mv)
                    months, inv = np.unique(mv, return_inverse=True)
                    means = np.bincount(inv, weights=yv) / np.bincount(inv)
                    K = float(np.sum(np.bincount(inv) * (means - c) ** 2))
                    syy, sdd = float(np.sum(yv ** 2)), float(np.sum(d ** 2))
                    by_c = {grid_key(r): r for r in rows_c}
                    same_points = len(rows_g) == len(rows_c) and all(grid_key(r) in by_c for r in rows_g)
                    same_points = same_points and len(by_c) == len(rows_c)  # grid keys identify every point
                    same_trees = same_points and all(stop_count(r) == stop_count(by_c[grid_key(r)]) for r in rows_g)
                    gap = max(abs(r["val_r2"] - (1 - ((1 - by_c[grid_key(r)]["val_r2"]) * sdd + K) / syy))
                              for r in rows_g) if same_points else np.nan
                    order = lambda rows: [grid_key(r) for r in sorted(rows, key=lambda r: -r["val_r2"])]
                    vr = sorted(r["val_r2"] for r in rows_g)
                    done[key] = {"same_settings": set_g == set_c, "same_grid_points": same_points,
                                 "same_n_trees_all_points": same_trees, "same_order": order(rows_g) == order(rows_c),
                                 "same_rule": rows_g[0].get("rule", "") == rows_c[0].get("rule", ""),
                                 "max_affine_gap": gap, "grid_points": len(rows_g),
                                 "settings_gkx": json.dumps(set_g, sort_keys=True),
                                 "settings_cs": json.dumps(set_c, sort_keys=True),
                                 "rule": rows_g[0].get("rule", ""),
                                 "best_val_r2_gkx": max(r["val_r2"] for r in rows_g),
                                 "best_val_r2_cs": max(r["val_r2"] for r in rows_c),
                                 "gap_best_second_gkx": vr[-1] - vr[-2] if len(vr) > 1 else np.nan,
                                 "K_share_of_sum_y2": K / syy, "sum_d2_over_sum_y2": sdd / syy,
                                 "seconds": time.time() - s0, "tuned_as": setup}
                    print(f"{name} {setup}: same settings {done[key]['same_settings']}, same order "
                          f"{done[key]['same_order']}, affine gap {gap:.2e}, {done[key]['seconds']:.0f}s", flush=True)
                r = dict(done[key])
                saved = summary.loc[(summary["window"] == t.window_label(window))
                                    & np.isclose(summary["val_share"], val), "settings"]
                r["matches_05_summary"] = bool(len(saved)) and json.loads(saved.iloc[0]) == json.loads(r["settings_gkx"])
                out_rows.append({"model": name, "window": t.window_label(window), "val_share": val, "build_year": b, **r})
    out = pd.DataFrame(out_rows)
    path = Path(args.results) / "tables" / "07c_r2cs_tuning_check.csv"
    # other models' rows are kept (a run with --models replaces only those models' rows)
    load_src("06_evaluate").merge_rows(path, out, ["model"], args.replace).to_csv(path, index=False, float_format="%.10g")
    ok = (out["same_settings"] & out["same_order"] & out["same_n_trees_all_points"] & out["same_rule"]
          & (out["max_affine_gap"] < 1e-10)).all()
    pd.set_option("display.width", 250)
    print(out[["model", "window", "val_share", "same_settings", "same_order", "same_n_trees_all_points",
               "max_affine_gap", "matches_05_summary", "gap_best_second_gkx"]].to_string(index=False))
    print(f"\nEquivalence {'HOLDS' if ok else 'FAILS'} in every tuning; 05 summary matched in "
          f"{int(out['matches_05_summary'].sum())}/{len(out)}. Saved {path}; done in {time.time() - t0:,.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
