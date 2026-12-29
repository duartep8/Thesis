"""Step 25 (robustness, added after the main results; pre-committed in CLAUDE.md, 2026-12-29): do LightGBM's yearly-vs-once
differences in mean return (14) and in FF5 + momentum alpha (15) hold under other bagging seeds?

Usage (after 14 and 15 on each seed's saved results tree, nothing refit):
    for s in 43 44; do
      python src/14_mean_tests.py       --models lgbm --results results/predictions/robustness/lgbm_seed$s
      python src/15_alpha_diff_tests.py --models lgbm --results results/predictions/robustness/lgbm_seed$s
    done
    python src/25_seed_mean_alpha.py [--results results]

Seed 42 = the main results (<results>/tables). Family: 14/15's yearly_vs_once, 12 tests (window x validation share), gross and net,
Holm over the 12 per return kind and seed, exactly as saved by 14 and 15 (Holm is recomputed here as a check).
A result holds if its Holm p is below 5% with the same sign under all three seeds.
Writes <results>/tables/robustness/lgbm_seeds/mean_alpha_tests.csv (one row per test).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 43, 44]
KEYS = ["measure", "returns", "window", "val_share"]


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def load(tables, seed):
    out = []
    for script, measure, col in (("14", "mean_return", "mean_diff_ann"), ("15", "alpha", "alpha_diff_ann")):
        t = pd.read_csv(tables / f"{script}_lgbm_pairs.csv")
        t = t[t["family"] == "yearly_vs_once"]
        check(len(t) == 24 and not t["identical"].any() and not t["duplicate"].any(), f"seed {seed}, {script}: not 12 distinct tests x 2")
        for _, g in t.groupby("returns"):
            check(np.allclose(multipletests(g["p"], method="holm")[1], g["p_holm"], atol=1e-4), f"seed {seed}, {script}: Holm differs")
        out.append(pd.DataFrame({"measure": measure, "returns": t["returns"], "window": t["a_window"], "val_share": t["a_val"].round(2),
                                 f"diff_{seed}": t[col], f"t_{seed}": t["t_nw"], f"p_{seed}": t["p"], f"p_holm_{seed}": t["p_holm"]}))
    return pd.concat(out).set_index(KEYS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(ROOT / "results"))
    args = parser.parse_args()
    res = Path(args.results)
    trees = {s: res / "predictions" / "robustness" / f"lgbm_seed{s}" for s in SEEDS[1:]}
    ref = pd.read_parquet(res / "portfolios" / "lgbm_expanding_val30_yearly_net.parquet")["gross"]
    for s, tree in trees.items():
        x = pd.read_parquet(tree / "portfolios" / "lgbm_expanding_val30_yearly_net.parquet")["gross"]
        check(x.index.equals(ref.index) and not np.array_equal(x, ref), f"seed {s}: other months, or the same returns as seed 42")
    t = pd.concat([load(res / "tables", 42)] + [load(tree / "tables", s) for s, tree in trees.items()], axis=1).reset_index()
    check(len(t) == 48 and t.notna().all().all(), "a test is missing for some seed")
    sig = np.column_stack([t[f"p_holm_{s}"] < 0.05 for s in SEEDS])
    sign = np.column_stack([np.sign(t[f"diff_{s}"]) for s in SEEDS])
    t["n_seeds_sig"] = sig.sum(axis=1)
    t["same_sign"] = (sign == sign[:, :1]).all(axis=1)
    t["diff_range"] = t[[f"diff_{s}" for s in SEEDS]].max(axis=1) - t[[f"diff_{s}" for s in SEEDS]].min(axis=1)
    t["holds"] = (t["n_seeds_sig"] == 3) & t["same_sign"]
    dest = res / "tables" / "robustness" / "lgbm_seeds"
    dest.mkdir(parents=True, exist_ok=True)
    t.to_csv(dest / "mean_alpha_tests.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    print("LightGBM, yearly minus once (per year), seeds 42 (main), 43, 44; Holm over the 12 tests per measure, return kind and seed")
    print(t.drop(columns=[f"p_{s}" for s in SEEDS]).round(4).to_string(index=False))
    print("\nTests per measure and return kind: Holm-significant per seed, under any seed, and under all three with the same sign")
    g = t.assign(**{f"sig_{s}": sig[:, i] for i, s in enumerate(SEEDS)}, any_seed=sig.any(axis=1)).groupby(["measure", "returns"], sort=False)
    print(g[[f"sig_{s}" for s in SEEDS] + ["any_seed", "holds"]].sum().to_string())
    print("\nHolm-significant under at least one seed:")
    print(t[t["n_seeds_sig"] > 0][KEYS + [f"{c}_{s}" for c in ("diff", "t", "p_holm") for s in SEEDS] + ["holds"]].round(4).to_string(index=False))
    print(f"\nMedian |difference| {t['diff_42'].abs().median():.4f} (seed 42) against a median seed range of {t['diff_range'].median():.4f}; "
          f"sign changes in {int((~t['same_sign']).sum())} of {len(t)}")
    print(f"Saved {dest}/mean_alpha_tests.csv")


if __name__ == "__main__":
    main()
