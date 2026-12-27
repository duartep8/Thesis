"""Step 20: the GKX replication's versions side by side (reads the tables of 17-19; computes no model).

Usage:
    python src/20_gkx_versions.py [--tables results/tables] [--v1 results/tables/archive/gkx_v1]

  v1     the first run (2026-12-22): monthly-median fill of missing ni_inc8q / f_score, validation squared error (archived)
  sqval  the v2 panel (missing -> 0) with the choices the validation squared error would make (sensitivity)
  v2     the corrected main run (CLAUDE.md, 2026-12-26): missing -> 0, validation Huber loss
  GKX    Gu, Kelly & Xiu (2020), from 18's table
v1 -> sqval is the effect of the fill, sqval -> v2 that of the criterion.
Writes gkx_versions.{csv,md} (results), gkx_versions_builds.csv (the chosen settings per build) and
gkx_dispersion.csv, a post hoc calculation for the top-1,000 / bottom-1,000 gap (added after the v2 results were seen): what
v2's pooled R^2 would be if the within-month differences between predictions were shrunk by the factor s that makes our VW
H-L predicted spread equal to GKX's (the month means of the predictions stay). From 18's size decomposition:
within(s) = (2 s b - s^2) V, with b the within-month slope and V = sum p^2 / sum y^2. Not a forecast: s uses GKX's results.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["enet_h", "gbrt_h"]
VERSIONS = ["v1", "sqval", "v2"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", default=str(ROOT / "results" / "tables"))
    parser.add_argument("--v1", default=str(ROOT / "results" / "tables" / "archive" / "gkx_v1"))
    args = parser.parse_args()
    tables, v1 = Path(args.tables), Path(args.v1)
    spec = importlib.util.spec_from_file_location("e18", ROOT / "src" / "18_gkx_evaluate.py")
    e18 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e18)
    where = {"v1": (v1, "gkx"), "sqval": (tables, "gkx_sqval"), "v2": (tables, "gkx")}
    t = {(v, k): pd.read_csv(d / f"{p}_{k}.csv") for v, (d, p) in where.items() for k in ("r2", "hl", "dm", "hl_skip")}
    gkx = {(meas, s): {"enet_h": a, "gbrt_h": b} for meas, s, a, b, _ in e18.GKX}

    rows = []

    def add(group, measure, sample, get, ref=None):
        """get(version, model) -> value; ref: the key of GKX's number."""
        for m in MODELS:
            rows.append({"group": group, "measure": measure, "sample": sample, "model": m,
                         **{v: get(v, m) for v in VERSIONS}, "gkx": gkx.get(ref, {}).get(m, np.nan)})

    def pick(table, **where_):
        d = table
        for c, x in where_.items():
            d = d[d[c] == x]
        assert len(d) == 1, (where_, len(d))
        return d.iloc[0]

    robust_v1 = pd.read_csv(v1 / "gkx_robust_portfolios.csv")  # v1's 18 had no >= NYSE p20 rows; 19 computes the same

    def p20_v1(m, w):
        return pick(robust_v1, signal=m, variant="size >= NYSE p20", weighting=w, holding="no skip", period="1987-2016")["hl_sharpe"]

    for s in ("all", "top1000", "bottom1000"):
        add("R2", "R2oos, GKX (%)", s, lambda v, m: 100 * pick(t[v, "r2"], model=m, sample=s)["r2_gkx"], ("R2oos", s))
        add("R2", "R2, cross-sectional (%)", s, lambda v, m: 100 * pick(t[v, "r2"], model=m, sample=s)["r2_cs"])
    for w in ("EW", "VW"):
        for name, col, scale in (("H-L Avg (monthly %)", "avg", 100), ("H-L Sharpe (annual)", "sharpe", 1),
                                 ("FF5+Mom alpha (monthly %)", "alpha_m", 100), ("FF5+Mom alpha t", "alpha_t", 1),
                                 ("Turnover, each side scaled to 0.5 (%)", "turnover_half", 100)):
            add("H-L", name, w, lambda v, m: scale * pick(t[v, "hl"], model=m, sample="all", weighting=w)[col], (name, w))
        add("H-L top 1000", "H-L Sharpe, deciles within the top 1,000", w,
            lambda v, m: pick(t[v, "hl"], model=m, sample="top1000", weighting=w)["sharpe"])
        add("H-L variants", "H-L Sharpe, >= NYSE p20 (no microcaps)", w,
            lambda v, m: p20_v1(m, w) if v == "v1" else pick(t[v, "hl"], model=m, sample=">= NYSE p20", weighting=w)["sharpe"],
            ("H-L Sharpe (annual)", f"{w}, >= NYSE p20 stocks"))
        for s in ("all", ">= NYSE p20"):
            add("H-L variants", f"H-L Sharpe, {s}, one-month skip", w,
                lambda v, m: pick(t[v, "hl_skip"], model=m, sample=s, weighting=w, holding="one-month skip")["sharpe"])
    out = pd.DataFrame(rows)
    dm = pd.DataFrame([{"group": "DM", "measure": "Diebold-Mariano (positive = GBRT+H better)", "sample": s, "model": "gbrt vs enet",
                        **{v: pick(t[v, "dm"], sample=s)["dm_stat"] for v in VERSIONS},
                        "gkx": e18.GKX_DM[0] if s == "all" else np.nan} for s in ("all", "top1000", "bottom1000")])
    out = pd.concat([out, dm], ignore_index=True)
    out["effect_fill"], out["effect_criterion"] = out["sqval"] - out["v1"], out["v2"] - out["sqval"]
    out.to_csv(tables / "gkx_versions.csv", index=False, float_format="%.6g")

    builds = []
    for m, keys in (("enet_h", ["lam", "n_used"]), ("gbrt_h", ["depth", "learning_rate", "n_trees", "n_used"])):
        f = {"v1": pd.read_csv(v1 / f"gkx_{m}_fits.csv"), "sqval": pd.read_csv(tables / f"gkx_{m}_sqval_fits.csv"),
             "v2": pd.read_csv(tables / f"gkx_{m}_fits.csv")}
        for b in f["v2"]["build_year"]:
            r = {v: pick(f[v], build_year=b) for v in VERSIONS}
            chosen = keys[:-1]
            builds.append({"model": m, "build_year": b, **{f"{k}_{v}": r[v][k] for k in keys for v in VERSIONS},
                           "same_v1_sqval": all(r["v1"][k] == r["sqval"][k] for k in chosen),
                           "same_sqval_v2": all(r["sqval"][k] == r["v2"][k] for k in chosen)})
    builds = pd.DataFrame(builds)
    builds.to_csv(tables / "gkx_versions_builds.csv", index=False, float_format="%.6g")

    size = pd.read_csv(tables / "gkx_size_r2.csv")
    disp = []
    for r in size.itertuples():
        ours = 100 * pick(t["v2", "hl"], model=r.model, sample="all", weighting="VW")["pred"]
        theirs = gkx["H-L Pred (monthly %)", "VW"][r.model]
        s, V = theirs / ours, r.sd_pred_within ** 2 / (r.sd_y ** 2 + r.mean_y ** 2)
        assert abs((2 * r.slope_within - 1) * V - r.within) < 2e-5, (r.model, r.sample)
        shrunk = (2 * s * r.slope_within - s ** 2) * V
        disp.append({"model": r.model, "sample": r.sample, "pred_spread_ours": ours, "pred_spread_gkx": theirs, "s": s,
                     "r2": 100 * r.r2_gkx, "within": 100 * r.within, "between": 100 * r.between, "within_shrunk": 100 * shrunk,
                     "r2_shrunk": 100 * (shrunk + r.between), "r2_constant": 100 * r.r2_constant,
                     "r2_gkx_paper": gkx["R2oos", r.sample][r.model]})
    disp = pd.DataFrame(disp)
    disp.to_csv(tables / "gkx_dispersion.csv", index=False, float_format="%.6g")

    show = lambda x: "" if pd.isna(x) else f"{x:.2f}"
    md = ["# GKX replication: v1, the squared-error sensitivity, v2 and GKX side by side", "",
          "v1 = first run (month label in the fill of missing `ni_inc8q` / `f_score`; validation squared error). sqval = the "
          "corrected fill with the validation squared error. **v2 = the main replication** (corrected fill, validation Huber "
          "loss). v1 → sqval is the effect of the fill, sqval → v2 that of the criterion. Test 1987–2016, all-stock models. "
          "Written by `src/20_gkx_versions.py`.", "",
          "| measure | sample | model | v1 | sqval | **v2** | GKX | fill effect | criterion effect |", "|" + "---|" * 9]
    for r in out.itertuples():
        md.append(f"| {r.measure} | {r.sample} | {r.model} | {show(r.v1)} | {show(r.sqval)} | **{show(r.v2)}** | {show(r.gkx)} | "
                  f"{r.effect_fill:+.2f} | {r.effect_criterion:+.2f} |")
    md += ["", e18.GKX_A10.replace("(*) ", ""), "", "Builds (of 30) with the same chosen settings (`gkx_versions_builds.csv`):", ""]
    for m, g in builds.groupby("model"):
        md.append(f"- {m}: v1 and sqval {int(g['same_v1_sqval'].sum())}; sqval and v2 {int(g['same_sqval_v2'].sum())}")
    (tables / "gkx_versions.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nPost hoc: v2 with GKX's predicted spread (R2 in %)\n" + disp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
