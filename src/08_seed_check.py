"""Step 8 (diagnostic, not part of the protocol): seed noise of LightGBM or a neural network. The main results keep
seed 42 (neural networks: the 10-member ensemble of seeds 42-51).

Usage:
    python src/08_seed_check.py fit [--model lgbm|nn1|nn2|nn3] --seed 43 [--panel data/panel.parquet]
                                    [--results results] [--test-start 1990] [--test-end 2025] [--refit]
    python src/08_seed_check.py compare [--model lgbm] --seeds 43 44 [--results results]
    (neural networks: fit only with --seed 42, the control; compare refuses NN seeds other than 42)
    python src/08_seed_check.py halves --model nn2 [--panel data/panel.parquet] [--results results] [--refit]
    python src/08_seed_check.py compare-halves --model nn2 [--results results]

fit: refits the model's main setups (each window x validation share in <results>/tables/05_<model>_summary.csv;
once and yearly) with another seed (LightGBM: its master seed, bagging rows; neural network: the initial weights and
the batch shuffles), keeping each setup's tuned settings (n_trees, or the NN's n_steps, included) for every build;
nothing is re-tuned. Fitting and predicting use 05_train.py's own run_setup,
manifests and evaluation, so only the seed differs. Each seed gets a self-contained results tree inside the
ignored predictions folder (it holds PERMNOs):
    <results>/predictions/robustness/<model>_seed<N>/{predictions,models,portfolios,tables}/
and 06_evaluate.py --model <model> --results <that folder> evaluates it unchanged. With --seed 42 the predictions must
equal the main ones bit for bit (control; checked by compare, which stops if the seed-42 folder is missing, empty or
does not hold every main predictions file).

compare: seed 42 (the main results) against the others. Writes aggregates to <results>/tables/robustness/<model>_seeds/:
    setups.csv   per setup: R^2 (cross-sectional r2_cs, the main R^2, recomputed from each seed's predictions; and
                 Gu, Kelly & Xiu's oos_r2 from 05), gross and net Sharpe ratios and turnover (06) for each seed,
                 their range and sd
    tests.csv    each tested difference (06_<model>_sharpe_tests.csv, every missing-return version) for each seed: the
                 Sharpe difference, bootstrap p, Holm p, significance at 5% (Holm), and whether it changes across seeds
    spread_vs_tests.csv  per test group and return kind: typical seed range of the tested difference against its size
    seed<N>/     copies of that seed's 05/06 tables

Neural networks are 10-member ensembles since 2026-12-19 (05_train.NeuralNet.N_MEMBERS): fit --seed N would refit the
ensemble of seeds N .. N + 9, which overlaps the main 42 .. 51 for any N up to 51 (e.g. 43 .. 52), so compare would
understate the noise. fit and compare therefore refuse NN seeds other than 42 (fit --seed 42 remains as the control).
The NN noise check of the ensemble (pre-committed 2026-12-19) is halves / compare-halves:

halves: two disjoint 5-member ensembles per setup, members 0-4 (seeds 42-46) and 5-9 (seeds 47-51), averaged from the
main run's saved members (<results>/models/<model>/<setup>_<build>.pt); nothing is trained. Predictions go through
05_train.run_setup itself (c, demeaning within the month, frames, coverage checks), so only the member set differs;
each half gets a results tree <results>/predictions/robustness/<model>_members<first seed>-<last seed>/ like a seed
folder, for 06_evaluate.py and 14_mean_tests.py (--results <tree>). Checks: the 10 members through this path equal
the main predictions of the reference setup bit for bit, and the mean of the two halves equals the main predictions
of every setup (float32 rounding).
compare-halves: per setup and per tested difference (06's Sharpe-ratio tests, 14's mean-return tests, baseline
missing returns, distinct tests), the two halves against each other and against the 10-member ensemble, written to
<results>/tables/robustness/<model>_ensemble_halves/:
    setups.csv        r2_cs (main R^2), r2_gkx (Gu, Kelly & Xiu's conventional R^2, complementary; added 2026-12-22),
                      gross and net Sharpe ratios of each half and of the ensemble; the gap between the halves
    sharpe_tests.csv  each Sharpe-ratio test: difference and Holm p in each half and in the ensemble
    mean_tests.csv    each mean-return test (14), the same
    spread.csv        per test family and return kind: median |difference| (ensemble), median and largest gap between
                      the halves, the implied seed-noise sd of the 10-member ensemble (rms gap / 2: two independent
                      5-member means differ with variance 2 s^2 / 5, a 10-member mean has variance s^2 / 10), sign
                      changes, tests Holm-significant in the ensemble and in both halves with the same sign (hold)
"""

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["window", "freq", "val_share"]
TEST_KEYS = ["group", "missing_version", "returns", "a_window", "a_freq", "a_val", "b_window", "b_freq", "b_val"]


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def seed_root(results, seed, model="lgbm"):
    return Path(results) / "predictions" / "robustness" / f"{model}_seed{seed}"


class SavedMembers:
    """A NeuralNet stand-in for 05_train.run_setup that trains nothing: fit() returns a handle, save() (called by
    run_setup with <setup>_<build> before predicting) loads members `members` of that fit's saved ensemble from
    `model_dir`, predict() averages them with NeuralNet.predict."""

    def __init__(self, nn, members, model_dir):
        self.nn, self.members, self.model_dir, self.name = nn, list(members), Path(model_dir), nn.name

    def fit(self, X, y, settings, seed):
        return {}

    def save(self, handle, path, chars):
        torch = self.nn._torch()
        states = torch.load(self.model_dir / f"{path.name}.pt")
        check(isinstance(states, list) and len(states) == self.nn.N_MEMBERS,
              f"{path.name}.pt: not a {self.nn.N_MEMBERS}-member ensemble")
        nets = []
        for k in self.members:
            net = self.nn._network(torch, len(chars), 0)  # the architecture; the weights are loaded
            net.load_state_dict(states[k])
            net.eval()
            nets.append(net)
        handle["nets"] = nets

    def predict(self, handle, X):
        return self.nn.predict(handle["nets"], X)

    def n_nonzero(self, handle):
        return self.nn.n_nonzero(handle["nets"])


def build_tree(args, t, model, out, label, extra=None, nn=None):
    """Refit (or, for SavedMembers, re-average) the main setups of args.model with their tuned settings into the results
    tree `out` (predictions with manifests, portfolios, 05 summary and fit log), as 05 does. extra: added to the fixed
    settings (recorded in the manifest and the predictions); nn: the NeuralNet behind a SavedMembers."""
    t0 = time.time()
    base = nn or model
    for sub in (f"predictions/{args.model}", f"models/{args.model}/diagnostic", "portfolios", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    main = pd.read_csv(Path(args.results) / "tables" / f"05_{args.model}_summary.csv")
    main["val_share"] = main["val_share"].round(2)

    chars = [l.strip() for l in t.CHARS_153_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
    data, df = t.load_data(args.panel, chars)
    target = df[["id", "eom", "ret_exc_lead1m"]]
    commit, dirty = t.git_version()
    run = {"test_start": args.test_start, "test_end": args.test_end, "panel_sha256": t.file_sha256(args.panel),
           "chars": chars, "code_sha256": t.training_code_sha256(base), "git_commit": commit, "git_dirty": dirty,
           "panel": str(args.panel)}
    print(f"{args.model} {label}: panel {len(df):,} rows; training code sha256 {run['code_sha256'][:12]}...; out {out}")

    p04 = t.load_src("04_portfolios")
    pf_panel = p04.load_panel(args.panel, args.clean)
    builds = list(range(args.test_start - 1, args.test_end))
    cache, fit_log, summary, once_preds = {}, [], [], {}
    for window in t.WINDOWS:
        for val in sorted(t.VAL_SHARES):
            rows = main[(main["window"] == t.window_label(window)) & (main["val_share"] == round(val, 2))]
            if rows.empty:
                continue
            check(rows["settings"].nunique() == 1, f"settings differ between once and yearly for {window} {val}")
            settings = json.loads(rows["settings"].iloc[0]) | (extra or {})
            name = t.setup_name(window, val)
            path = out / "predictions" / args.model / f"{name}.parquet"
            print(f"{name}: settings {settings}", flush=True)
            preds = t.load_or_fit(
                path, t.expected_manifest(base, run, window, val, fixed_settings=settings), args.refit, run, data,
                lambda: t.run_setup(model, data, window, val, builds, args.test_end, out, cache, fit_log, [],
                                    fixed_settings=settings))
            check((preds["seed"] == t.SEED).all(), f"{name}: predictions carry another seed")
            constant = preds.groupby(["freq", "build_year"])["pred"].nunique().eq(1)
            for freq in ("once", "yearly"):
                row = {"model": args.model, "seed": label, "window": t.window_label(window), "val_share": val,
                       "freq": freq, "n_fits": 1 if freq == "once" else preds["build_year"].nunique(),
                       "settings": json.dumps(settings, sort_keys=True), "constant_fits": int(constant.loc[freq].sum())}
                row.update(t.evaluate(p04, pf_panel, preds, target, args.model, name, freq, out))
                p = preds[(preds["freq"] == freq) & ((preds["age"] == 0) if freq == "yearly" else True)]
                row["pred_sd"] = p["pred"].std()
                row["pred_sd_cs"] = p.groupby("ret_month")["pred"].std().mean()
                dist = p.groupby("ret_month")["pred"].nunique()
                row["distinct_median"], row["distinct_min"] = float(dist.median()), int(dist.min())
                summary.append(row)
            once_preds[(t.window_label(window), val)] = preds[preds["freq"] == "once"].sort_values(["eom", "id"])["pred"].to_numpy()

    summary = pd.DataFrame(summary)
    summary["note"] = np.where(summary["constant_fits"] > 0, summary["constant_fits"].astype(str) + " constant fit(s); ", "")
    for val in t.VAL_SHARES:
        a, b = once_preds.get(("15y", val)), once_preds.get(("expanding", val))
        if a is not None and b is not None and np.array_equal(a, b):
            summary.loc[(summary["freq"] == "once") & (summary["val_share"] == val)
                        & summary["window"].isin(["15y", "expanding"]), "note"] += "15y = expanding (same Dec 1989 fit)"
    summary["near_constant_rule_failed"] = summary["constant_fits"] > 0
    summary.to_csv(out / "tables" / f"05_{args.model}_summary.csv", index=False, float_format="%.6g")
    if fit_log:
        pd.DataFrame(fit_log).to_csv(out / "tables" / f"05_{args.model}_fits.csv", index=False, float_format="%.6g")
    print(summary[KEYS + ["r2_cs", "oos_r2", "sharpe", "turnover", "distinct_min"]].to_string(index=False))
    print(f"Saved {out}/tables/05_{args.model}_summary.csv; done in {time.time() - t0:,.0f}s")
    return data


def refuse_nn_seeds(model, seeds):
    """NN fits are 10-member ensembles of seeds N .. N + 9, so another N overlaps the main 42 .. 51: refuse it."""
    other = [s for s in seeds if s != 42]
    check(not (model.startswith("nn") and other),
          f"{model}: seeds {other} refused: a NN fit with seed N is the ensemble of seeds N .. N + 9, which overlaps the "
          f"main 42 .. 51; the NN noise check is the halves comparison (08_seed_check.py halves / compare-halves)")


def fit(args):
    refuse_nn_seeds(args.model, [args.seed])
    t = load_src("05_train")
    t.SEED = args.seed  # module global read by run_setup, the manifest and the training-code hash
    model = t.MODELS[args.model]()
    build_tree(args, t, model, seed_root(args.results, args.seed, args.model), args.seed)


HALVES = [range(0, 5), range(5, 10)]  # member indices: seeds SEED + 0..4 and SEED + 5..9


def half_root(results, model, members, seed=42):
    return Path(results) / "predictions" / "robustness" / f"{model}_members{seed + members[0]}-{seed + members[-1]}"


def halves(args):
    t = load_src("05_train")
    nn = t.MODELS[args.model]()
    check(isinstance(nn, t.NeuralNet), "halves: neural networks only")
    check(t.SEED == 42 and nn.N_MEMBERS == 10, "halves: written for the 10-member ensemble of seeds 42-51")
    model_dir = Path(args.results) / "models" / args.model
    main_dir = Path(args.results) / "predictions" / args.model
    keys = ["freq", "build_year", "age", "eom", "id"]
    half_preds = []
    for members in HALVES:
        seeds = [t.SEED + k for k in members]
        out = half_root(args.results, args.model, members)
        data = build_tree(args, t, SavedMembers(nn, members, model_dir), out, f"members {seeds[0]}-{seeds[-1]}",
                          extra={"members": seeds}, nn=nn)
        half_preds.append(out / "predictions" / args.model)
    # checks: the two halves average to the main predictions; all 10 members through this path = main, bit for bit
    worst = 0.0
    for f in sorted(main_dir.glob("*.parquet")):
        m = pd.read_parquet(f).sort_values(keys, ignore_index=True)
        a, b = (pd.read_parquet(d / f.name).sort_values(keys, ignore_index=True) for d in half_preds)
        check(m[keys].equals(a[keys]) and m[keys].equals(b[keys]), f"{f.name}: rows differ between the halves and main")
        gap = np.abs((a["pred"].to_numpy(np.float64) + b["pred"].to_numpy(np.float64)) / 2 - m["pred"].to_numpy(np.float64))
        worst = max(worst, float(gap.max()))
    check(worst < 1e-7, f"mean of the halves differs from the main predictions by up to {worst:.2e}")
    print(f"Check: mean of the two halves = main predictions in every setup (largest gap {worst:.1e}, float32 rounding)")
    main = pd.read_csv(Path(args.results) / "tables" / f"05_{args.model}_summary.csv")
    ref = main[(main["window"] == "expanding") & np.isclose(main["val_share"], 0.30)]
    settings = json.loads(ref["settings"].iloc[0])
    full = t.run_setup(SavedMembers(nn, range(nn.N_MEMBERS), model_dir), data, "expanding", 0.30,
                       list(range(args.test_start - 1, args.test_end)), args.test_end,
                       half_root(args.results, args.model, HALVES[0]), {}, [], [], fixed_settings=settings)
    full = full.sort_values(keys, ignore_index=True)
    m = pd.read_parquet(main_dir / "expanding_val30.parquet").sort_values(keys, ignore_index=True)
    norm = lambda d: [pd.to_datetime(d[c]).astype("datetime64[ns]").to_numpy() if c == "eom" else d[c].to_numpy(np.int64)
                      if c != "freq" else d[c].to_numpy() for c in keys]  # in memory vs parquet: dtypes differ
    same = (len(full) == len(m) and all(np.array_equal(x, y) for x, y in zip(norm(full), norm(m)))
            and full["pred"].to_numpy().tobytes() == m["pred"].to_numpy().tobytes())
    check(same, "the 10 saved members do not reproduce the main expanding_val30 predictions bit for bit")
    print("Check: the 10 saved members through 05's run_setup reproduce the main expanding_val30 predictions bit for bit")


def compare_halves(args):
    res, mdl = Path(args.results), args.model
    dest = res / "tables" / "robustness" / f"{mdl}_ensemble_halves"
    dest.mkdir(parents=True, exist_ok=True)
    trees = {"A": half_root(res, mdl, HALVES[0]) / "tables", "B": half_root(res, mdl, HALVES[1]) / "tables",
             "full": res / "tables"}
    labels = {"A": "members 42-46", "B": "members 47-51", "full": "10 members"}
    print(f"{mdl}: half A = {labels['A']}, half B = {labels['B']}, full = the 10-member ensemble (main results)")
    t = load_src("05_train")
    target = pd.read_parquet(args.panel, columns=["id", "eom", "ret_exc_lead1m"])
    target["eom"] = pd.to_datetime(target["eom"]).astype("datetime64[ns]")
    pred_dirs = {"A": half_root(res, mdl, HALVES[0]) / "predictions" / mdl,
                 "B": half_root(res, mdl, HALVES[1]) / "predictions" / mdl, "full": res / "predictions" / mdl}

    # per setup
    parts = []
    for k, tab in trees.items():
        r2 = r2_cs_by_setup(pred_dirs[k], target, t, gkx=True)
        s06 = pd.read_csv(tab / f"06_{mdl}_summary.csv")[KEYS + ["gross_sharpe", "net_sharpe"]]
        s06["val_share"] = s06["val_share"].round(2)
        parts.append(r2.merge(s06, on=KEYS, validate="1:1").set_index(KEYS).add_suffix(f"_{k}"))
    setups = pd.concat(parts, axis=1).reset_index()
    for m in ("r2_cs", "r2_gkx", "gross_sharpe", "net_sharpe"):
        setups[f"{m}_gap"] = setups[f"{m}_A"] - setups[f"{m}_B"]
    setups.to_csv(dest / "setups.csv", index=False, float_format="%.6g")

    def tests_table(fname, keys, dcol, pcol, filt):
        frames = []
        for k, tab in trees.items():
            d = filt(pd.read_csv(tab / fname))
            for c in ("a_val", "b_val"):
                d[c] = d[c].round(2)
            frames.append(d.set_index(keys))
        common = frames[0].index.intersection(frames[1].index).intersection(frames[2].index)
        out = frames[2].loc[common, ["identical", "duplicate"]].copy()
        for k, d in zip(trees, frames):
            out[f"diff_{k}"] = d.loc[common, dcol]
            out[f"p_holm_{k}"] = d.loc[common, pcol]
        out["gap"] = out["diff_A"] - out["diff_B"]
        sig = {k: out[f"p_holm_{k}"] < 0.05 for k in trees}
        same_sign = (np.sign(out["diff_A"]) == np.sign(out["diff_full"])) & (np.sign(out["diff_B"]) == np.sign(out["diff_full"]))
        out["sign_change_halves"] = np.sign(out["diff_A"]) != np.sign(out["diff_B"])
        out["sig_full"] = sig["full"]
        out["holds_in_both_halves"] = sig["full"] & sig["A"] & sig["B"] & same_sign
        return out.reset_index()

    sharpe = tests_table(f"06_{mdl}_sharpe_tests.csv", ["group", "returns", "a_window", "a_freq", "a_val", "b_window",
                                                        "b_freq", "b_val"], "diff", "p_holm",
                         lambda d: d[d["missing_version"] == "baseline"].drop(columns=["missing_version"]))
    sharpe = sharpe.rename(columns={"group": "family"})
    mean = tests_table(f"14_{mdl}_pairs.csv", ["family", "returns", "a_window", "a_freq", "a_val", "b_window", "b_freq",
                                               "b_val"], "mean_diff_ann", "p_holm", lambda d: d)
    sharpe.to_csv(dest / "sharpe_tests.csv", index=False, float_format="%.6g")
    mean.to_csv(dest / "mean_tests.csv", index=False, float_format="%.6g")

    rows = []
    for kind, tt in (("sharpe", sharpe), ("mean_ann", mean)):
        live = tt[~tt["identical"].astype(bool) & ~tt["duplicate"].astype(bool)]
        for (fam, ret), g in live.groupby(["family", "returns"]):
            rows.append({"measure": kind, "family": fam, "returns": ret, "tests": len(g),
                         "median_abs_diff_full": g["diff_full"].abs().median(),
                         "median_abs_gap_halves": g["gap"].abs().median(), "max_abs_gap_halves": g["gap"].abs().max(),
                         "implied_sd_full": float(np.sqrt((g["gap"] ** 2).mean()) / 2),
                         "sign_changes_halves": int(g["sign_change_halves"].sum()),
                         "sig_holm_full": int(g["sig_full"].sum()), "sig_holm_A": int((g["p_holm_A"] < .05).sum()),
                         "sig_holm_B": int((g["p_holm_B"] < .05).sum()),
                         "hold_in_both_halves": int(g["holds_in_both_halves"].sum())})
    spread = pd.DataFrame(rows)
    spread.to_csv(dest / "spread.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 250)
    print("\nPer setup, gap between the halves (A - B):")
    print(setups[KEYS + ["r2_cs_gap", "r2_gkx_gap", "gross_sharpe_gap", "net_sharpe_gap"]].round(4).to_string(index=False))
    print("\nTested differences (distinct tests): ensemble size of the difference against the gap between the halves")
    print(spread.round(3).to_string(index=False))
    for kind, tt in (("Sharpe-ratio", sharpe), ("mean-return", mean)):
        sig = tt[tt["sig_full"] & ~tt["duplicate"].astype(bool)]
        print(f"\n{kind} tests Holm-significant in the 10-member ensemble ({len(sig)}); hold = also in both halves, same sign:")
        if len(sig):
            print(sig[["family", "returns", "a_window", "a_freq", "a_val", "b_window", "b_freq", "b_val", "diff_full",
                       "p_holm_full", "diff_A", "p_holm_A", "diff_B", "p_holm_B", "holds_in_both_halves"]]
                  .round(4).to_string(index=False))
    print(f"\nSaved {dest}/setups.csv, sharpe_tests.csv, mean_tests.csv, spread.csv")


def control(results, model="lgbm", seed=42):
    """Seed-42 refit through this script against the main predictions: must be bit-identical. A missing, empty or
    partial control folder (its predictions files not exactly the main folder's) is an error, not a pass."""
    root = seed_root(results, seed, model) / "predictions" / model
    main = Path(results) / "predictions" / model
    check(root.is_dir(), f"seed-42 control missing: {root} does not exist (run: 08_seed_check.py fit --model {model} --seed 42)")
    have = sorted(f.name for f in root.glob("*.parquet"))
    want = sorted(f.name for f in main.glob("*.parquet"))
    check(len(have) > 0, f"seed-42 control empty: no predictions in {root}")
    check(have == want, f"seed-42 control partial: {len(have)} files, the main folder has {len(want)} "
          f"(missing {sorted(set(want) - set(have))[:5]}, extra {sorted(set(have) - set(want))[:5]})")
    same, n = 0, 0
    for f in sorted(root.glob("*.parquet")):
        keys = ["freq", "build_year", "age", "eom", "id"]
        a = pd.read_parquet(f).sort_values(keys, ignore_index=True)
        b = pd.read_parquet(main / f.name).sort_values(keys, ignore_index=True)
        n += 1
        same += int(len(a) == len(b) and a[keys].equals(b[keys]) and a["pred"].to_numpy().tobytes() == b["pred"].to_numpy().tobytes())
    return same, n


def r2_cs_by_setup(pred_dir, target, t, gkx=False):
    """Cross-sectional R^2 (05_train.r2_cs) per setup and frequency from a predictions folder; with gkx, also the
    conventional R^2 of Gu, Kelly & Xiu (05_train.r2_oos, no demeaning) as r2_gkx."""
    rows = []
    for f in sorted(Path(pred_dir).glob("*.parquet")):
        p = pd.read_parquet(f, columns=["id", "eom", "ret_month", "pred", "window", "val_share", "freq", "age"])
        p["eom"] = pd.to_datetime(p["eom"]).astype("datetime64[ns]")
        p["ret_month"] = pd.to_datetime(p["ret_month"])
        for freq in ("once", "yearly"):
            q = p[(p["freq"] == freq) & ((p["age"] == 0) if freq == "yearly" else True)].merge(target, on=["id", "eom"])
            q = q[q["ret_exc_lead1m"].notna()]
            rows.append({"window": q["window"].iloc[0], "freq": freq, "val_share": round(float(q["val_share"].iloc[0]), 2),
                         "r2_cs": t.r2_cs(q["ret_exc_lead1m"].to_numpy(float), q["pred"].to_numpy(float),
                                          t.month_index(q["ret_month"])),
                         **({"r2_gkx": t.r2_oos(q["ret_exc_lead1m"].to_numpy(float), q["pred"].to_numpy(float))}
                            if gkx else {})})
    return pd.DataFrame(rows)


def compare(args):
    res = Path(args.results)
    mdl = args.model
    refuse_nn_seeds(mdl, args.seeds)
    dest = res / "tables" / "robustness" / f"{mdl}_seeds"
    dest.mkdir(parents=True, exist_ok=True)
    seeds = [42] + [s for s in args.seeds if s != 42]
    tables = {42: res / "tables", **{s: seed_root(res, s, mdl) / "tables" for s in seeds[1:]}}

    ctl = control(res, mdl)
    print(f"Control: seed 42 through 08 reproduces the main predictions bit for bit in {ctl[0]}/{ctl[1]} files")
    check(ctl[0] == ctl[1], "seed-42 control failed: 08's refit differs from the main predictions")

    # per setup
    t = load_src("05_train")
    target = pd.read_parquet(args.panel, columns=["id", "eom", "ret_exc_lead1m"])
    target["eom"] = pd.to_datetime(target["eom"]).astype("datetime64[ns]")
    pred_dirs = {42: res / "predictions" / mdl, **{s: seed_root(res, s, mdl) / "predictions" / mdl for s in seeds[1:]}}
    rows = []
    for s in seeds:
        s05 = pd.read_csv(tables[s] / f"05_{mdl}_summary.csv")[KEYS + ["oos_r2"]]
        s05["val_share"] = s05["val_share"].round(2)
        s05 = s05.merge(r2_cs_by_setup(pred_dirs[s], target, t), on=KEYS, validate="1:1")
        s06 = pd.read_csv(tables[s] / f"06_{mdl}_summary.csv")[KEYS + ["gross_sharpe", "net_sharpe", "turnover"]]
        for d in (s05, s06):
            d["val_share"] = d["val_share"].round(2)
        rows.append(s05.merge(s06, on=KEYS, validate="1:1").assign(seed=s))
        if s != 42:
            for f in list(tables[s].glob(f"05_{mdl}_*.csv")) + list(tables[s].glob(f"06_{mdl}_*.csv")):
                (dest / f"seed{s}").mkdir(exist_ok=True)
                shutil.copy2(f, dest / f"seed{s}" / f.name)
    long = pd.concat(rows, ignore_index=True)
    check(long.groupby(KEYS).size().eq(len(seeds)).all(), "setups differ between seeds")
    measures = ["r2_cs", "oos_r2", "gross_sharpe", "net_sharpe", "turnover"]
    wide = long.pivot_table(index=KEYS, columns="seed", values=measures)
    out = pd.DataFrame(index=wide.index)
    for m in measures:
        for s in seeds:
            out[f"{m}_s{s}"] = wide[(m, s)]
        out[f"{m}_range"] = wide[m].max(axis=1) - wide[m].min(axis=1)
        out[f"{m}_sd"] = wide[m].std(axis=1, ddof=1)
    out = out.reset_index()
    out.to_csv(dest / "setups.csv", index=False, float_format="%.6g")

    # tests
    trows = []
    for s in seeds:
        tt = pd.read_csv(tables[s] / f"06_{mdl}_sharpe_tests.csv")
        tt[["a_val", "b_val"]] = tt[["a_val", "b_val"]].round(2)
        trows.append(tt[TEST_KEYS + ["duplicate", "diff", "p_boot", "p_holm"]].assign(seed=s))
    tl = pd.concat(trows, ignore_index=True)
    common = set.intersection(*(set(tl.loc[tl["seed"] == s, "group"]) for s in seeds))
    tl = tl[tl["group"].isin(common)]  # a test family added to 06 later (e.g. adjacent windows) may be missing
    check(tl.groupby(TEST_KEYS).size().eq(len(seeds)).all(), "tests differ between seeds")
    tw = tl.pivot_table(index=TEST_KEYS, columns="seed", values=["diff", "p_boot", "p_holm"])
    tests = pd.DataFrame(index=tw.index)
    for s in seeds:
        tests[f"diff_s{s}"] = tw[("diff", s)]
    for s in seeds:
        tests[f"p_boot_s{s}"] = tw[("p_boot", s)]
    for s in seeds:
        tests[f"p_holm_s{s}"] = tw[("p_holm", s)]
    tests["diff_range"] = tw["diff"].max(axis=1) - tw["diff"].min(axis=1)
    sig = tw["p_holm"] < 0.05
    tests["n_seeds_sig_holm"] = sig.sum(axis=1)
    tests["sig_holm_changes"] = sig.any(axis=1) & ~sig.all(axis=1)
    raw = tw["p_boot"] < 0.05
    tests["n_seeds_sig_boot"] = raw.sum(axis=1)
    tests["sign_changes"] = (np.sign(tw["diff"]).nunique(axis=1) > 1)
    tests = tests.reset_index()
    dup = tl[tl["seed"] == 42].set_index(TEST_KEYS)["duplicate"]
    tests["duplicate"] = tests.set_index(TEST_KEYS).index.map(dup).astype(bool)
    tests.to_csv(dest / "tests.csv", index=False, float_format="%.6g")

    # spread against the size of the tested differences (baseline, distinct tests)
    b = tests[(tests["missing_version"] == "baseline") & ~tests["duplicate"]]
    spread = b.groupby(["group", "returns"]).agg(
        tests=("diff_s42", "size"), median_abs_diff_s42=("diff_s42", lambda x: x.abs().median()),
        median_seed_range=("diff_range", "median"), max_seed_range=("diff_range", "max"),
        sig_holm_s42=("p_holm_s42", lambda x: int((x < 0.05).sum())),
        sig_holm_all_seeds=("n_seeds_sig_holm", lambda x: int((x == len(seeds)).sum())),
        sig_holm_changes=("sig_holm_changes", "sum"), sign_changes=("sign_changes", "sum")).reset_index()
    spread.to_csv(dest / "spread_vs_tests.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 250)
    print("\nPer setup, range across seeds (max - min):")
    print(out[KEYS + [f"{m}_range" for m in measures]].round(4).to_string(index=False))
    print("\nTested differences (baseline, distinct tests):")
    print(spread.round(3).to_string(index=False))
    flips = tests[tests["sig_holm_changes"] | (tests["n_seeds_sig_holm"] > 0)]
    print("\nTests significant (Holm 5%) under at least one seed:")
    print(flips[TEST_KEYS + [c for c in tests.columns if c.startswith(("diff_s", "p_holm_s"))] + ["n_seeds_sig_holm"]]
          .round(3).to_string(index=False))
    print(f"\nSaved {dest}/setups.csv, tests.csv, spread_vs_tests.csv and seed copies")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--model", default="lgbm", help="lgbm or a neural network size (nn1, nn2, nn3)")
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--panel", default=str(ROOT / "data" / "panel.parquet"))
    f.add_argument("--clean", default=str(ROOT / "data" / "clean.parquet"))
    f.add_argument("--results", default=str(ROOT / "results"))
    f.add_argument("--test-start", type=int, default=1990)
    f.add_argument("--test-end", type=int, default=2025)
    f.add_argument("--refit", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--model", default="lgbm")
    c.add_argument("--seeds", type=int, nargs="+", required=True)
    c.add_argument("--results", default=str(ROOT / "results"))
    c.add_argument("--panel", default=str(ROOT / "data" / "panel.parquet"), help="targets for the cross-sectional R^2")
    h = sub.add_parser("halves")
    h.add_argument("--model", required=True, help="a neural network size (nn1, nn2, nn3)")
    h.add_argument("--panel", default=str(ROOT / "data" / "panel.parquet"))
    h.add_argument("--clean", default=str(ROOT / "data" / "clean.parquet"))
    h.add_argument("--results", default=str(ROOT / "results"))
    h.add_argument("--test-start", type=int, default=1990)
    h.add_argument("--test-end", type=int, default=2025)
    h.add_argument("--refit", action="store_true")
    ch = sub.add_parser("compare-halves")
    ch.add_argument("--model", required=True)
    ch.add_argument("--results", default=str(ROOT / "results"))
    ch.add_argument("--panel", default=str(ROOT / "data" / "panel.parquet"), help="targets for the cross-sectional R^2")
    args = parser.parse_args()
    {"fit": fit, "compare": compare, "halves": halves, "compare-halves": compare_halves}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
