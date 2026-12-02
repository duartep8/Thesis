"""Step 12 (preparation, not part of the reported results): timing of the neural network grid on the full panel.

Usage:
    python src/12_nn_timing.py [--sizes nn1 nn2 nn3] [--panel data/panel.parquet] [--results results]
                               [--no-diagnostics]

Nothing is saved to the predictions, models or portfolios folders; only aggregates are written:
  <results>/tables/12_nn_timing.csv        measurements and the projection for the full 24-setup grid, per size
  <results>/tables/12_nn_tuning_probe.csv  every grid point of the probe tunings (n_epochs, validation R^2, seconds)

Per size (05_train.NeuralNet, the protocol as implemented: seed 42, 8 threads, CPU):
  - tuning at December 1989 (05's tune(), full grid with early stopping) for the 5y and the 15y/expanding windows,
    validation share 30%: wall time, epochs run, chosen settings and validation R^2;
  - refit time per epoch on the training part of the smallest (5y) and the largest (expanding) December 2024 build
    (5 epochs each), and the time to predict the whole panel;
  - projection for the full grid (12 window x share files = 24 setups): 9 distinct tunings (15y and expanding share
    the December 1989 one) + every distinct refit (429 fits; the training rows of each are counted exactly), at
    seconds per row-epoch from the refit measurements. n_epochs is unknown until each setup is tuned, so the
    projection is given at the chosen n_epochs of the two probe tunings (low/mid) and at the 100-epoch cap (high).
Diagnostics (not adopted, for the size/design decision): the 15y/expanding 30% tuning again with (a) the output layer
initialised at zero (the network starts at a constant prediction) and (b) batches of 1,000 rows.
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


def split_masks(data, window, val, b):
    """The same window arithmetic as 05_train.run_setup."""
    m_idx, has_y, first_idx = data["m_idx"], data["has_y"], data["first_idx"]
    lo = first_idx if window == "expanding" else (b + 1 - int(window)) * 12
    hi = b * 12 + 11
    n_val = int(np.floor(val * (hi - lo + 1) + 0.5))
    split = hi - n_val
    tr = has_y & (m_idx >= lo) & (m_idx <= split)
    va = has_y & (m_idx > split) & (m_idx <= hi)
    return (lo, split, hi), tr, va


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="+", default=["nn1", "nn2", "nn3"])
    parser.add_argument("--panel", default=str(ROOT / "data" / "panel.parquet"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--first-build", type=int, default=1989)
    parser.add_argument("--last-build", type=int, default=2024)
    parser.add_argument("--no-diagnostics", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    t = load_src("05_train")
    chars = [l.strip() for l in t.CHARS_153_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
    data, _ = t.load_data(args.panel, chars)
    X, y, y_dm, m_idx = data["X"], data["y"], data["y_dm"], data["m_idx"]
    b0, b1 = args.first_build, args.last_build

    # exact training rows of every distinct fit in the full grid
    fits, tunings = {}, set()
    for window in t.WINDOWS:
        for val in t.VAL_SHARES:
            for b in range(b0, b1 + 1):
                key, tr, _ = split_masks(data, window, val, b)
                fits[key] = int(tr.sum())
                if b == b0:
                    tunings.add(key)
    n_fits, rows_total = len(fits), sum(fits.values())
    print(f"Full grid: {len(tunings)} distinct tunings, {n_fits} distinct fits, {rows_total:,} training rows in all "
          f"(mean {rows_total / n_fits:,.0f} per fit)", flush=True)

    timing, probe = [], []

    def tune(model, window, label):
        key, tr, va = split_masks(data, window, 0.30, b0)
        c = float(y[tr].mean())
        s = time.time()
        settings, rows = model.tune(X[tr], y_dm[tr], X[va], y_dm[va], t.SEED, t.validation_scorer(y[va], m_idx[va], c))
        sec = time.time() - s
        for r in rows:
            probe.append({"size": model.name, "variant": label, "window": t.window_label(window), "val_share": 0.30,
                          "build_year": b0, "train_rows": int(tr.sum()), **r})
        chosen = [r for r in rows if r["chosen"]][0]
        return settings, chosen, sec, int(tr.sum()), sum(r["n_epochs"] + model.PATIENCE * (r["n_epochs"] < model.MAX_EPOCHS)
                                                         for r in rows)

    for size in args.sizes:
        model = t.MODELS[size]()
        res = {}
        for window in ("5", "expanding"):
            settings, chosen, sec, n_tr, epochs_run = tune(model, window, "protocol")
            res[window] = (settings, sec, n_tr, epochs_run)
            timing.append({"size": size, "kind": "tuning Dec 1989", "variant": "protocol", "window": t.window_label(window),
                           "train_rows": n_tr, "epochs_run_all_points": epochs_run, "seconds": sec,
                           "settings": json.dumps(settings, sort_keys=True), "val_r2": chosen["val_r2"],
                           "chosen_at_cap": bool(chosen["at_cap"])})
            print(f"{size} tuning {t.window_label(window)} 30%: {sec:.0f}s, {epochs_run} epochs over the grid, chosen "
                  f"{settings}, val R2 {chosen['val_r2']:.4f}", flush=True)
        # refit time per epoch, small and large build
        per_row_epoch = []
        for window in ("5", "expanding"):
            key, tr, _ = split_masks(data, window, 0.30, b1)
            s = time.time()
            fitted = model.fit(X[tr], y_dm[tr], {"learning_rate": 0.001, "l1": 1e-4, "n_epochs": 5}, t.SEED)
            sec = time.time() - s
            per_row_epoch.append(sec / (5 * tr.sum()))
            timing.append({"size": size, "kind": "refit, 5 epochs", "variant": "protocol", "window": t.window_label(window),
                           "build_year": b1, "train_rows": int(tr.sum()), "seconds": sec,
                           "seconds_per_epoch": sec / 5, "microseconds_per_row_epoch": sec / (5 * tr.sum()) * 1e6})
        s = time.time()
        model.predict(fitted, X)
        pred_sec = time.time() - s
        timing.append({"size": size, "kind": "predict whole panel", "variant": "protocol", "train_rows": len(X),
                       "seconds": pred_sec})
        # projection
        cost = max(per_row_epoch)  # conservative: the larger of the two per-row-epoch costs
        tune_sec = res["5"][1] * 3 + res["expanding"][1] * 3 + (res["5"][1] + res["expanding"][1]) / 2 * 3  # 5y, 15y/exp, 10y ~ midpoint
        for label, epochs in (("n_epochs as chosen in the 5y probe", res["5"][0]["n_epochs"]),
                              ("n_epochs as chosen in the expanding probe", res["expanding"][0]["n_epochs"]),
                              ("n_epochs at the cap (100)", model.MAX_EPOCHS)):
            refit_sec = rows_total * epochs * cost + n_fits * pred_sec
            timing.append({"size": size, "kind": "projection, full 24-setup grid", "variant": label, "epochs_per_fit": epochs,
                           "tuning_seconds": tune_sec, "refit_seconds": refit_sec, "seconds": tune_sec + refit_sec,
                           "hours": (tune_sec + refit_sec) / 3600, "fits": n_fits, "train_rows_all_fits": rows_total})
            print(f"{size} projection ({label}: {epochs} epochs): {(tune_sec + refit_sec) / 3600:.2f} h "
                  f"(tuning {tune_sec / 60:.0f} min, refits and predictions {refit_sec / 60:.0f} min)", flush=True)

        if not args.no_diagnostics:
            class ZeroOutput(type(model)):
                def _network(self, torch, n_inputs, seed):
                    net = super()._network(torch, n_inputs, seed)
                    torch.nn.init.zeros_(net[-1].weight)
                    torch.nn.init.zeros_(net[-1].bias)
                    return net

            class SmallBatch(type(model)):
                BATCH_SIZE = 1_000

            for label, cls in (("diagnostic: output layer initialised at zero", ZeroOutput),
                               ("diagnostic: batch 1,000", SmallBatch)):
                variant = cls(size)
                settings, chosen, sec, n_tr, epochs_run = tune(variant, "expanding", label)
                timing.append({"size": size, "kind": "tuning Dec 1989", "variant": label, "window": "15y/expanding",
                               "train_rows": n_tr, "epochs_run_all_points": epochs_run, "seconds": sec,
                               "settings": json.dumps(settings, sort_keys=True), "val_r2": chosen["val_r2"],
                               "chosen_at_cap": bool(chosen["at_cap"])})
                print(f"{size} {label}: {sec:.0f}s, chosen {settings}, val R2 {chosen['val_r2']:.4f}", flush=True)

    tables = Path(args.results) / "tables"
    pd.DataFrame(timing).to_csv(tables / "12_nn_timing.csv", index=False, float_format="%.6g")
    pd.DataFrame(probe).to_csv(tables / "12_nn_tuning_probe.csv", index=False, float_format="%.6g")
    print(f"Saved {tables}/12_nn_timing.csv and 12_nn_tuning_probe.csv; done in {time.time() - t0:,.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
