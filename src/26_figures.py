"""Step 26 (robustness, added after the main results; pre-committed in CLAUDE.md, 2026-12-29): the thesis figures.

Usage:
    python src/26_figures.py [--results results]

Reads saved outputs only (06's monthly returns, 04's holdings, 06's summary tables); nothing is refit. Models: elastic net, LightGBM and
the main NN size (06_evaluate.main_nn). Each figure is written as PDF and PNG with its data as CSV to <results>/tables/figures/.
Series are told apart by line style, marker and grey level only, so the figures read the same in black and white.

    26_cumulative_returns    growth of 1 = prod(1 + monthly long-short return) from the month before the first return month, without the
                             risk-free rate, log scale; gross and net panels; reference setup (expanding, yearly, 30%)
    26_sharpe_by_window      gross and net Sharpe ratio by window, retrained yearly against trained once, one panel per model, at the 30%
                             share (the CSV has all three shares, column plotted). 15y-once and expanding-once are the same fit
    26_net_sharpe_by_cost    net Sharpe ratio at a fixed one-way cost of 0-60 bp per unit traded (steps of 1 bp), reference setup, with
                             10_fixed_costs.py's trades (closures by delisting cost nothing, the first month pays for the initial purchase)
Net in the first two figures = after bidaskhl_21d half-spreads, an upper bound on costs.
"""

import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"enet": "Elastic net", "lgbm": "LightGBM", "nn1": "Neural network (NN1)", "nn2": "Neural network (NN2)",
         "nn3": "Neural network (NN3)"}
STYLE = {"enet": dict(color="0.55", ls="-", lw=1.8, marker="s"), "lgbm": dict(color="0", ls="-", lw=1.4, marker="o"),
         "nn": dict(color="0.25", ls=(0, (4, 2)), lw=1.4, marker="^")}
MAX_BP = 60
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "0.88", "grid.linewidth": 0.6, "legend.frameon": False, "legend.handlelength": 3.2,
                     "pdf.fonttype": 42, "savefig.dpi": 300})


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def style(m):
    return STYLE["nn" if m.startswith("nn") else m]


def save(fig, data, out, name):
    data.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf, .png, .csv ({len(data):,} rows)")


def cumulative(ev, res, models, out):
    rows = []
    for m in models:
        d = pd.read_parquet(res / "portfolios" / f"{ev.stem(m, *ev.REFERENCE)}_net.parquet")[["gross", "net"]]
        start = pd.DataFrame({"gross": [0.0], "net": [0.0]}, index=[d.index[0] - pd.offsets.MonthEnd(1)])
        x = pd.concat([start, d])
        c = (1 + x).cumprod()
        check((c > 0).all().all(), f"{m}: a cumulative return hits zero")
        rows.append(pd.DataFrame({"month": x.index, "model": m, "gross_return": x["gross"].to_numpy(), "net_return": x["net"].to_numpy(),
                                  "cum_gross": c["gross"].to_numpy(), "cum_net": c["net"].to_numpy()}))
    data = pd.concat(rows, ignore_index=True)
    data.loc[data.groupby("model").head(1).index, ["gross_return", "net_return"]] = np.nan  # the starting point is not a return month
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, k, title in zip(axes, ("gross", "net"), ("Gross of trading costs", "Net of trading costs (half-spreads)")):
        for i, m in enumerate(models):
            d, st = data[data["model"] == m], style(m)
            ax.plot(d["month"], d[f"cum_{k}"], color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=4,
                    markevery=(12 * i + 6, max(len(d) // 8, 1)), mfc="white", mec=st["color"], label=NAMES[m])
        ax.axhline(1, color="0", lw=0.6)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.margins(x=0.01)
    lo, hi = data[["cum_gross", "cum_net"]].min().min(), data[["cum_gross", "cum_net"]].max().max()
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if lo / 1.6 <= t <= hi * 1.6]
    axes[0].set_yticks(ticks)
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].minorticks_off()
    axes[0].set_ylabel("Value of 1 invested (log scale)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, data.assign(month=data["month"].dt.strftime("%Y-%m")), out, "26_cumulative_returns")
    print(data.groupby("model", sort=False)[["cum_gross", "cum_net"]].last().round(3).to_string())


def by_window(ev, res, models, out):
    data = pd.concat([pd.read_csv(res / "tables" / f"06_{m}_summary.csv").round({"val_share": 2}) for m in models])
    data = data[["model", "window", "freq", "val_share", "gross_sharpe", "net_sharpe"]].reset_index(drop=True)
    check(len(data) == 24 * len(models), "not 24 setups per model")
    data["plotted"] = data["val_share"] == ev.REFERENCE[2]
    fig, axes = plt.subplots(1, len(models), figsize=(7.2, 3.1), sharey=True)
    x = np.arange(len(ev.WINDOW_ORDER))
    for ax, m in zip(axes, models):
        for k, color, mark in (("gross", "0", "o"), ("net", "0.5", "s")):
            for f, ls, face in (("yearly", "-", color), ("once", (0, (4, 2)), "white")):
                d = data[(data["model"] == m) & (data["freq"] == f) & data["plotted"]].set_index("window")
                ax.plot(x, d.loc[ev.WINDOW_ORDER, f"{k}_sharpe"], color=color, ls=ls, lw=1.4, marker=mark, ms=5.5, mfc=face, mec=color,
                        label=f"{k.capitalize()}, {'retrained yearly' if f == 'yearly' else 'trained once'}")
        ax.axhline(0, color="0", lw=0.6)
        ax.set_xticks(x, ["5y", "10y", "15y", "Exp."])
        ax.set_xlim(-0.3, len(x) - 0.7)
        ax.grid(axis="x", visible=False)
        ax.set_title(NAMES[m])
    axes[0].set_ylabel("Annualised Sharpe ratio")
    fig.supxlabel("Training window", fontsize=9, y=0.04)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), fontsize=8.5)
    fig.tight_layout()
    save(fig, data, out, "26_sharpe_by_window")


def by_cost(ev, res, models, out):
    bps = np.arange(0, MAX_BP + 1)
    rows = []
    for m in models:
        name = ev.stem(m, *ev.REFERENCE)
        hold = pd.read_parquet(res / "portfolios" / f"{name}_holdings.parquet")
        hold["eom"] = pd.to_datetime(hold["eom"])
        gross = pd.read_parquet(res / "portfolios" / f"{name}_net.parquet")["gross"]
        unit = pd.Series(np.where(hold["closed_by_delisting"].to_numpy(bool), 0.0, 2.0), index=hold.index)  # as 10_fixed_costs.py
        traded = ev.spread_cost(hold, unit)[0].sum(axis=1)
        traded.index = traded.index + pd.offsets.MonthEnd(1)
        traded = traded.reindex(gross.index)
        check(traded.notna().all(), f"{m}: months without trades")
        rows += [{"model": m, "cost_bp": int(b), "net_sharpe": ev.sharpe(gross - b / 1e4 * traded),
                  "breakeven_bp": gross.mean() / traded.mean() * 1e4} for b in bps]
    data = pd.DataFrame(rows)
    path = res / "tables" / "10_fixed_costs.csv"
    saved = pd.read_csv(path).round({"val_share": 2}).set_index(["model", "window", "freq", "val_share"])
    n = 0
    for m in models:
        if (m, *ev.REFERENCE) in saved.index:
            r, d = saved.loc[(m, *ev.REFERENCE)], data[data["model"] == m].set_index("cost_bp")
            check(all(abs(r[f"net_sharpe_{b}bp"] - d.loc[b, "net_sharpe"]) < 1e-5 for b in (10, 25, 50))
                  and abs(r["fixed_breakeven_bp"] / d["breakeven_bp"].iloc[0] - 1) < 1e-5, f"{m}: differs from 10_fixed_costs.csv")
            n += 1
    print(f"  check: equal to 10_fixed_costs.csv at 10, 25 and 50 bp and at the break-even ({n} models in that table)  ok")
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for i, m in enumerate(models):
        d, st = data[data["model"] == m], style(m)
        ax.plot(d["cost_bp"], d["net_sharpe"], color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=5, mfc="white",
                mec=st["color"], markevery=(2 + 3 * i, 10), label=NAMES[m])
    ax.axhline(0, color="0", lw=0.6)
    ax.set_xlim(0, MAX_BP)
    ax.set_xlabel("One-way trading cost (basis points per unit traded)")
    ax.set_ylabel("Net annualised Sharpe ratio")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, data, out, "26_net_sharpe_by_cost")
    print(data[data["cost_bp"].isin([0, 10, 25, 50, 60])].pivot(index="model", columns="cost_bp", values="net_sharpe").round(3).to_string())
    print(data.groupby("model", sort=False)["breakeven_bp"].first().round(1).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(ROOT / "results"))
    args = parser.parse_args()
    ev = load_src("06_evaluate")
    res = Path(args.results)
    models = ["enet", "lgbm", ev.main_nn(res, verbose=True)]
    out = res / "tables" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    cumulative(ev, res, models, out)
    by_window(ev, res, models, out)
    by_cost(ev, res, models, out)


if __name__ == "__main__":
    main()
