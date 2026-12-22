"""Step 13: strategy tables, one per model (thesis tables and a workbook for the supervisor).

Usage:
    python src/13_strategy_tables.py [--models enet lgbm nn2 nn1 nn3] [--results results] [--ff-dir data/ff]

Reads only saved outputs: the monthly gross and net long-short returns of every setup (06_evaluate.py,
<results>/portfolios/<model>_<setup>_net.parquet), 06_<model>_summary.csv (turnover, break-even, checks),
06_<model>_alphas.csv (checks) and 05_<model>_summary.csv (the two R^2s). One row per strategy (24: window x frequency x validation share), every setup reported
equally, nothing ranked. 15y-once and expanding-once are the same December 1989 fit (same_fit, a dagger in LaTeX).

Main table, gross and net (net = after half-spread costs from bidaskhl_21d, an upper bound on costs):
  mean_ann     annualised mean return = monthly mean x 12
  vol_ann      annualised volatility = monthly standard deviation (ddof 1) x sqrt(12)
  sharpe       mean_ann / vol_ann (= 06's Sharpe ratio)
  gross alpha  Fama-French 5 + momentum alpha x 12, with its Newey-West t (6 lags) and two-sided normal p (as 06)
  breakeven_k  the multiple of the estimated costs at which the net Sharpe ratio is zero (06: gross mean / mean cost;
               above 1: still profitable at the upper-bound costs; empty if the gross mean is not positive)
  turnover     the average monthly turnover of the long-short portfolio, buys + sells on both sides (sum |trade| of the
               long and the short side; 04_portfolios.py), months after the first
  r2_cs        the cross-sectional out-of-sample R^2 (main R^2; 05_train.r2_cs: target and prediction demeaned within
               each month), over the setup's test months (05_<model>_summary.csv)
  r2_gkx       the conventional out-of-sample R^2 of Gu, Kelly & Xiu (2020), 1 - sum (y - f)^2 / sum y^2 with no
               demeaning (05's oos_r2), a complementary measure shown next to r2_cs (added 2026-12-22)
Appendix table, net alpha (decided 2026-12-19): the FF5 + momentum factors are gross of trading costs, so a net alpha
compares a cost-paying strategy with costless factors and is biased downward (net alpha = gross alpha minus the alpha
of the cost series, about the mean cost); net performance is judged by the net Sharpe ratio and the break-even cost.
The appendix lists net mean, mean cost (x 12), net Sharpe ratio and the net alpha with its t and p.

Outputs, in <results>/tables/:
  13_<model>_strategies.csv    the main table (main: enet, lgbm and the main NN size, 06_evaluate.main_nn; appendix: the
                               other NN sizes; column `table`)
  13_<model>_strategies.tex    booktabs version for the thesis (percentages; needs \\usepackage{booktabs})
  13_<model>_net_alpha.csv     the net-alpha appendix table, and its booktabs version 13_<model>_net_alpha.tex
  13_strategies.xlsx           one sheet per model (main models first, then the appendix NN sizes), a net-alpha appendix
                               sheet with every model, and a Notes sheet
"""

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = ["5y", "10y", "15y", "expanding"]
FREQS = ["once", "yearly"]
SHARES = [0.25, 0.30, 0.35]
REFERENCE = ("expanding", "yearly", 0.30)
KINDS = ("gross", "net")
MODEL_LABEL = {"enet": "Elastic net", "lgbm": "LightGBM", "nn1": "Neural network NN1 (32)",
               "nn2": "Neural network NN2 (32-16)", "nn3": "Neural network NN3 (32-16-8)"}
SHEET = {"enet": "Elastic net", "lgbm": "LightGBM", "nn1": "NN1", "nn2": "NN2", "nn3": "NN3"}
COST_NOTE = ("Net returns are after half-spread costs from bidaskhl_21d (Corwin-Schultz high-low), which overstates "
             "large stocks' spreads: an upper bound on costs.")
ALPHA_NOTE = ("The Fama-French five factors and momentum are gross of trading costs, so a net alpha compares a "
              "cost-paying strategy with costless factors and is biased downward (it is about the gross alpha minus "
              "the mean cost). Net performance is judged by the net Sharpe ratio and the break-even cost; net alphas "
              "are in the appendix.")
MAIN_COLS = ["model", "table", "window", "freq", "val_share", "months", "first_ret_month", "last_ret_month",
             "gross_mean_ann", "gross_vol_ann", "gross_sharpe", "gross_alpha_ann", "gross_alpha_t", "gross_alpha_p",
             "net_mean_ann", "net_vol_ann", "net_sharpe", "breakeven_k", "turnover", "r2_cs", "r2_gkx", "same_fit", "note"]
NET_ALPHA_COLS = ["model", "table", "window", "freq", "val_share", "months", "net_mean_ann", "cost_ann", "net_sharpe",
                  "net_alpha_ann", "net_alpha_t", "net_alpha_p", "gross_alpha_ann", "same_fit", "note"]


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def build(model, res, ev, ff_dir, role):
    """Every column of both tables (main and net-alpha appendix), one row per strategy."""
    s06 = pd.read_csv(res / "tables" / f"06_{model}_summary.csv")
    a06 = pd.read_csv(res / "tables" / f"06_{model}_alphas.csv")
    s05 = pd.read_csv(res / "tables" / f"05_{model}_summary.csv")
    for d in (s06, a06, s05):
        d["val_share"] = d["val_share"].round(2)
    rows, ff, series = [], None, {}
    for w in WINDOWS:
        for f in FREQS:
            for v in SHARES:
                d = pd.read_parquet(res / "portfolios" / f"{ev.stem(model, w, f, v)}_net.parquet")
                series[(w, f, v)] = d
                if ff is None:
                    ff = ev.load_factors(Path(ff_dir), d.index)
                ref = s06[(s06["window"] == w) & (s06["freq"] == f) & (s06["val_share"] == v)]
                check(len(ref) == 1, f"{model} {w} {f} {v}: not in 06's summary")
                ref = ref.iloc[0]
                row = {"model": model, "table": role, "window": w, "freq": f, "val_share": v, "months": len(d),
                       "first_ret_month": f"{d.index.min():%Y-%m}", "last_ret_month": f"{d.index.max():%Y-%m}"}
                for k in KINDS:
                    x = d[k]
                    a = ev.alpha_reg(x, ff)
                    row.update({f"{k}_mean_ann": 12 * x.mean(), f"{k}_vol_ann": x.std(ddof=1) * np.sqrt(12),
                                f"{k}_sharpe": ev.sharpe(x), f"{k}_alpha_ann": a["alpha_ann"],
                                f"{k}_alpha_t": a["alpha_t"], f"{k}_alpha_p": float(2 * norm.sf(abs(a["alpha_t"])))})
                    check(abs(row[f"{k}_sharpe"] - ref[f"{k}_sharpe"]) < 1e-5 * max(1, abs(ref[f"{k}_sharpe"])),
                          f"{model} {w} {f} {v}: {k} Sharpe differs from 06")
                    # 06's tables hold 6 significant digits
                    check(abs(row[f"{k}_mean_ann"] / 12 - ref[f"{k}_mean"]) <= 1e-5 * abs(ref[f"{k}_mean"]) + 1e-12,
                          f"{model} {w} {f} {v}: {k} mean differs from 06")
                    ra = a06[(a06["window"] == w) & (a06["freq"] == f) & (a06["val_share"] == v) & (a06["returns"] == k)].iloc[0]
                    check(abs(a["alpha_t"] - ra["alpha_t"]) < 1e-5 * max(1, abs(ra["alpha_t"]))
                          and abs(a["alpha_ann"] - ra["alpha_ann"]) <= 1e-5 * abs(ra["alpha_ann"]) + 1e-12,
                          f"{model} {w} {f} {v}: {k} alpha differs from 06")
                    check(abs(row[f"{k}_sharpe"] - row[f"{k}_mean_ann"] / row[f"{k}_vol_ann"]) < 1e-12, "Sharpe identity")
                row["cost_ann"] = 12 * d["cost_total"].mean()
                check(abs(row["gross_mean_ann"] - row["net_mean_ann"] - row["cost_ann"]) < 1e-12, "net = gross - cost")
                row["breakeven_k"] = ref["breakeven_k"]
                if row["gross_mean_ann"] > 0:
                    check(abs(row["breakeven_k"] - row["gross_mean_ann"] / row["cost_ann"]) <= 1e-5 * row["breakeven_k"],
                          f"{model} {w} {f} {v}: break-even differs from 06")
                row["turnover"] = ref["turnover"]
                r5 = s05[(s05["window"] == w) & (s05["freq"] == f) & (s05["val_share"] == v)]
                check(len(r5) == 1, f"{model} {w} {f} {v}: not exactly one row in 05's summary")
                check(f"{r5['first_ret_month'].iloc[0]}"[:7] == row["first_ret_month"]
                      and f"{r5['last_ret_month'].iloc[0]}"[:7] == row["last_ret_month"],
                      f"{model} {w} {f} {v}: 05's R^2 covers other months than the strategy")
                row["r2_cs"], row["r2_gkx"] = float(r5["r2_cs"].iloc[0]), float(r5["oos_r2"].iloc[0])
                rows.append(row)
    t = pd.DataFrame(rows)
    same = (t["freq"] == "once") & t["window"].isin(["15y", "expanding"])
    for v in SHARES:  # confirm the same fit from the returns themselves
        a, b = series[("15y", "once", v)], series[("expanding", "once", v)]
        check(a["gross"].equals(b["gross"]) and a["net"].equals(b["net"]), f"{model} {v}: 15y-once != expanding-once")
    t["same_fit"] = same
    t["note"] = np.where(same, "15y-once = expanding-once (same Dec 1989 fit)", "")
    ref_mask = (t["window"] == REFERENCE[0]) & (t["freq"] == REFERENCE[1]) & np.isclose(t["val_share"], REFERENCE[2])
    t.loc[ref_mask, "note"] = "reference setup (main design)"
    return t


def fmt(x, nd=2, pct=False, p=False):
    """A LaTeX cell: math minus sign; p-values below 0.001 as <0.001."""
    if pd.isna(x):
        return ""
    if p and x < 0.001:
        return "$<$0.001"
    s = f"{100 * x:.{nd}f}" if pct else f"{x:.{nd}f}"
    if s.startswith("-") and s.strip("-0.") == "":  # rounds to zero
        s = s[1:]
    return "$-$" + s[1:] if s.startswith("-") else s


def _rows(t, cells_of):
    lines, prev = [], None
    for r in t.itertuples():
        if prev is not None and r.window != prev:
            lines.append(r"\addlinespace")
        prev = r.window
        win = r.window + (r"\textsuperscript{\dag}" if r.same_fit else "")
        ref = r"\textsuperscript{*}" if r.note.startswith("reference") else ""
        lines.append(" & ".join([win, r.freq + ref, f"{round(r.val_share * 100)}\\%"] + cells_of(r)) + r" \\")
    return lines


MARKS = (r"\textsuperscript{\dag}15y-once and expanding-once are the same December 1989 fit. "
         r"\textsuperscript{*}Reference setup (expanding, yearly, 30\%). Net returns are after half-spread costs from "
         r"the Corwin--Schultz high-low estimator, an upper bound on costs.")
LATEX_ALPHA_NOTE = (r"The Fama--French factors and momentum are gross of trading costs, so a net alpha compares a "
                    r"cost-paying strategy with costless factors and is biased downward; net performance is judged by "
                    r"the net Sharpe ratio and the break-even cost.")


def latex(t, model, role):
    """Main booktabs table: gross mean, volatility, Sharpe ratio and alpha (t, p); net mean, volatility, Sharpe ratio
    and break-even cost multiple; turnover; the cross-sectional and the conventional (GKX) R^2."""
    span = f"{t['first_ret_month'].min()[:4]}--{t['last_ret_month'].max()[:4]}"
    cap = f"{MODEL_LABEL[model]}: long-short decile strategies, return months {span}{' (appendix)' if role == 'appendix' else ''}"
    lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             rf"\caption{{{cap}}}", rf"\label{{tab:strategies_{model}}}",
             r"\begin{tabular}{lllrrrrrrrrrrrrr}", r"\toprule",
             r" & & & \multicolumn{6}{c}{Gross} & \multicolumn{4}{c}{Net} & & \multicolumn{2}{c}{$R^2$} \\",
             r"\cmidrule(lr){4-9}\cmidrule(lr){10-13}\cmidrule(lr){15-16}",
             r"Window & Freq. & Val. & Mean & Vol. & SR & $\alpha$ & $t(\alpha)$ & $p$ & Mean & Vol. & SR & BE & "
             r"Turn. & CS & GKX \\",
             r"\midrule"]
    lines += _rows(t, lambda r: [fmt(r.gross_mean_ann, 2, True), fmt(r.gross_vol_ann, 2, True), fmt(r.gross_sharpe, 2),
                                 fmt(r.gross_alpha_ann, 2, True), fmt(r.gross_alpha_t, 2), fmt(r.gross_alpha_p, 3, p=True),
                                 fmt(r.net_mean_ann, 2, True), fmt(r.net_vol_ann, 2, True), fmt(r.net_sharpe, 2),
                                 fmt(r.breakeven_k, 2), fmt(r.turnover, 0, True), fmt(r.r2_cs, 2, True),
                                 fmt(r.r2_gkx, 2, True)])
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize Mean, Vol.\ and $\alpha$ in \% per year (monthly mean "
              r"$\times 12$, monthly s.d.\ $\times\sqrt{12}$); SR: annualised Sharpe ratio; $\alpha$: gross alpha on the "
              r"Fama--French five factors plus momentum, Newey--West $t$ (6 lags) and two-sided $p$; BE: break-even "
              r"cost, the multiple of the estimated costs at which the net Sharpe ratio is zero; Turn.: average monthly "
              r"turnover, buys plus sells on both sides, in \%; $R^2$ in \% (monthly, over the test months): CS, the "
              r"cross-sectional out-of-sample $R^2$ (main; target and prediction demeaned within each month), and GKX, "
              r"the conventional out-of-sample $R^2$ of Gu, Kelly and Xiu (2020), $1-\sum(y-\hat y)^2/\sum y^2$ without "
              r"demeaning (complementary). " + MARKS + " " + LATEX_ALPHA_NOTE
              + r" Net alphas: Table~\ref{tab:net_alpha_" + model + r"}.}",
              r"\end{table}"]
    return "\n".join(lines) + "\n"


def latex_net_alpha(t, model):
    """Appendix booktabs table: net mean, cost, net Sharpe ratio and the net alpha with t and p."""
    span = f"{t['first_ret_month'].min()[:4]}--{t['last_ret_month'].max()[:4]}"
    lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
             rf"\caption{{{MODEL_LABEL[model]}: net alphas of the long-short decile strategies, return months {span} "
             r"(appendix)}", rf"\label{{tab:net_alpha_{model}}}",
             r"\begin{tabular}{lllrrrrrr}", r"\toprule",
             r"Window & Freq. & Val. & Net mean & Cost & Net SR & Net $\alpha$ & $t(\alpha)$ & $p$ \\", r"\midrule"]
    lines += _rows(t, lambda r: [fmt(r.net_mean_ann, 2, True), fmt(r.cost_ann, 2, True), fmt(r.net_sharpe, 2),
                                 fmt(r.net_alpha_ann, 2, True), fmt(r.net_alpha_t, 2), fmt(r.net_alpha_p, 3, p=True)])
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize Net mean, Cost (mean trading cost) and net $\alpha$ in "
              r"\% per year (monthly $\times 12$); Net SR: annualised net Sharpe ratio; net $\alpha$: alpha of the net "
              r"returns on the Fama--French five factors plus momentum, Newey--West $t$ (6 lags) and two-sided $p$. "
              + LATEX_ALPHA_NOTE + " " + MARKS + "}",
              r"\end{table}"]
    return "\n".join(lines) + "\n"


COLUMNS = [("window", "Window"), ("freq", "Frequency"), ("val_share", "Validation share"),
           ("gross_mean_ann", "Gross mean (ann.)"), ("gross_vol_ann", "Gross vol. (ann.)"),
           ("gross_sharpe", "Gross Sharpe"), ("gross_alpha_ann", "Gross alpha (ann.)"),
           ("gross_alpha_t", "Gross alpha t (NW 6)"), ("gross_alpha_p", "Gross alpha p"),
           ("net_mean_ann", "Net mean (ann.)"), ("net_vol_ann", "Net vol. (ann.)"), ("net_sharpe", "Net Sharpe"),
           ("breakeven_k", "Break-even cost multiple"), ("turnover", "Turnover (monthly)"),
           ("r2_cs", "R2 cross-sectional (main)"), ("r2_gkx", "R2 conventional (GKX)"), ("note", "Note")]
NET_COLUMNS = [("model_label", "Model"), ("window", "Window"), ("freq", "Frequency"), ("val_share", "Validation share"),
               ("net_mean_ann", "Net mean (ann.)"), ("cost_ann", "Mean cost (ann.)"), ("net_sharpe", "Net Sharpe"),
               ("net_alpha_ann", "Net alpha (ann.)"), ("net_alpha_t", "Net alpha t (NW 6)"),
               ("net_alpha_p", "Net alpha p"), ("gross_alpha_ann", "Gross alpha (ann.)"), ("note", "Note")]
PCT = {"val_share", "gross_mean_ann", "gross_vol_ann", "gross_alpha_ann", "net_mean_ann", "net_vol_ann",
       "net_alpha_ann", "cost_ann", "turnover", "r2_cs", "r2_gkx"}
TEXT = {"window", "freq", "note", "model_label"}


def _sheet(xw, name, out, cols, title):
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    out.to_excel(xw, sheet_name=name, index=False, startrow=2)
    ws = xw.sheets[name]
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=12)
    for j, (c, _) in enumerate(cols, start=1):
        letter = get_column_letter(j)
        ws.column_dimensions[letter].width = (34 if c == "note" else 28 if c == "model_label"
                                              else 11 if c in ("window", "freq") else 13)
        ws.cell(row=3, column=j).alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(row=3, column=j).font = Font(bold=True)
        fmt_ = "0.0%" if c == "val_share" else "0.00%" if c in PCT else "0.000" if c.endswith("_p") else "0.00"
        if c not in TEXT:
            for i in range(4, 4 + len(out)):
                ws.cell(row=i, column=j).number_format = fmt_
    ws.row_dimensions[3].height = 32
    return ws


def workbook(tables, path, main_nn):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for model, (t, role) in tables.items():
            name = SHEET[model] + (" (appendix)" if role == "appendix" else "")
            title = (f"{MODEL_LABEL[model]}: long-short decile strategies, return months {t['first_ret_month'].min()} "
                     f"to {t['last_ret_month'].max()} ({int(t['months'].max())} months)"
                     + (" (appendix)" if role == "appendix" else ""))
            ws = _sheet(xw, name, t[[c for c, _ in COLUMNS]].rename(columns=dict(COLUMNS)), COLUMNS, title)
            ws.freeze_panes = "D4"
        net = pd.concat([t.assign(model_label=MODEL_LABEL[m] + (" (appendix)" if role == "appendix" else ""))
                         for m, (t, role) in tables.items()], ignore_index=True)
        ws = _sheet(xw, "Net alphas (appendix)", net[[c for c, _ in NET_COLUMNS]].rename(columns=dict(NET_COLUMNS)),
                    NET_COLUMNS, "Net alphas, every model (appendix): " + ALPHA_NOTE)
        ws.freeze_panes = "E4"
        notes = [
            "Strategy tables: one row per strategy (window x training frequency x validation share), 24 per model.",
            "Every strategy is reported equally; nothing is ranked and no best setup is picked.",
            "Return months: see each sheet's title (main run: January 1990 to December 2025, 432 months). Each month: "
            "long the top 10% of predicted returns, short the bottom 10% (capped value weights).",
            "Mean (ann.) = monthly mean x 12; Vol. (ann.) = monthly standard deviation x sqrt(12); Sharpe = mean / vol.",
            "Gross alpha: Fama-French five factors (2x3) plus momentum, Kenneth French's data library; alpha x 12, "
            "Newey-West t-statistic (6 lags), two-sided p-value (normal).",
            ALPHA_NOTE,
            "Break-even cost multiple: the multiple of the estimated trading costs at which the net Sharpe ratio is zero "
            "(gross mean / mean cost); above 1, the strategy is still profitable at the upper-bound costs; empty if the "
            "gross mean is not positive.",
            "Turnover: average monthly turnover, buys plus sells on both the long and the short side.",
            "R2 cross-sectional (main R2): 1 - sum (d - p)^2 / sum d^2, with the return d and the prediction p both "
            "demeaned within each month, pooled over the test months. R2 conventional (GKX, complementary): Gu, Kelly & "
            "Xiu's (2020) out-of-sample R2, 1 - sum (y - f)^2 / sum y^2 with no demeaning; it also rewards the average "
            "level of the predictions. Both monthly, from 05_<model>_summary.csv.",
            COST_NOTE,
            "15y-once and expanding-once are the same December 1989 fit (identical returns), marked in the Note column.",
            "Reference setup (fixed in advance as the main design): expanding window, retrained yearly, 30% validation.",
            f"Main tables: elastic net, LightGBM and the main neural network ({SHEET[main_nn]}, chosen by the "
            "pre-committed rule: highest December 1989 validation R2 of the reference setup's ensemble); the other "
            "sizes are appendix tables.",
            "Neural networks: each prediction is the average of a 10-member ensemble (seeds 42-51, pre-committed "
            "2026-12-19); every member trains for a fixed number of optimiser steps (pre-committed 2026-12-18).",
        ]
        pd.DataFrame({"Notes": notes}).to_excel(xw, sheet_name="Notes", index=False)
        xw.sheets["Notes"].column_dimensions["A"].width = 130


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=None, help="default: enet, lgbm, the main NN, the other NN sizes")
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--ff-dir", default=str(ROOT / "data" / "ff"))
    args = parser.parse_args()
    t0 = time.time()
    ev = load_src("06_evaluate")
    res = Path(args.results)
    main_nn = ev.main_nn(res, verbose=True)
    if args.models is None:
        args.models = ["enet", "lgbm", main_nn] + [s for s in ev.NN_SIZES if s != main_nn]
    pd.set_option("display.width", 250)
    for model in args.models:
        role = "main" if model in ("enet", "lgbm", main_nn) else "appendix"
        t = build(model, res, ev, args.ff_dir, role)
        t[MAIN_COLS].to_csv(res / "tables" / f"13_{model}_strategies.csv", index=False, float_format="%.6g")
        t[NET_ALPHA_COLS].assign(table="appendix").to_csv(res / "tables" / f"13_{model}_net_alpha.csv", index=False,
                                                          float_format="%.6g")
        (res / "tables" / f"13_{model}_strategies.tex").write_text(latex(t, model, role))
        (res / "tables" / f"13_{model}_net_alpha.tex").write_text(latex_net_alpha(t, model))
        print(f"\n{MODEL_LABEL[model]} ({role})")
        show = t[["window", "freq", "val_share", "gross_mean_ann", "gross_vol_ann", "gross_sharpe", "gross_alpha_ann",
                  "gross_alpha_t", "net_mean_ann", "net_sharpe", "breakeven_k", "turnover", "net_alpha_ann", "net_alpha_t"]]
        print(show.round(3).to_string(index=False))
    # the workbook holds every model with saved tables (a partial run keeps the other models' sheets)
    order = ["enet", "lgbm", main_nn] + [s for s in ev.NN_SIZES if s != main_nn]
    book = {}
    for model in order:
        f, g = res / "tables" / f"13_{model}_strategies.csv", res / "tables" / f"13_{model}_net_alpha.csv"
        if f.exists() and g.exists():
            t = pd.read_csv(f, keep_default_na=False, na_values=[""])
            n = pd.read_csv(g, keep_default_na=False, na_values=[""])
            keys = ["window", "freq", "val_share"]
            t = t.merge(n[keys + ["cost_ann", "net_alpha_ann", "net_alpha_t", "net_alpha_p"]], on=keys, validate="1:1")
            t["same_fit"] = t["same_fit"].astype(str).eq("True")
            book[model] = (t, "main" if model in ("enet", "lgbm", main_nn) else "appendix")
    workbook(book, res / "tables" / "13_strategies.xlsx", main_nn)
    print(f"\nSaved {res}/tables/13_<model>_{{strategies,net_alpha}}.{{csv,tex}} and 13_strategies.xlsx; "
          f"done in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
