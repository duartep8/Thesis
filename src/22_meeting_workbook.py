"""Step 22: one Excel workbook for the supervisor meeting of 30 December 2026, from saved results only (nothing refit).

Usage:
    python src/22_meeting_workbook.py [--results results] [--ff-dir data/ff] [--out results/tables/meeting_2026-12-30.xlsx]

Reads 13_<model>_strategies.csv, 13_<model>_net_alpha.csv, 13_strategies.xlsx, 14_/15_<model>_{joint,pairs}.csv, 05/06
summaries, 09_model_comparison.csv, the monthly long-short returns <results>/portfolios/<model>_<setup>_net.parquet
(strategy level, no stocks) and the gkx_* tables (GKX's own numbers: 18_gkx_evaluate.GKX). Models: elastic net, LightGBM
and the main NN size (06_evaluate.main_nn).

Sheets: Summary (reference setup); one strategy sheet per model (columns as 13_strategies.xlsx); one sheet of monthly
returns per model (24 strategies, gross then net; live formulas annualise them and compare them with the strategy sheet);
Joint tests; Pairs - mean returns (14); Pairs - alphas (15); Replication (main version, v2, next to GKX, and the two tie sensitivities);
Notes. 15y-once and expanding-once are the same December 1989 fit: marked with a dagger everywhere.

Every number is reconciled with a second source before it is written (see reconcile()); a mismatch is printed and
listed at the end, not hidden and not fatal, so it can be reported. Exit code 1 if anything did not reconcile.
"""

import argparse
import html
import importlib.util
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as L
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["window", "freq", "val_share"]
SHEET = {"enet": "Elastic net", "lgbm": "LightGBM", "nn1": "NN1", "nn2": "NN2", "nn3": "NN3"}
FAMILY = {"yearly_vs_once": "Yearly vs once", "adjacent_windows": "Adjacent windows", "val_shares": "Validation shares",
          "vs_reference": "Against the reference"}
TOL = 1e-5  # relative; the saved tables hold 6 significant digits
SAME = "† same fit"

# ---------------------------------------------------------------- styles
FONT = "Calibri"
NAVY, GREY, PALE, YELLOW, GREEN = "1F3864", "D9E1F2", "F2F2F2", "FFF2CC", "E2EFDA"
THIN, MED = Side(style="thin", color="BFBFBF"), Side(style="medium", color="7F7F7F")
PCT, NUM, PVAL = '0.00%', '0.00', '[<0.001]"<0.001";0.000'
RET = '0.00%;[Red]-0.00%'


def fill(c):
    return PatternFill("solid", start_color=c, end_color=c)


def load_src(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Checks:
    """Reconciliation results: every comparison is kept, with its largest relative deviation."""

    def __init__(self):
        self.rows = []

    def close(self, name, a, b, tol=TOL, abs_tol=1e-9):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.shape != b.shape:
            return self.true(name, False, f"shapes {a.shape} and {b.shape}")
        both = np.isnan(a) & np.isnan(b)
        dev = np.where(both, 0, np.abs(a - b))
        ok = both | (dev <= tol * np.abs(b) + abs_tol)
        self.rows.append((name, bool(ok.all()), f"{ok.size} values, largest absolute difference {np.nanmax(dev, initial=0):.2g}"
                          + ("" if ok.all() else f"; {int((~ok).sum())} outside the tolerance")))

    def true(self, name, ok, detail=""):
        self.rows.append((name, bool(ok), detail))


# ---------------------------------------------------------------- inputs and reconciliation
def read(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def name_of(w, f, v):
    dag = " †" if f == "once" and w in ("15y", "expanding") else ""
    return f"{w} {f} {round(100 * v)}%{dag}"


def reconcile(models, res, ff_dir, ev, st, mt, ck):
    """Load everything per model and check it against a second source."""
    tab, data = res / "tables", {}
    book13 = load_workbook(tab / "13_strategies.xlsx", data_only=True)
    comp09 = read(tab / "09_model_comparison.csv")
    for m in models:
        s = read(tab / f"13_{m}_strategies.csv")
        na = read(tab / f"13_{m}_net_alpha.csv")
        ck.true(f"{m}: 24 strategies, one row each", len(s) == 24 and not s.duplicated(KEYS).any())
        # 1. the strategy table against a recomputation from the monthly returns (13.build also checks 05 and 06)
        try:
            full = st.build(m, res, ev, ff_dir, "main")
            num = [c for c in st.MAIN_COLS if c in full.select_dtypes("number") and c != "months"]
            ck.close(f"{m}: strategy table = recomputed from the monthly returns, factors and 05/06", s[num], full[num])
            ck.close(f"{m}: net alphas = recomputed", na[["net_alpha_ann", "net_alpha_t"]], full[["net_alpha_ann", "net_alpha_t"]])
        except AssertionError as e:
            ck.true(f"{m}: strategy table recomputed from the monthly returns", False, str(e))
        # 2. against the existing workbook 13_strategies.xlsx
        ws = book13[SHEET[m]]
        old = pd.DataFrame([[c.value for c in r] for r in ws.iter_rows(min_row=4, max_row=27)],
                           columns=[c for c, _ in st.COLUMNS])
        num = [c for c, _ in st.COLUMNS if c not in st.TEXT]
        ck.true(f"{m}: same order as 13_strategies.xlsx", (old[KEYS[:2]].values == s[KEYS[:2]].values).all())
        ck.close(f"{m}: strategy table = 13_strategies.xlsx", s[num], old[num].astype(float))
        # 3. the monthly returns
        ret = mt.load_returns(res, m, ev)
        for k in ("gross", "net"):
            f = ret[k]
            order = [tuple(x) for x in s[KEYS].itertuples(index=False)]
            f = ret[k] = f[order]
            full_months = pd.date_range(f.index[0], f.index[-1], freq="ME")
            ck.true(f"{m} {k}: no month missing or repeated", len(f) == len(full_months) == s["months"].iloc[0]
                    and (f.index == full_months).all(), f"{len(f)} months {f.index[0]:%Y-%m} to {f.index[-1]:%Y-%m}")
            mean, vol = 12 * f.mean().to_numpy(), f.std(ddof=1).to_numpy() * np.sqrt(12)
            ck.close(f"{m} {k}: monthly returns give the mean, volatility and Sharpe ratio of the strategy sheet",
                     np.column_stack([mean, vol, mean / vol]), s[[f"{k}_mean_ann", f"{k}_vol_ann", f"{k}_sharpe"]])
            for v in (0.25, 0.30, 0.35):
                ck.true(f"{m} {k} {v:.0%}: 15y-once and expanding-once returns identical",
                        f[("15y", "once", v)].equals(f[("expanding", "once", v)]))
        # 4. the tests
        ff = ev.load_factors(Path(ff_dir), ret["gross"].index)
        alpha = {"gross": s["gross_alpha_ann"], "net": na["net_alpha_ann"]}
        tests = {}
        for script, val in (("14", "mean"), ("15", "alpha")):
            p, j = read(tab / f"{script}_{m}_pairs.csv"), read(tab / f"{script}_{m}_joint.csv")
            for c in ("identical", "duplicate"):
                p[c] = p[c].astype(str).eq("True")
            tests[val] = (p, j)
            re_t, diff = [], []
            for r in p.itertuples():
                a, b = (r.a_window, r.a_freq, r.a_val), (r.b_window, r.b_freq, r.b_val)
                lev = dict(zip(ret["gross"].columns, s[f"{r.returns}_mean_ann"] if val == "mean" else alpha[r.returns]))
                diff.append(lev[a] - lev[b])
                d = ret[r.returns][a] - ret[r.returns][b]
                if r.identical:
                    re_t.append((np.nan, np.nan, np.nan))
                elif val == "mean":
                    x, t = mt.nw_t(d)
                    re_t.append((12 * x, t, 2 * norm.sf(abs(t))))
                else:
                    x = ev.alpha_reg(d, ff)
                    re_t.append((x["alpha_ann"], x["alpha_t"], 2 * norm.sf(abs(x["alpha_t"]))))
            live = ~p["identical"]
            col = f"{val}_diff_ann"
            ck.close(f"{m}: pairwise {val} differences, t and p = recomputed", p.loc[live, [col, "t_nw", "p"]],
                     np.array(re_t)[live.to_numpy()])
            ck.close(f"{m}: pairwise {val} differences = difference of the two strategies' {val}s", p[col].fillna(0), diff,
                     tol=0, abs_tol=2e-6)
            holm = pd.Series(np.nan, p.index)
            one = p[live & ~p["duplicate"]]
            for _, idx in one.groupby(["family", "returns"]).groups.items():
                holm[idx] = multipletests(p.loc[idx, "p"], method="holm")[1]
            ck.close(f"{m}: Holm p-values ({val}) = recomputed per family", p.loc[one.index, "p_holm"], holm[one.index])
            tw = p[p["duplicate"]]
            twin = [p[(p["family"] == r.family) & (p["returns"] == r.returns) & ~p["duplicate"] & np.isclose(p["p"], r.p)
                      & np.isclose(p["p_holm"], r.p_holm)].shape[0] >= 1 for r in tw.itertuples()]
            ck.true(f"{m}: repeated tests ({val}) share their twin's p-values", all(twin), f"{len(tw)} repeated tests")
            ck.close(f"{m}: joint tests ({val}): chi-square p = from the Wald statistic", j["p_chi2"],
                     chi2.sf(j["wald"], j["df"]), tol=1e-3)
            distinct = ~((s["window"] == "expanding") & (s["freq"] == "once"))
            for r in j.itertuples():
                lv = (s[f"{r.returns}_mean_ann"] if val == "mean" else alpha[r.returns])[distinct]
                ck.close(f"{m}: joint test ({val}, {r.returns}): range and average = the 21 strategies'",
                         [getattr(r, f"{val}_min_ann"), getattr(r, f"{val}_max_ann"), getattr(r, f"{val}_avg_ann")],
                         [lv.min(), lv.max(), lv.mean()], abs_tol=1e-6)  # an average of rounded values
        for r in tests["mean"][1].itertuples():
            f = ret[r.returns]
            ck.close(f"{m}: joint Wald statistic (mean, {r.returns}) = recomputed", r.wald,
                     mt.joint_test(f, mt.canon_map(f), boot=False)["wald"])
        # 5. the reference row against 09
        ref = s[(s["window"] == "expanding") & (s["freq"] == "yearly") & np.isclose(s["val_share"], 0.30)].iloc[0]
        c = comp09[comp09["comparison"].str.startswith("reference setup")]
        for side in ("a", "b"):
            for r in c[c[f"model_{side}"] == m].itertuples():
                ck.close(f"{m}: reference {r.measure} = 09_model_comparison", ref[r.measure], getattr(r, f"value_{side}"))
        data[m] = {"s": s, "ret": ret, "tests": tests, "ref": s.index[s["note"].fillna("").str.startswith("reference")][0]}
    return data


def model_differences(models, data, res, ck):
    """09's comparison of each model pair at the reference setup: {(a, b): {measure: (b - a, Ledoit-Wolf bootstrap p)}}."""
    c = read(res / "tables" / "09_model_comparison.csv")
    c = c[c["comparison"].str.startswith("reference setup")]
    out = {}
    for a, b in ((models[0], models[1]), (models[0], models[2]), (models[1], models[2])):
        for k in ("gross_sharpe", "net_sharpe"):
            r = c[(c["model_a"] == a) & (c["model_b"] == b) & (c["measure"] == k)]
            assert len(r) == 1, (a, b, k)
            r = r.iloc[0]
            va, vb = (data[m]["s"].loc[data[m]["ref"], k] for m in (a, b))
            ck.close(f"{b} - {a}: {k} difference in 09 = difference of the two reference rows", r["b_minus_a"], vb - va, abs_tol=2e-6)
            out.setdefault((a, b), {})[k] = (float(vb - va), float(r["p_boot_lw"]))
    return out


def seed_check(res, ck):
    """Holm p-values of LightGBM's expanding-30% yearly-vs-once Sharpe tests under seeds 42, 43 and 44 (08_seed_check.py)."""
    t = read(res / "tables" / "robustness" / "lgbm_seeds" / "tests.csv")
    main = read(res / "tables" / "06_lgbm_sharpe_tests.csv")
    out = {}
    for k in ("gross", "net"):
        a, b = (d[(d["group"] == "yearly_vs_once") & (d["missing_version"] == "baseline") & (d["returns"] == k)
                  & (d["a_window"] == "expanding") & np.isclose(d["a_val"], 0.30)].iloc[0] for d in (t, main))
        out[k] = [float(a[f"p_holm_s{s}"]) for s in (42, 43, 44)]
        ck.close(f"seed check: seed 42's Holm p ({k}) = 06's", out[k][0], b["p_holm"])
    return out


def replication(res, ge, ck):
    """Rows of the two replication tables, from the unrounded saved tables, checked against the comparison tables."""
    tab = res / "tables"
    hl, r2, dm, skip = (read(tab / f"gkx_{n}.csv") for n in ("hl", "r2", "dm", "hl_skip"))
    comp, ties, dem, monthly = (read(tab / f"gkx_{n}.csv") for n in ("comparison", "fixed_ties", "demeaned", "hl_monthly"))
    mods = ("enet_h", "gbrt_h")
    col = {"H-L Pred (monthly %)": ("pred", 100), "H-L Avg (monthly %)": ("avg", 100), "H-L SD (monthly %)": ("sd", 100),
           "H-L Sharpe (annual)": ("sharpe", 1), "Max drawdown (%)": ("max_drawdown", 100), "Worst month (%)": ("worst_month", 100),
           "Turnover (%)": ("turnover", 100), "Turnover, each side scaled to 0.5 (%)": ("turnover_half", 100),
           "FF5+Mom alpha (monthly %)": ("alpha_m", 100), "FF5+Mom alpha t": ("alpha_t", 1), "FF5+Mom R2 (%)": ("ff_r2", 100),
           "Information ratio": ("info_ratio", 1)}

    def pick(d, **kw):
        for k, v in kw.items():
            d = d[d[k] == v]
        assert len(d) == 1, kw
        return d.iloc[0]

    rows, cmp_ours, cmp_saved, cmp_gkx = [], [], [], []
    size = {"all": "All stocks", "top1000": "Top 1,000 by size", "bottom1000": "Bottom 1,000 by size"}
    for measure, sample, g_e, g_g, source in ge.GKX:
        if measure == "R2oos":
            ours = [100 * pick(r2, model=m, sample=sample)["r2_gkx"] for m in mods]
            group, label = "Pooled out-of-sample R² (GKX definition)", f"{size[sample]} (%)"
        else:
            c, k = col[measure]
            w, univ = ("EW", ">= NYSE p20") if "p20" in sample else (sample, "all")
            ours = [k * pick(hl, model=m, sample=univ, weighting=w)[c] for m in mods]
            group = {"EW": "Equal-weighted long-short, all stocks", "VW": "Value-weighted long-short, all stocks"}[w]
            if univ != "all":
                group = "Equal-weighted long-short, without microcaps (≥ NYSE 20th percentile)"
            label = measure.replace("H-L ", "").replace("Avg", "Average return").replace("Pred", "Predicted return")\
                .replace("SD", "Standard deviation")
        saved = pick(comp, measure=measure, sample=sample)
        cmp_ours += ours
        cmp_saved += [saved["ours_enet_h"], saved["ours_gbrt_h"]]
        cmp_gkx.append([saved["gkx_enet_h"], saved["gkx_gbrt_h"], g_e, g_g])
        if measure == "Turnover (%)":  # twice the comparable figure (gross exposure 2); the scaled row is shown
            continue
        rows.append((group, label, ours[0], g_e, ours[1], g_g, source.replace(" (GKX-comparable scaling)", "")))
    ck.close("replication: gkx_hl/gkx_r2 = gkx_comparison (4 significant digits)", cmp_ours, cmp_saved, tol=5.1e-4)
    g = np.array(cmp_gkx, float)
    ck.close("replication: GKX's numbers in gkx_comparison = 18's list (4 significant digits)", g[:, :2], g[:, 2:], tol=5.1e-4)
    cs = [("Cross-sectional R² (our main R²; not reported by GKX)", f"{size[x]} (%)",
           100 * pick(r2, model="enet_h", sample=x)["r2_cs"], None, 100 * pick(r2, model="gbrt_h", sample=x)["r2_cs"], None, "ours")
          for x in size]
    sk = []
    for univ, w in (("all", "EW"), ("all", "VW"), (">= NYSE p20", "EW"), (">= NYSE p20", "VW")):
        v = [pick(skip, model=m, sample=univ, weighting=w, holding="one-month skip")["sharpe"] for m in mods]
        sk.append(("Sharpe ratio with a one-month skip (bid-ask bounce check; not reported by GKX)",
                   f"{w}, {'all stocks' if univ == 'all' else '≥ NYSE p20'}", v[0], None, v[1], None, "ours, Feb 1987 to Dec 2016"))
    d = pick(dm, sample="all")
    ck.close("replication: Diebold-Mariano, GKX's number", d["gkx"], ge.GKX_DM[0])
    dmr = [("Diebold-Mariano, GBRT+H against ENet+H (positive: GBRT+H better)", "All stocks (test statistic)", None, None,
            d["dm_stat"], ge.GKX_DM[0], ge.GKX_DM[1])]
    vw = [r for r in rows if r[0].startswith("Value")]
    ew = [r for r in rows if r[0].startswith("Equal") and "without" not in r[0]]
    p20 = [r for r in rows if "without" in r[0]]
    rows = [r for r in rows if r[0].startswith("Pooled")] + cs + ew + vw + p20 + sk + dmr
    # monthly series -> Avg and Sharpe
    for m in mods:
        for univ, tag in (("all", "all"), (">= NYSE p20", "nyse_p20")):
            for w in ("EW", "VW"):
                x, h = monthly[f"{m}_{tag}_{w}"], pick(hl, model=m, sample=univ, weighting=w)
                ck.close(f"replication {m} {tag} {w}: saved monthly returns give the average and Sharpe ratio",
                         [x.mean(), x.mean() / x.std(ddof=1) * np.sqrt(12)], [h["avg"], h["sharpe"]], tol=2e-5)
    # the v2 column of the ties table against the main replication
    mp = [("EW H-L mean (monthly %)", "EW", "avg", 100), ("EW H-L SD (monthly %)", "EW", "sd", 100), ("EW H-L Sharpe", "EW", "sharpe", 1),
          ("EW FF5+Mom alpha (monthly %)", "EW", "alpha_m", 100), ("EW FF5+Mom alpha t", "EW", "alpha_t", 1),
          ("EW turnover, 0.5 a side (%)", "EW", "turnover_half", 100)]
    mp += [(a.replace("EW", "VW"), "VW", c, k) for a, _, c, k in mp]
    a = [pick(ties, sample=u, measure=x)["v2"] for u in ("all", ">= NYSE p20") for x, *_ in mp]
    b = [k * pick(hl, model="gbrt_h", sample=u, weighting=w)[c] for u in ("all", ">= NYSE p20") for _, w, c, k in mp]
    ck.close("tie sensitivities: the v2 column = the main replication (portfolios)", a, b)
    ck.close("tie sensitivities: the v2 column = the main replication (R²)",
             [pick(ties, sample="all", measure=x)["v2"] for x in ("r2_cs (%)", "pooled R2 (%), all stocks", "pooled R2 (%), top 1,000",
                                                                 "pooled R2 (%), bottom 1,000")],
             [100 * pick(r2, model="gbrt_h", sample=x)[c] for x, c in (("all", "r2_cs"), ("all", "r2_gkx"), ("top1000", "r2_gkx"),
                                                                      ("bottom1000", "r2_gkx"))])
    rule = read(tab / "gkx_fixed_ties_rule.csv")
    full = rule[rule["period"] == rule["period"].iloc[0]]
    x, y = [], []
    for r in full.itertuples():
        t = pick(ties, sample=r.sample, measure={"H-L Sharpe, EW": "EW H-L Sharpe", "H-L Sharpe, VW": "VW H-L Sharpe"}.get(r.measure, r.measure))
        x += [r.v2, r.ties_fixed, r.demeaned, r.gap_closed]
        y += [t["v2"], t["ties fixed"], t["demeaned"], (t["ties fixed"] - t["v2"]) / (t["demeaned"] - t["v2"])]
    ck.close("tie sensitivities: comparison table = rule table (gap closed recomputed)", x, y, tol=1e-3)
    return rows, ties, full, dem


# ---------------------------------------------------------------- the workbook
class Sheet:
    """Small helpers around a worksheet; formulas are stored with their value, so viewers that do not calculate show it."""

    def __init__(self, wb, name, cache, tab=None):
        self.ws, self.name, self.cache = wb.create_sheet(name), name, cache
        self.ws.sheet_view.showGridLines = False
        self.ws.sheet_view.zoomScale = 90
        if tab:
            self.ws.sheet_properties.tabColor = tab
        self.ws.page_setup.orientation, self.ws.page_setup.paperSize = "landscape", 9
        self.ws.page_setup.fitToWidth, self.ws.page_setup.fitToHeight = 1, 0
        self.ws.sheet_properties.pageSetUpPr.fitToPage = True

    def put(self, r, c, v, fmt=None, bold=False, color=None, bg=None, align=None, italic=False, size=10, wrap=False, value=None, indent=0):
        x = self.ws.cell(row=r, column=c)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            x.value = v.item() if isinstance(v, np.generic) else v
        if isinstance(v, str) and v.startswith("="):
            self.cache[(self.name, x.coordinate)] = value
        x.font = Font(name=FONT, size=size, bold=bold, italic=italic, color=color)
        if fmt:
            x.number_format = fmt
        if bg:
            x.fill = fill(bg)
        x.alignment = Alignment(horizontal=align, vertical="top" if wrap else "center", wrap_text=wrap, indent=indent)
        return x

    def title(self, text, sub=None):
        self.put(1, 1, text, bold=True, size=14, color=NAVY)
        self.ws.row_dimensions[1].height = 22
        if sub:
            self.put(2, 1, sub, italic=True, color="595959")

    def head(self, r, c, text, align="center"):
        return self.put(r, c, text, bold=True, color="FFFFFF", bg=NAVY, align=align, wrap=True)

    def band(self, r, c0, c1, text):
        self.ws.merge_cells(start_row=r, start_column=c0, end_row=r, end_column=c1)
        for c in range(c0, c1 + 1):
            self.put(r, c, text if c == c0 else None, bold=True, bg=GREY, color=NAVY, align="center")

    def line(self, r, c0, c1, side=THIN, where="bottom"):
        for c in range(c0, c1 + 1):
            x = self.ws.cell(row=r, column=c)
            b = x.border
            x.border = Border(left=b.left, right=b.right, top=side if where == "top" else b.top,
                              bottom=side if where == "bottom" else b.bottom)

    def left(self, c, r0, r1, side=THIN):
        for r in range(r0, r1 + 1):
            x = self.ws.cell(row=r, column=c)
            x.border = Border(left=side, right=x.border.right, top=x.border.top, bottom=x.border.bottom)

    def widths(self, w):
        for i, x in enumerate(w, start=1):
            self.ws.column_dimensions[L(i)].width = x

    def text(self, r, c0, c1, text, height=15, **kw):
        self.ws.merge_cells(start_row=r, start_column=c0, end_row=r, end_column=c1)
        self.put(r, c0, text, wrap=True, **kw)
        self.ws.row_dimensions[r].height = height


S_COLS = [("window", "Window", 12, None), ("freq", "Trained", 9, None), ("val_share", "Valid. share", 8, "0%"),
          ("gross_mean_ann", "Mean", 9, PCT), ("gross_vol_ann", "Volatility", 9, PCT), ("gross_sharpe", "Sharpe", 8, NUM),
          ("gross_alpha_ann", "Alpha", 9, PCT), ("gross_alpha_t", "Alpha t", 8, NUM), ("gross_alpha_p", "Alpha p", 8, PVAL),
          ("net_mean_ann", "Mean", 9, PCT), ("net_vol_ann", "Volatility", 9, PCT), ("net_sharpe", "Sharpe", 8, NUM),
          ("breakeven_k", "Break-even cost multiple", 11, NUM), ("turnover", "Turnover (monthly)", 10, "0%"),
          ("r2_cs", "Cross-sect. (main)", 10, PCT), ("r2_gkx", "GKX", 9, PCT), ("note", "Note", 44, None)]
FIRST = 5  # first strategy row on the strategy sheets


def strategy_sheet(wb, cache, m, d, st):
    s, sh = d["s"], Sheet(wb, SHEET[m], cache, "2E75B6")
    sh.title(f"{st.MODEL_LABEL[m]}: the 24 strategies",
             f"Long-short deciles, return months {s['first_ret_month'].min()} to {s['last_ret_month'].max()}. Means, volatilities and alphas "
             "per year. Net: after estimated half-spreads, an upper bound on spread costs.")
    sh.widths([w for *_, w, _ in S_COLS])
    for c0, c1, t in ((1, 3, "Strategy"), (4, 9, "Gross"), (10, 13, "Net"), (14, 14, ""), (15, 16, "Out-of-sample R²"), (17, 17, "")):
        sh.band(3, c0, c1, t)
    for j, (_, h, _, _) in enumerate(S_COLS, start=1):
        sh.head(4, j, h)
    sh.ws.row_dimensions[4].height = 42
    for i, r in enumerate(s.itertuples(), start=FIRST):
        ref, same = i - FIRST == d["ref"], bool(r.freq == "once" and r.window in ("15y", "expanding"))
        for j, (c, _, _, f) in enumerate(S_COLS, start=1):
            v = getattr(r, c)
            if c == "window" and same:
                v += " †"
            if c == "note":
                v = "Reference setup (main design)" if ref else "† 15y-once and expanding-once are the same fit" if same else None
            sh.put(i, j, v, f, bold=ref, bg=YELLOW if ref else PALE if same else None,
                   align="left" if c in ("window", "note") else "center" if c == "freq" else None, indent=int(c == "note"))
        if (i - FIRST) % 6 == 5:
            sh.line(i, 1, len(S_COLS), MED)
        elif (i - FIRST) % 3 == 2:
            sh.line(i, 1, len(S_COLS))
    for c in (4, 10, 14, 15, 17):
        sh.left(c, 3, FIRST + 23)
    e = FIRST + 25
    sh.put(e, 1, "† 15y-once and expanding-once are one December 1989 fit with identical returns, so there are 21 distinct strategies. "
           "Yellow: the reference setup, fixed in advance and not chosen by its results.", italic=True)
    sh.ws.freeze_panes = f"D{FIRST}"


def summary_sheet(wb, cache, models, data, st, comp):
    sh = Sheet(wb, "Summary", cache, NAVY)
    s0 = data[models[0]]["s"]
    sh.title("Summary: the three models at the reference setup",
             f"Expanding window, retrained every year, 30% validation. Return months {s0['first_ret_month'].min()} to "
             f"{s0['last_ret_month'].max()} ({int(s0['months'].max())} months). 1,000 largest US stocks, long the top 10% and short the bottom 10%.")
    sh.widths([32, 12, 12, 14, 12, 18, 18, 4])
    for c0, c1, t in ((1, 1, ""), (2, 3, "Sharpe ratio (annual)"), (4, 5, "Gross FF5 + momentum alpha"), (6, 7, "Out-of-sample R² (monthly)")):
        sh.band(4, c0, c1, t)
    for j, h in enumerate(["Model", "Gross", "Net", "Per year", "t-statistic", "Cross-sectional (main)", "GKX definition"], start=1):
        sh.head(5, j, h)
    sh.ws.row_dimensions[5].height = 30
    letter = {c: L(j) for j, (c, *_) in enumerate(S_COLS, start=1)}
    for i, m in enumerate(models, start=6):
        sh.put(i, 1, st.MODEL_LABEL[m], bold=True)
        k = data[m]["ref"]
        for j, (c, f) in enumerate((("gross_sharpe", NUM), ("net_sharpe", NUM), ("gross_alpha_ann", PCT), ("gross_alpha_t", NUM),
                                    ("r2_cs", PCT), ("r2_gkx", PCT)), start=2):
            sh.put(i, j, f"='{SHEET[m]}'!{letter[c]}{FIRST + k}", f, align="center", value=float(data[m]["s"].loc[k, c]))
        sh.ws.row_dimensions[i].height = 20
        sh.line(i, 1, 7)
    for c in (2, 4, 6):
        sh.left(c, 4, 5 + len(models))
    r = 7 + len(models)
    sh.put(r, 1, "Differences between the models at the reference setup", bold=True, color=NAVY, size=12)
    top = r + 1
    for c0, c1, t in ((1, 1, ""), (2, 3, "Gross Sharpe ratio"), (4, 5, "Net Sharpe ratio")):
        sh.band(top, c0, c1, t)
    for j, h in enumerate(["Comparison", "Difference", "p-value", "Difference", "p-value"], start=1):
        sh.head(top + 1, j, h)
    short = {m: SHEET[m] for m in models}
    r = top + 2
    for (a, b), x in comp.items():
        sh.put(r, 1, f"{short[b]} − {short[a]}", bold=True)
        ra, rb = 6 + models.index(a), 6 + models.index(b)
        for c, src, k in ((2, "B", "gross_sharpe"), (4, "C", "net_sharpe")):
            d, p = x[k]
            sh.put(r, c, f"={src}{rb}-{src}{ra}", NUM, align="center", value=d)
            sh.put(r, c + 1, p, PVAL, align="center", bold=p < 0.05, bg=GREEN if p < 0.05 else None)
        sh.ws.row_dimensions[r].height = 20
        sh.line(r, 1, 5)
        r += 1
    for c in (2, 4):
        sh.left(c, top, r - 1)
    sh.text(r, 1, 7, "p-values: Ledoit-Wolf test of equal Sharpe ratios (block bootstrap), not adjusted for the number of comparisons. Green: below 5%.",
            18, italic=True, color="404040")
    r += 2
    for t, h in (("The reference setup was fixed in advance; it was not chosen by its test results. All 24 strategies per model are on the next sheets.", 18),
                 ("Net: after estimated half-spreads, which overstate large stocks' spreads: an upper bound on spread costs. Price impact and shorting fees are not included.", 18),
                 ("The cross-sectional R² measures ranking within a month. The GKX R² also rewards the average return level, so it is higher here.", 18),
                 ("The neural network is the average of 10 members (seeds 42 to 51). NN2 is the main size by the rule set in advance.", 18)):
        sh.text(r, 1, 7, t, h, color="404040")
        r += 1
    r += 1
    sh.put(r, 1, "Contents", bold=True, color=NAVY, size=12)
    for name, what in ([(SHEET[m], "the 24 strategies") for m in models]
                       + [(f"Monthly {SHEET[m]}", "monthly returns, gross and net, with the check against the strategy sheet") for m in models]
                       + [("Joint tests", "are all strategies' means, or alphas, equal? Bootstrap p-values"),
                          ("Pairs - mean returns", "pairwise differences in mean returns, with Holm"),
                          ("Pairs - alphas", "pairwise differences in factor-adjusted alphas, with Holm"),
                          ("Replication", "our replication next to Gu, Kelly & Xiu (2020), and the two tie sensitivities"),
                          ("Notes", "definitions and caveats")]):
        r += 1
        x = sh.put(r, 1, name, color="0563C1")
        x.hyperlink = f"#'{name}'!A1"
        x.font = Font(name=FONT, size=10, color="0563C1", underline="single")
        sh.put(r, 2, what)


def monthly_sheet(wb, cache, m, d, st):
    s, ret, name = d["s"], d["ret"], f"Monthly {SHEET[m]}"
    sh, n, T = Sheet(wb, name, cache, "70AD47"), len(d["s"]), len(d["ret"]["gross"])
    r0 = 17
    r1 = r0 + T - 1
    sh.title(f"{st.MODEL_LABEL[m]}: monthly long-short returns of the 24 strategies",
             "Gross in columns B to Y, net in columns Z to AW. † 15y-once and expanding-once are the same fit. Rows 8 to 14 annualise the months "
             "below and compare them with the strategy sheet.")
    sh.widths([32] + [9.5] * (2 * n))
    for r, t in ((4, "Window"), (5, "Trained"), (6, "Validation share")):
        sh.head(r, 1, t, "left")
    sh.put(3, 1, None, bg=GREY)
    labels = ["Mean, per year (from months)", "Volatility, per year (from months)", "Sharpe ratio (from months)",
              "Mean (strategy sheet)", "Volatility (strategy sheet)", "Sharpe ratio (strategy sheet)", "Do they agree?"]
    for i, t in enumerate(labels):
        sh.put(8 + i, 1, t, bold=True, bg=PALE if i < 3 else None)
    letter = {c: L(j) for j, (c, *_) in enumerate(S_COLS, start=1)}
    sh.head(16, 1, "Return month", "left")
    for i, t in enumerate(ret["gross"].index):
        sh.put(r0 + i, 1, t.to_pydatetime(), "mmm yyyy", align="left")
    for b, k in enumerate(("gross", "net")):
        c0 = 2 + b * n
        sh.band(3, c0, c0 + n - 1, None)
        # repeat the label over each window block, so it stays visible when scrolling
        sh.ws.unmerge_cells(start_row=3, start_column=c0, end_row=3, end_column=c0 + n - 1)
        for q in range(0, n, 6):
            sh.band(3, c0 + q, c0 + q + 5, "GROSS" if k == "gross" else "NET")
        for q, r in enumerate(s.itertuples()):
            c, sheet_row = c0 + q, FIRST + q
            same, ref = r.freq == "once" and r.window in ("15y", "expanding"), q == d["ref"]
            sh.head(4, c, r.window.replace("expanding", "expand.") + (" †" if same else ""))
            sh.head(5, c, r.freq)
            sh.head(6, c, r.val_share).number_format = "0%"
            col, x = L(c), ret[k].iloc[:, q].to_numpy()
            rng = f"{col}{r0}:{col}{r1}"
            mean, vol = 12 * x.mean(), x.std(ddof=1) * np.sqrt(12)
            tab = [float(getattr(r, f"{k}_{y}")) for y in ("mean_ann", "vol_ann", "sharpe")]
            ok = all(abs(a - t) <= TOL * abs(t) + 1e-9 for a, t in zip((mean, vol, mean / vol), tab))
            fs = [(f"=12*AVERAGE({rng})", RET, mean), (f"=SQRT(12)*STDEV({rng})", PCT, vol), (f"={col}8/{col}9", NUM, mean / vol)]
            fs += [(f"='{SHEET[m]}'!{letter[f'{k}_{y}']}{sheet_row}", f, t)
                   for y, f, t in zip(("mean_ann", "vol_ann", "sharpe"), (RET, PCT, NUM), tab)]
            fs.append(("=IF(AND(" + ",".join(f"ABS({col}{8 + i}-{col}{11 + i})<={TOL}*ABS({col}{11 + i})+1E-9" for i in range(3))
                       + '),"yes","NO")', None, "yes" if ok else "NO"))
            for i, (f, fmt, v) in enumerate(fs):
                sh.put(8 + i, c, f, fmt, bg=GREEN if i == 6 and ok else "F8CBAD" if i == 6 else PALE if i < 3 else None,
                       align="center" if i == 6 else None, value=v)
            sh.head(16, c, None)
            bg = YELLOW if ref else PALE if same else None
            for i, v in enumerate(x):
                sh.put(r0 + i, c, float(v), RET, bg=bg)
            if q % 6 == 0:
                sh.left(c, 3, r1, MED if q == 0 else THIN)
    sh.line(14, 1, 1 + 2 * n)
    sh.ws.freeze_panes = "B7"
    sh.ws.print_title_rows, sh.ws.print_title_cols = "3:6", "A:A"
    sh.ws.page_setup.fitToWidth = 4


def joint_sheet(wb, cache, models, data, st):
    sh = Sheet(wb, "Joint tests", cache, "C55A11")
    sh.title("Joint tests: do all strategies of a model have the same mean return, or the same alpha?",
             "Wald tests over the 21 distinct strategies (15y-once = expanding-once counted once). The bootstrap p-value is the main one.")
    sh.widths([34, 26, 9, 11, 9, 10, 13, 15, 11, 11, 11])
    heads = ["Null hypothesis", "Model", "Returns", "Strategies", "Months", "Wald", "Bootstrap p (main)", "χ²(20) p (secondary)",
             "Lowest (per year)", "Highest (per year)", "Average (per year)"]
    for j, h in enumerate(heads, start=1):
        sh.head(4, j, h)
    sh.ws.row_dimensions[4].height = 32
    r = 5
    for val, lab in (("mean", "All mean returns are equal"), ("alpha", "All FF5 + momentum alphas are equal")):
        for m in models:
            for x in data[m]["tests"][val][1].itertuples():
                sig = x.p_boot < 0.05
                vals = [(lab, None), (st.MODEL_LABEL[m], None), (x.returns, None), (x.strategies, "0"), (x.months, "0"), (x.wald, "0.0"),
                        (x.p_boot, PVAL), (x.p_chi2, PVAL), (getattr(x, f"{val}_min_ann"), RET), (getattr(x, f"{val}_max_ann"), RET),
                        (getattr(x, f"{val}_avg_ann"), RET)]
                for j, (v, f) in enumerate(vals, start=1):
                    sh.put(r, j, v, f, bold=j == 7 and sig, bg=GREEN if j == 7 and sig else None,
                           color="7F7F7F" if j == 8 else None, align="left" if j <= 2 else "center")
                r += 1
            sh.line(r - 1, 1, 11)
        sh.line(r - 1, 1, 11, MED)
    sh.put(r, 1, "Green: bootstrap p below 5%. The bootstrap test rejects too rarely (2.5% at a nominal 5%), so not rejecting is weak evidence of "
           "equality. The χ² test rejects far too often (25 to 27%).", italic=True)
    r += 3
    sh.put(r, 1, "Pairwise tests significant at 5% after Holm (number of significant tests / tests counted)", bold=True, color=NAVY, size=12)
    r += 1
    for j, h in enumerate(["Family", "Model", "Mean, gross", "Mean, net", "Alpha, gross", "Alpha, net"], start=1):
        sh.head(r, j, h)
    sh.ws.row_dimensions[r].height = 32
    for fam, lab in FAMILY.items():
        for m in models:
            r += 1
            sh.put(r, 1, lab)
            sh.put(r, 2, st.MODEL_LABEL[m])
            for j, (val, k) in enumerate((("mean", "gross"), ("mean", "net"), ("alpha", "gross"), ("alpha", "net")), start=3):
                p = data[m]["tests"][val][0]
                p = p[(p["family"] == fam) & (p["returns"] == k) & ~p["identical"] & ~p["duplicate"]]
                hit = int((p["p_holm"] < 0.05).sum())
                sh.put(r, j, f"{hit} / {len(p)}", bold=hit > 0, bg=GREEN if hit else None, align="center")
        sh.line(r, 1, 6)
    sh.ws.freeze_panes = "A5"


def pairs_sheet(wb, cache, models, data, st, val):
    what = "mean returns" if val == "mean" else "alphas"
    sh = Sheet(wb, f"Pairs - {what}", cache, "C55A11")
    sh.title("Pairwise tests: differences in mean returns" if val == "mean" else "Pairwise tests: differences in factor-adjusted alphas",
             "Difference = strategy A minus strategy B, per year; Newey-West t (6 lags). " +
             ("" if val == "mean" else "Alpha of the monthly return difference on the five Fama-French factors and momentum. ") +
             "Holm p-values adjust within each family, model and return type. Filter with the arrows.")
    sh.widths([24, 21, 23, 23] + [11, 8, 9, 9] * 2 + [48])
    for c0, c1, t in ((1, 4, "Comparison"), (5, 8, "Gross"), (9, 12, "Net"), (13, 13, "")):
        sh.band(3, c0, c1, t)
    for j, h in enumerate(["Model", "Family", "Strategy A", "Strategy B"] + ["A − B (per year)", "t", "p", "Holm p"] * 2 + ["Note"], start=1):
        sh.head(4, j, h)
    sh.ws.row_dimensions[4].height = 32
    r, id_cols = 5, ["family", "a_window", "a_freq", "a_val", "b_window", "b_freq", "b_val"]
    for m in models:
        p = data[m]["tests"][val][0]
        g, n = (p[p["returns"] == k].reset_index(drop=True) for k in ("gross", "net"))
        assert g[id_cols].equals(n[id_cols])
        fam_order = g["family"].map({f: i for i, f in enumerate(FAMILY)}).sort_values(kind="stable").index
        prev = None
        for i in fam_order:
            a, b = g.loc[i], n.loc[i]
            if prev and prev != a["family"]:
                sh.line(r - 1, 1, 13)
            prev = a["family"]
            grey = "7F7F7F" if a["identical"] or a["duplicate"] else None
            note = ("† same fit: identical returns, not tested" if a["identical"] else
                    "† repeats the 15y-once test; counted once in Holm" if a["duplicate"] else None)
            for j, v in enumerate([st.MODEL_LABEL[m], FAMILY[a["family"]], name_of(a["a_window"], a["a_freq"], a["a_val"]),
                                   name_of(a["b_window"], a["b_freq"], a["b_val"])], start=1):
                sh.put(r, j, v, color=grey)
            for c0, x in ((5, a), (9, b)):
                if a["identical"]:
                    sh.put(r, c0, "same fit", color=grey, align="center")
                    continue
                sig = x["p_holm"] < 0.05
                for j, (c, f) in enumerate(((f"{val}_diff_ann", RET), ("t_nw", NUM), ("p", PVAL), ("p_holm", PVAL))):
                    hot = sig and j == 3
                    sh.put(r, c0 + j, float(x[c]), f, bold=hot, bg=GREEN if hot else None, color=grey, align="center")
            sh.put(r, 13, note, color=grey, italic=True, align="left", indent=1)
            r += 1
        sh.line(r - 1, 1, 13, MED)
    for c in (5, 9, 13):
        sh.left(c, 3, r - 1)
    sh.ws.auto_filter.ref = f"A4:M{r - 1}"
    sh.ws.freeze_panes = "E5"


def replication_sheet(wb, cache, rows, ties, rule, ge):
    sh = Sheet(wb, "Replication", cache, "7030A0")
    sh.title("Replication of Gu, Kelly & Xiu (2020): our main version next to theirs",
             "Test months 1987 to 2016, models fitted on all stocks. Percentages are per month; Sharpe ratios are annual.")
    sh.widths([46, 14, 14, 14, 14, 44])
    for c0, c1, t in ((1, 1, ""), (2, 3, "Elastic net (ENet+H)"), (4, 5, "Boosted trees (GBRT+H)"), (6, 6, "")):
        sh.band(4, c0, c1, t)
    for j, h in enumerate(["Measure", "Ours (main version)", "GKX", "Ours (main version)", "GKX", "GKX source"], start=1):
        sh.head(5, j, h)
    sh.ws.row_dimensions[5].height = 30
    r, prev = 6, None
    for group, lab, oe, g_e, og, g_g, src in rows:
        if group != prev:
            for c in range(1, 7):
                sh.put(r, c, group if c == 1 else None, bold=True, bg=PALE, color=NAVY)
            prev, r = group, r + 1
        sh.put(r, 1, "   " + lab, bold="Sharpe" in lab)
        for c, v in ((2, oe), (3, g_e), (4, og), (5, g_g)):
            sh.put(r, c, "–" if v is None else float(v), "0.0" if "Turnover" in lab else NUM, align="center", bold="Sharpe" in lab and v is not None,
                   color="7F7F7F" if v is None else None)
        sh.put(r, 6, src, color="595959", align="left", indent=1)
        r += 1
    for c in (2, 4, 6):
        sh.left(c, 4, r - 1)
    sh.line(r - 1, 1, 6, MED)
    for t, h in ((ge.GKX_A10, 44), ("Turnover is shown with each side scaled to 0.5, GKX's scaling. Our long-short portfolios hold 1 long and 1 short, so "
                                    "their unscaled turnover is about twice as high.", 30)):
        sh.text(r, 1, 6, t, h, italic=True)
        r += 1
    r += 2
    sh.put(r, 1, "Boosted trees (GBRT+H): the two tie sensitivities next to the main version and GKX", bold=True, size=14, color=NAVY)
    r += 1
    sh.text(r, 1, 6, "Ties fixed: the raw return as target, with 15 more characteristics' tied values at one fixed position in every month. Demeaned target: the main "
            "version's characteristics, with the month's average return removed from the target. Neither sensitivity replaces the main version.", 30, italic=True, color="595959")
    r += 1
    for j, h in enumerate(["Measure", "Main version", "Ties fixed", "Demeaned target", "GKX", "Gap between main version and demeaned target closed by fixing the ties"], start=1):
        sh.head(r, j, h)
    sh.ws.row_dimensions[r].height = 32
    r += 1
    nice = {"r2_cs (%)": "Cross-sectional R² (%)", "rank IC": "Rank IC"}
    gap = {(x.sample, {"H-L Sharpe, EW": "EW H-L Sharpe", "H-L Sharpe, VW": "VW H-L Sharpe"}.get(x.measure, x.measure)): x.gap_closed
           for x in rule.itertuples()}
    first, prev = r, None
    for x in ties.itertuples(index=False):
        x = dict(zip(ties.columns, x))
        corr = x["measure"].startswith("corr.")
        group = ("Correlation of the month's average prediction with the market" if corr else
                 "All stocks" if x["sample"] == "all" else "Without microcaps (≥ NYSE 20th percentile)")
        if group != prev:
            for c in range(1, 7):
                sh.put(r, c, group if c == 1 else None, bold=True, bg=PALE, color=NAVY)
            prev, r = group, r + 1
        lab = nice.get(x["measure"], x["measure"]).replace("pooled R2", "Pooled R² (GKX)").replace("corr. mean prediction-market, ", "")
        lab = lab.replace("H-L mean", "average return").replace("H-L SD", "standard deviation").replace("H-L Sharpe", "Sharpe ratio")
        lab = lab[0].upper() + lab[1:]
        fmt, bold = "0.000" if lab == "Rank IC" else "0.0" if "turnover" in lab else NUM, "Sharpe" in lab
        sh.put(r, 1, "   " + lab, bold=bold)
        for c, k in ((2, "v2"), (3, "ties fixed"), (4, "demeaned"), (5, "GKX")):
            v = x[k]
            sh.put(r, c, "–" if pd.isna(v) else float(v), fmt, align="center", bold=bold and pd.notna(v), color="7F7F7F" if pd.isna(v) else None)
        g = gap.get((x["sample"], x["measure"]))
        if g is not None:
            sh.put(r, 6, float(g), "0%", align="center")
        r += 1
    for c in (2, 3, 6):
        sh.left(c, first, r - 1)
    sh.line(r - 1, 1, 6, MED)
    lo, hi, med = rule["gap_closed"].min(), rule["gap_closed"].max(), rule["gap_closed"].median()
    if rule["between"].astype(str).eq("True").all():
        sh.text(r, 1, 6, f"Reading, fixed before the run: with the ties fixed, all eight measures lie between the main version and the demeaned target, so both the ties and the target contribute. "
                f"Fixing the ties closes {lo:.0%} to {hi:.0%} of the gap (median {med:.0%}).", 30, bold=True)
    r += 1
    sh.text(r, 1, 6, "The demeaned model predicts no market level, so it has no pooled R². EW: equal-weighted; VW: value-weighted. GKX report no alphas and no "
            "value-weighted results without microcaps.", 30, italic=True)
    sh.ws.freeze_panes = "B6"


def notes_sheet(wb, cache, seed):
    sh = Sheet(wb, "Notes", cache, "7F7F7F")
    sh.title("Notes: definitions and caveats")
    sh.widths([30, 125])
    blocks = [
        ("Design", [
            ("Strategy", "Each month, sort the 1,000 largest US stocks by predicted return for the next month; long the top 10%, short the bottom 10% (capped value weights)."),
            ("The 24 strategies", "Training window (5, 10, 15 years or expanding from 1975) × trained once or every year × validation share (25%, 30%, 35%). All are reported; none is picked by its results."),
            ("Same fit (†)", "15y-once and expanding-once are both the model fitted in December 1989. Their returns are identical, so there are 21 distinct strategies, and tests count them once."),
            ("Reference setup", "Expanding window, retrained every year, 30% validation. Fixed in advance as the main design."),
            ("Neural network", "NN2 has two hidden layers (32 and 16 units). Each prediction averages 10 networks that differ only in their random seed. NN2 is the main size because it had the highest validation R² in December 1989."),
        ]),
        ("Measures", [
            ("Mean, volatility, Sharpe", "Monthly mean × 12; monthly standard deviation × √12; their ratio."),
            ("Gross alpha", "Intercept on the five Fama-French factors plus momentum, × 12, with a Newey-West t-statistic (6 lags)."),
            ("Net returns", "Gross returns minus half the estimated bid-ask spread (from daily highs and lows) on every trade."),
            ("Break-even cost multiple", "The multiple of the estimated costs at which the net Sharpe ratio is zero. Above 1, the strategy earns more than its estimated costs."),
            ("Turnover", "Average monthly purchases plus sales, on both the long and the short side."),
            ("Cross-sectional R² (main)", "1 − Σ(d − p)² / Σd², with the return d and the prediction p both demeaned within each month. It measures how well the model separates stocks in the same month."),
            ("GKX R²", "1 − Σ(y − f)² / Σy², with no demeaning (Gu, Kelly & Xiu 2020). It also rewards the average level of the predictions."),
            ("Joint test", "Wald test that all 21 strategies have the same mean (or alpha). Main p-value: block bootstrap (5-month blocks, 5,000 draws)."),
            ("Pairwise tests and Holm", "Tests of the monthly difference between two strategies. Holm raises the p-values to allow for the number of tests in the same family, model and return type."),
            ("Rank IC", "Average over the months of the rank correlation between predictions and returns."),
        ]),
        ("Caveats: main results", [
            ("Joint tests", "The bootstrap test is conservative: in simulations it rejected 2.5% of the time at a nominal 5% (χ²: 25 to 27%). Not rejecting is weak evidence that the strategies are equal."),
            ("Costs", "The spread estimate overstates large stocks' costs (25 to 50 basis points too high after 2003, Chen & Velikov), so net results carry an upper bound on spread costs. Price impact and short-selling fees are not included."),
            ("Net alphas", "Left out of the strategy sheets; they appear only in the joint and pairwise alpha tests, for completeness. The factors carry no trading costs, so a net alpha is biased downward. Net performance is judged by the net Sharpe ratio and the break-even multiple."),
            ("Validation shares", "For LightGBM, Sharpe-ratio differences between validation shares are within the noise from the random seed and are not interpreted."),
            ("LightGBM, yearly vs once", f"Expanding window, 30% validation: the net Sharpe ratio is higher when retrained yearly, but the result depends on the random seed. Holm p = {seed['net'][0]:.3f} (seed 42, used here), {seed['net'][1]:.3f} (seed 43) and {seed['net'][2]:.3f} (seed 44), so it is not significant under seed 44. The gross difference is not significant under any of the three. The mean-return and alpha versions of this test, significant here, were not checked across seeds."),
            ("Neural-network noise", "Two halves of the 10-network ensemble (5 networks each) were compared. That measures noise from starting values and batch order only, not from tuning, which used seed 42 alone. One half contains seed 42."),
            ("Neural-network size", "The margin behind the choice of NN2 is small: validation R² of 1.133%, against 1.111% for NN1 and 1.096% for NN3."),
            ("Adjacent windows", "In the Sharpe-ratio tests (not in this workbook) this family was added after results had been seen. In the mean and alpha tests shown here it was there from the start."),
        ]),
        ("Caveats: replication", [
            ("Tie fix is incomplete", "Many stocks share the same value of some characteristics, and their rank then moves from month to month, which lets the trees recognise the month. The main version fixed 6 characteristics and left 15 more."),
            ("Reading of the sensitivities", "Both the ties and the target contribute to the gap between the main version and the demeaned target. Against the main version, fixing the ties changes only one of the four Sharpe ratios significantly (equal-weighted, without microcaps)."),
            ("Limits of the fixed-ties version", "Age is only partly fixed, missing values share the tied group's position, and ties below 5% of stocks remain. ENet+H was not rerun."),
            ("Open discrepancy 1", "Without microcaps, our GBRT+H is far below GKX's (equal-weighted Sharpe ratio 0.63 against 1.42). The reason is untested."),
            ("Open discrepancy 2", "Our pooled R² is higher for small than for large stocks; GKX find the reverse. The reason is untested."),
            ("All-stock results", "Our high equal-weighted Sharpe ratios come mostly from microcaps, and about 40% of them goes with a one-month skip, which removes bid-ask bounce but also genuine one-month reversal."),
            ("Differences from GKX", "JKP's 153 characteristics, no macroeconomic interactions, training from 1960. The full list is in gkx_differences.md."),
        ]),
    ]
    r = 3
    for head, items in blocks:
        sh.head(r, 1, head, "left")
        sh.head(r, 2, None)
        for a, b in items:
            r += 1
            sh.put(r, 1, a, bold=True, wrap=True)
            sh.put(r, 2, b, wrap=True)
            sh.ws.row_dimensions[r].height = 15 * (1 + len(b) // 140) + 3
            sh.line(r, 1, 2)
        r += 2


def store_values(path, cache):
    """Write each formula's value next to it (openpyxl leaves it empty), for viewers that do not calculate."""
    wb = load_workbook(path)
    files = {f"xl/worksheets/sheet{i}.xml": n for i, n in enumerate(wb.sheetnames, start=1)}
    tmp, done = path.with_suffix(".tmp"), 0

    def one(name):
        def sub(mt):
            nonlocal done
            v = cache[(name, mt.group(1))]
            done += 1
            kind = ' t="str"' if isinstance(v, str) else ""
            return f'<c r="{mt.group(1)}"{mt.group(2)}{kind}>{mt.group(3)}<v>{html.escape(v) if isinstance(v, str) else repr(float(v))}</v></c>'
        return sub
    with zipfile.ZipFile(path) as a, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as b:
        for item in a.infolist():
            x = a.read(item.filename)
            if item.filename in files:
                x = re.sub(r'<c r="([A-Z]+\d+)"((?: s="\d+")?)>(<f>[^<]*</f>)<v\s*(?:/>|></v>)</c>', one(files[item.filename]),
                           x.decode("utf8")).encode("utf8")
            b.writestr(item, x)
    tmp.replace(path)
    assert done == len(cache), f"{done} of {len(cache)} formula values stored"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--ff-dir", default=str(ROOT / "data" / "ff"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tables" / "meeting_2026-12-30.xlsx"))
    a = ap.parse_args()
    res, out, ck, cache = Path(a.results), Path(a.out), Checks(), {}
    ev, st, mt, ge = (load_src(n) for n in ("06_evaluate", "13_strategy_tables", "14_mean_tests", "18_gkx_evaluate"))
    models = ["enet", "lgbm", ev.main_nn(res, verbose=True)]
    data = reconcile(models, res, a.ff_dir, ev, st, mt, ck)
    rows, ties, rule, _ = replication(res, ge, ck)
    comp, seed = model_differences(models, data, res, ck), seed_check(res, ck)
    wb = Workbook()
    wb.remove(wb.active)
    summary_sheet(wb, cache, models, data, st, comp)
    for m in models:
        strategy_sheet(wb, cache, m, data[m], st)
    for m in models:
        monthly_sheet(wb, cache, m, data[m], st)
    joint_sheet(wb, cache, models, data, st)
    pairs_sheet(wb, cache, models, data, st, "mean")
    pairs_sheet(wb, cache, models, data, st, "alpha")
    replication_sheet(wb, cache, rows, ties, rule, ge)
    notes_sheet(wb, cache, seed)
    wb.calculation.fullCalcOnLoad = True
    wb.save(out)
    store_values(out, cache)
    bad = [r for r in ck.rows if not r[1]]
    for name, ok, detail in ck.rows:
        print(f"{'ok  ' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    print(f"\n{len(ck.rows) - len(bad)} of {len(ck.rows)} checks reconcile. Saved {out}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
