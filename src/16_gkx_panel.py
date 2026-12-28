"""Step 16: the all-stock panel for the Gu, Kelly & Xiu (2020) replication, data/gkx_panel.parquet.

Usage:
    python src/16_gkx_panel.py [--input data/clean.parquet] [--out data/gkx_panel.parquet] [--start 1960-01]
                               [--raw "data/raw_parquet/*.parquet"] [--top 1000] [--check-panel data/panel.parquet]
                               [--tables results/tables] [--no-rule-check]
    python src/16_gkx_panel.py --fix-ties --out data/gkx_panel_tf.parquet   (fixed-ties sensitivity, 2026-12-28)

Pre-committed in CLAUDE.md ("GKX replication", 2026-12-22; corrected 2026-12-26: v2). Every step uses only the month-t cross-section of all
stocks in the input (no look-ahead). The main panel (03_panel.py) is not touched.
  1. all stocks from --start (GKX fit on all stocks); rows with a missing target stay (dropped at training)
  1b. suspect returns: the rule of 03_panel.py (ret_exc_lead1m <= -0.90 while me in t+1 >= 50% of me in t -> missing)
  2. flags top1000 / bottom1000: the --top largest / smallest stocks by me that month (ties by id, as 03's universe)
  3. characteristics (JKP's 153), column by column:
     - discrete (DISCRETE: ni_inc8q 0-8, f_score 0-9; the only characteristics with at most 20 distinct values in every
       month): scaled by the theoretical range, (x - mid) / half, so a value maps to the same number in every month;
       missing -> exactly 0, the same number every month (v2, 2026-12-26; v1 filled that month's lower median, which
       took values from -1 to +1 over the months for ni_inc8q and so was a month label). 0 is ni_inc8q's attainable
       value 4; for f_score it lies between 4 (-1/9) and 5 (1/9)
     - zero-mass (ZERO_MASS: div12m_me, lti_gr1a, sti_gr1a, eqpo_me; value 0 holds >= 20% of the non-missing values in
       the median month): 0 -> 0; positives ranked among themselves to (0, 1] (r / n+, average ranks); negatives ranked
       by magnitude to [-1, 0) (-r / n-); missing -> 0
     - all others: GKX's rank, x = 2 (r - 1) / (n - 1) - 1 with average ranks among the n stocks with a value;
       missing -> exactly 0 (the same number every month; GKX's monthly median in rank space differs slightly by
       month and would mark the missing rows with a month label)
     The rule statistics are recomputed here; with the default input they must select exactly the pre-committed lists
     (--no-rule-check for test samples, where they need not).
  4. industry: sic2_XX dummies (uint8) from JKP's sic in the raw download (excntry USA, source_crsp 1, joined on id and
     eom), one per SIC2 code present in the input's rows (a fixed, definitional list); missing sic -> all 0; sic2 = -1
--fix-ties (sensitivity gbrt_h_tf, pre-committed 2026-12-28; never the main panel): the 15 ranked characteristics in FIXED_TIES,
whose largest tied group holds >= 5% of the rows in the median month (gkx_ties.csv), get the zero-mass mapping around their
tied value instead of the rank: tied value -> 0, above it (0, 1], below it [-1, 0), missing -> 0, in every month. The tied value
is 0, except for age: that month's most common age. Everything else is unchanged; the statistics go to gkx_transform_tf.csv.
Writes <tables>/gkx_transform.csv (aggregates only: the rule statistics and treatment per characteristic).
Checks: discrete values map to one number in every month; every missing value of all 153 characteristics is 0; 0 -> 0 for zero-mass; all values in [-1, 1], no NaN; row
counts per month equal the input's; with --check-panel, the top1000 id sets equal that panel's universe in every
month it covers.
"""

import argparse
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CHARS_153_FILE = ROOT / "src" / "characteristics_153.txt"
# pre-committed (CLAUDE.md, 2026-12-22): characteristic -> (theoretical min, max)
DISCRETE = {"ni_inc8q": (0, 8), "f_score": (0, 9)}
ZERO_MASS = ["div12m_me", "lti_gr1a", "sti_gr1a", "eqpo_me"]
# --fix-ties: characteristic -> its tied value (None = the month's most common value, the lowest if two are equally common)
FIXED_TIES = dict.fromkeys(["eqnetis_at", "chcsho_12m", "rd_sale", "rd_me", "inv_gr1a", "rd5_at", "debt_me", "eqnpo_me",
                            "dbnetis_at", "eqnpo_12m", "fnl_gr1a", "tax_gr1a", "ncol_gr1a", "nfna_gr1a"], 0.0) | {"age": None}
MAX_DISTINCT, ZERO_SHARE = 20, 0.20  # the two rules
KEYS = ["id", "eom", "size_grp", "me", "ret_exc", "ret_exc_lead1m"]
DELIST = ["ret_exc_lead1m_jkp", "delist_flag", "delist_fix", "delist_fix_how", "delisted"]


def sql_str(s):
    return "'" + str(s).replace("'", "''") + "'"


def check(ok, message):
    if not ok:
        sys.exit("CHECK FAILED: " + message)


def rank_pm1(v, month):
    """GKX's rank: 2 (r - 1) / (n - 1) - 1 within each month among non-missing values (average ranks); missing -> 0."""
    g = v.groupby(month)
    r, n = g.rank(method="average"), g.transform("count")
    return (2 * (r - 1) / (n - 1) - 1).where(n > 1, 0.0).fillna(0.0)


def zero_mass(v, month):
    """0 -> 0; positives ranked to (0, 1] (r / n+); negatives ranked by magnitude to [-1, 0) (-r / n-); missing -> 0."""
    out = pd.Series(0.0, index=v.index)
    for sign in (1, -1):
        part = v.where(sign * v > 0)  # NaN elsewhere
        a = (sign * part)
        g = a.groupby(month)
        x = g.rank(method="average") / g.transform("count")
        out = out.where(~(sign * v > 0), sign * x)
    return out


def month_mode(v, month):
    """Each row's month's most common value of v (the lowest if two are equally common)."""
    n = v.groupby([month.rename("m"), v.rename("v")]).size().rename("n").reset_index()
    mode = n.sort_values(["m", "n", "v"], ascending=[True, False, True]).drop_duplicates("m").set_index("m")["v"]
    return month.map(mode)


def discrete(v, lo, hi):
    """(x - mid) / half; missing -> 0 (the same number every month)."""
    vals = v.dropna()
    check(((vals == vals.round()) & (vals >= lo) & (vals <= hi)).all(), f"values outside the integers {lo}..{hi}")
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    return ((v - mid) / half).fillna(0.0), (mid, half)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ROOT / "data" / "clean.parquet"))
    parser.add_argument("--out", default=str(ROOT / "data" / "gkx_panel.parquet"))
    parser.add_argument("--start", default="1960-01")
    parser.add_argument("--raw", default=str(ROOT / "data" / "raw_parquet" / "*.parquet"))
    parser.add_argument("--top", type=int, default=1000)
    parser.add_argument("--check-panel", default=None, help="panel whose universe must equal top1000 (e.g. data/panel.parquet)")
    parser.add_argument("--tables", default=str(ROOT / "results" / "tables"))
    parser.add_argument("--no-rule-check", action="store_true", help="test samples: do not require the pre-committed lists")
    parser.add_argument("--fix-ties", action="store_true", help="sensitivity: FIXED_TIES' tied values at 0 in every month")
    args = parser.parse_args()
    check(not args.fix_ties or Path(args.out).stem.endswith("_tf"), "--fix-ties writes only to a file named *_tf.parquet")
    t0 = time.time()
    chars = [l.strip() for l in CHARS_153_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
    con = duckdb.connect()
    con.execute("SET memory_limit = '6GB'")
    src = f"read_parquet({sql_str(args.input)})"
    start = f"DATE '{args.start}-01'"

    # 1. all stocks, with me in t+1 for the suspect rule; 2. size ranks
    select = ", ".join(f'u."{c}"' for c in KEYS + DELIST)
    df = con.execute(f"""
        SELECT {select}, n.me AS me_lead1m,
               row_number() OVER (PARTITION BY u.eom ORDER BY u.me DESC, u.id) AS rank_top,
               row_number() OVER (PARTITION BY u.eom ORDER BY u.me ASC, u.id) AS rank_bottom
        FROM {src} u LEFT JOIN (SELECT id, eom, me FROM {src}) n
          ON n.id = u.id AND n.eom = last_day(u.eom + INTERVAL 1 MONTH)
        WHERE u.eom >= {start} ORDER BY u.eom, u.id""").df()
    df["eom"] = pd.to_datetime(df["eom"])
    check(not df.duplicated(["id", "eom"]).any(), "duplicate (id, eom)")
    counts_in = con.execute(f"SELECT eom, count(*) n FROM {src} WHERE eom >= {start} GROUP BY eom").df()
    counts_in["eom"] = pd.to_datetime(counts_in["eom"])
    check(df.groupby("eom").size().sort_index().equals(counts_in.set_index("eom")["n"].sort_index()),
          "row counts per month differ from the input")
    suspect = (df["ret_exc_lead1m"] <= -0.90) & (df["me_lead1m"] >= 0.5 * df["me"])
    df["ret_exc_lead1m_raw"] = df["ret_exc_lead1m"]
    df["ret_exc_lead1m_suspect"] = suspect
    df.loc[suspect, "ret_exc_lead1m"] = np.nan
    df["top1000"] = df["rank_top"] <= args.top
    df["bottom1000"] = df["rank_bottom"] <= args.top
    df["n_month"] = df.groupby("eom")["id"].transform("size").astype("int32")
    df = df.drop(columns=["me_lead1m", "rank_top", "rank_bottom"])
    month = df["eom"].dt.year * 12 + df["eom"].dt.month
    print(f"Input {args.input}: {len(df):,} rows from {args.start}, {df['eom'].nunique()} months; "
          f"suspect returns set to missing: {int(suspect.sum())}", flush=True)

    # 3. characteristics, column by column (the input is read in the same (eom, id) order)
    order = f"WHERE eom >= {start} ORDER BY eom, id"
    stats, transformed = [], {}
    for i, c in enumerate(chars):
        v = con.execute(f'SELECT "{c}" FROM {src} {order}').df()[c].astype("float64")
        v.index = df.index
        g = v.groupby(month)
        nd = g.nunique()
        nd = nd[g.count() > 0]
        zero_share = (v == 0).groupby(month).sum() / g.count()
        row = {"characteristic": c, "distinct_max": int(nd.max()) if len(nd) else 0,
               "distinct_median": float(nd.median()) if len(nd) else 0.0,
               "zero_share_median": float(zero_share.dropna().median()) if zero_share.notna().any() else np.nan,
               "missing_share": float(v.isna().mean()),
               "rule_discrete": bool(len(nd) and nd.max() <= MAX_DISTINCT)}
        row["rule_zero_mass"] = bool(not row["rule_discrete"] and row["zero_share_median"] >= ZERO_SHARE)
        if c in DISCRETE:
            lo, hi = DISCRETE[c]
            x, (mid, half) = discrete(v, lo, hi)
            row.update(treatment="discrete: (x - %g) / %g; missing -> 0" % (mid, half),
                       theoretical_range=f"{lo}-{hi}")
            # a value maps to the same number in every month
            ok = v.notna()
            check((x[ok] == (v[ok] - mid) / half).all(), f"{c}: scaling not fixed across months")
        elif c in ZERO_MASS:
            x = zero_mass(v, month)
            check((x[v == 0] == 0).all() and (x[v > 0] > 0).all() and (x[v < 0] < 0).all(), f"{c}: zero-mass mapping")
            row.update(treatment="zero-mass: 0 -> 0, positives r/n+ in (0,1], negatives -r/n- in [-1,0); missing -> 0",
                       theoretical_range="")
        elif args.fix_ties and c in FIXED_TIES:
            at = month_mode(v, month) if FIXED_TIES[c] is None else FIXED_TIES[c]
            dev = v - at
            x = zero_mass(dev, month)
            check((x[dev == 0] == 0).all() and (x[dev > 0] > 0).all() and (x[dev < 0] < 0).all(), f"{c}: fixed-ties mapping")
            row.update(treatment=f"fixed ties: {'the most common value' if FIXED_TIES[c] is None else 0} -> 0, above r/n+ in (0,1], "
                       "below -r/n- in [-1,0); missing -> 0", theoretical_range="")
        else:
            x = rank_pm1(v, month)
            row.update(treatment="rank 2(r-1)/(n-1)-1; missing -> 0", theoretical_range="")
        check(x.notna().all() and (x.abs() <= 1 + 1e-9).all(), f"{c}: NaN or outside [-1, 1]")
        check((x[v.isna()] == 0).all(), f"{c}: missing not filled with 0")
        transformed[c] = x.astype("float32").to_numpy()
        stats.append(row)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(chars)} characteristics, {time.time() - t0:,.0f}s", flush=True)
    stats = pd.DataFrame(stats)
    sel_d = sorted(stats.loc[stats["rule_discrete"], "characteristic"])
    sel_z = sorted(stats.loc[stats["rule_zero_mass"], "characteristic"])
    print(f"Rules on this input: discrete {sel_d}; zero-mass {sel_z}")
    if not args.no_rule_check:
        check(sel_d == sorted(DISCRETE) and sel_z == sorted(ZERO_MASS),
              f"the rules select {sel_d} / {sel_z}, not the pre-committed {sorted(DISCRETE)} / {sorted(ZERO_MASS)}")

    # 4. SIC2 dummies from the raw download
    raw = con.execute(f"""
        SELECT id, eom, sic FROM read_parquet({sql_str(args.raw)})
        WHERE excntry = 'USA' AND source_crsp = 1 AND eom >= {start}""").df()
    raw["eom"] = pd.to_datetime(raw["eom"])
    check(not raw.duplicated(["id", "eom"]).any(), "raw: duplicate (id, eom)")
    sic = df[["id", "eom"]].merge(raw, on=["id", "eom"], how="left", validate="1:1")["sic"]
    sic2 = (sic // 100).fillna(-1).astype("int16").to_numpy()
    codes = sorted(int(s) for s in np.unique(sic2) if s >= 0)
    dummies = {f"sic2_{s:02d}": (sic2 == s).astype("uint8") for s in codes}
    print(f"SIC: {len(codes)} SIC2 codes; missing sic on {np.mean(sic2 < 0):.2%} of rows", flush=True)

    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(transformed), pd.DataFrame(dummies)], axis=1)
    out["sic2"] = sic2

    # top1000 = our main universe
    if args.check_panel:
        main = pd.read_parquet(args.check_panel, columns=["id", "eom"])
        main["eom"] = pd.to_datetime(main["eom"])
        mine = out.loc[out["top1000"] & (out["eom"] >= main["eom"].min()), ["id", "eom"]]
        a = set(zip(mine["id"], mine["eom"]))
        b = set(zip(main["id"], main["eom"]))
        check(a == b, f"top{args.top} differs from {args.check_panel}'s universe: {len(a - b)} / {len(b - a)} rows")
        print(f"Check: top{args.top} equals the universe of {args.check_panel} in every month it covers "
              f"({main['eom'].nunique()} months)")

    outp = Path(args.out)
    tmp = outp.with_suffix(".parquet.tmp")
    out.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(outp)
    tables = Path(args.tables)
    tables.mkdir(parents=True, exist_ok=True)
    name = "gkx_transform_tf.csv" if args.fix_ties else "gkx_transform.csv"
    stats.to_csv(tables / name, index=False, float_format="%.6g")

    n = out.groupby("eom").size()
    print(f"Stocks per month: mean {n.mean():,.0f}, min {n.min():,}, max {n.max():,}; 1960-2016 mean "
          f"{n[n.index.year <= 2016].mean():,.0f}; test 1987-2016 mean {n[(n.index.year >= 1986) & (n.index.year <= 2016)].mean():,.0f}")
    print("Characteristics: " + ", ".join(f"{t.split(':')[0]} {k}" for t, k in
                                          stats["treatment"].str.split(";").str[0].value_counts().items()))
    print(f"Wrote {outp} ({outp.stat().st_size / 1e6:,.0f} MB, {out.shape[1]} columns) and {tables}/{name} "
          f"in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
