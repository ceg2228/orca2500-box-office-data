"""Leakage test: prove that no feature uses information from the future.

For a cutoff Friday D:
  version A = build every feature from the FULL data
  version B = build every feature from data that existed by D's weekend:
              - films released on or before D (only those that had reached
                600 theaters by then, which mirrors how our film list was built)
              - weekend charts up to the weekend that starts on D
              - daily grosses and Wikipedia views up to that Sunday
For every film released on or before D, and every weekend pair ending by D's
weekend, all model features must be IDENTICAL in A and B. Any difference means
a feature looked at data from after D.

Second part ("test of the test"): a deliberately leaky feature (a director's
average opening over ALL films, including later ones) must FAIL this test.

Not covered (static tables with no dates, see the audit table in notebook 03):
the team's TMDB export (budget, cast, keywords) and BOM release-page facts.

Usage : python src/leakage_test.py               (exit code 1 if any feature leaks)
        python src/leakage_test.py --pre-audit   (old track-record rule, to show
                                                  what the test catches)
Output: data/processed/leakage_test.csv  (or leakage_test_pre_audit.csv)
"""
import sys

import numpy as np
import pandas as pd

from build_dataset import build, load_inputs
from check_resolution import bom_end_date
from common import PROCESSED, ROOT
from features import CATEGORICAL, NUMERIC, features, load_history, weekend_pairs
from models import DROP_CATEGORICAL, DROP_NUMERIC

CUTOFFS = ["2017-06-02", "2019-11-22", "2022-07-15", "2024-05-03", "2025-10-10"]  # Fridays
OPEN_COLS = NUMERIC + ["log_theaters_sq"] + CATEGORICAL
PAIR_COLS = DROP_NUMERIC + DROP_CATEGORICAL


def truncate(rel, wk, pv, daily, D):
    D = pd.Timestamp(D)
    last_day = D + pd.Timedelta(days=2)            # Sunday of D's weekend
    std = wk[wk.occasion.isna()].copy()
    std["end"] = pd.to_datetime([bom_end_date(y, d) for y, d in zip(std.year, std.dates)])
    keep_codes = set(std.loc[std.end <= last_day, "week_code"])
    wk_b = wk[wk.week_code.isin(keep_codes)]        # holiday pages of those weekends too
    reached_600 = set(wk_b.loc[wk_b.theaters >= 600, "release_id"])
    # Films whose WIDE date is after D but which already played in limited
    # release by then are kept too (their rating and genres were public); they
    # are not compared. A film released by D that had not reached 600 theaters
    # by D is dropped: it was not yet in a list built "ever >= 600 theaters".
    on_chart = set(wk_b.release_id)
    rel_b = rel[((rel.release_date <= D) & rel.release_id.isin(reached_600)) |
                ((rel.release_date > D) & rel.release_id.isin(on_chart))]
    pv_b = pv[pv.date <= last_day]
    daily_b = daily[pd.to_datetime(daily.date) <= last_day]
    return rel_b, wk_b, pv_b, daily_b


def compare(a, b, key, cols):
    """Rows of b vs the same rows of a; returns {column: number of rows that differ}."""
    m = b[[key] + cols].merge(a[[key] + cols], on=key, suffixes=("_b", "_a"))
    diffs = {}
    for c in cols:
        x, y = m[f"{c}_b"], m[f"{c}_a"]
        if x.dtype == object or y.dtype == object:
            same = (x.astype(str) == y.astype(str))
        else:
            x, y = x.astype(float).to_numpy(), y.astype(float).to_numpy()
            same = np.isclose(x, y, rtol=1e-9, atol=1e-12) | (np.isnan(x) & np.isnan(y))
        diffs[c] = int((~np.asarray(same)).sum())
    return diffs, len(m), len(b)


def leaky_director_mean(F):
    """Deliberately WRONG: mean opening of each director over all films, past and future."""
    first_dir = F.director.fillna("").str.split(",").str[0].str.strip()
    return F.assign(_d=first_dir).groupby("_d").log_open.transform("mean")


def main():
    strict = "--pre-audit" not in sys.argv
    rel, wk, tm, pv = load_inputs()
    daily = pd.read_csv(PROCESSED / "bom_daily.csv")
    hist = load_history(ROOT)
    films_a = build(rel, wk, tm, pv)
    F_a = features(films_a, hist, strict=strict)
    P_a = weekend_pairs(wk, F_a, daily)
    F_a["leaky_director_mean"] = leaky_director_mean(F_a)

    rows, failed = [], False
    for D in CUTOFFS:
        rel_b, wk_b, pv_b, daily_b = truncate(rel, wk, pv, daily, D)
        F_b = features(build(rel_b, wk_b, tm, pv_b), hist, strict=strict)
        P_b = weekend_pairs(wk_b, F_b, daily_b)
        F_b["leaky_director_mean"] = leaky_director_mean(F_b)
        P_a["key"] = P_a.release_id + "|" + P_a.week_code
        P_b["key"] = P_b.release_id + "|" + P_b.week_code

        F_b = F_b[F_b.release_date <= pd.Timestamp(D)]
        d_open, n_open, n_b = compare(F_a, F_b, "release_id", OPEN_COLS)
        assert n_open == n_b, "a film in the truncated data is missing from the full data"
        # weekend pairs of films that were in our film list as of D (a film enters
        # the list once it reaches 600 theaters; before that its rating/genres are
        # simply absent from the truncated data, which is not leakage)
        P_b = P_b[P_b.release_id.isin(set(rel_b.release_id))]
        d_pair, n_pair, _ = compare(P_a, P_b, "key", PAIR_COLS)
        d_leak, _, _ = compare(F_a, F_b, "release_id", ["leaky_director_mean"])
        for table, diffs, n in [("opening features", d_open, n_open),
                                ("weekend-pair features", d_pair, n_pair)]:
            for c, k in diffs.items():
                rows.append({"cutoff": D, "table": table, "feature": c, "rows_compared": n,
                             "rows_different": k, "result": "PASS" if k == 0 else "FAIL"})
                failed |= k > 0
        rows.append({"cutoff": D, "table": "planted leak (should FAIL)",
                     "feature": "leaky_director_mean", "rows_compared": n_open,
                     "rows_different": d_leak["leaky_director_mean"],
                     "result": "caught" if d_leak["leaky_director_mean"] > 0 else "NOT CAUGHT"})
        print(f"cutoff {D}: {n_open} films, {n_pair} weekend pairs compared; "
              f"features that differ: {sum(v > 0 for v in d_open.values())} opening, "
              f"{sum(v > 0 for v in d_pair.values())} pair; planted leak differs on "
              f"{d_leak['leaky_director_mean']} films")
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / ("leakage_test.csv" if strict else "leakage_test_pre_audit.csv"), index=False)
    real = out[~out.table.str.startswith("planted")]
    print(f"\nreal features: {(real.result == 'PASS').sum()} PASS, {(real.result == 'FAIL').sum()} FAIL")
    if (real.result == "FAIL").any():
        print(real[real.result == "FAIL"].to_string(index=False))
    planted = out[out.table.str.startswith("planted")]
    print(f"planted leak caught at {(planted.result == 'caught').sum()} of {len(planted)} cutoffs")
    sys.exit(1 if failed or (planted.result != "caught").any() else 0)


if __name__ == "__main__":
    main()
