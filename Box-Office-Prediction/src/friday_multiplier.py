"""Stage 2: Friday-to-weekend multiplier forecasts for the Dec 11-13 bets.

Idea: we bet on Friday evening, when a Friday estimate exists. Weekend gross =
Friday x multiplier, where multiplier = (Fri + Sat + Sun) / Fri. Box Office
Mojo's Friday includes Thursday previews, the same convention as the trade
Friday estimates we use. The multiplier is much more stable than the gross,
so its spread across comparable films gives the forecast distribution.

Comparable films (all from data/processed/bom_daily.csv, Friday openers only,
2020-21 excluded):
  Zero A.D. opening   : Angel Studios openers (primary), December 1-20 openers,
                        all wide openers (>= 1,500 theaters)
  Hunger Games week 4 : films opening Nov 19-23 (same calendar: weekend 2 is
                        Thanksgiving, weekend 4 is the 2nd weekend of December);
                        forecast = this film's own weekend-3 multiplier + the
                        comparables' change from weekend 3 to weekend 4

ASSUMED inputs (typed in below, printed with every run): the Friday estimates
and their error. Everything else is computed from downloaded data.
Usage : python src/friday_multiplier.py
Output: data/dec11/fm_comps.csv (one row per comparable film)
        data/dec11/fm_brackets.csv (bracket probabilities vs live market)
"""
import glob

import numpy as np
import pandas as pd

from common import PROCESSED, ROOT

OUT = ROOT / "data" / "dec11"
N_SIMS, SEED = 200_000, 0

# --- ASSUMED: Friday estimates reported Fri Dec 11 (Deadline / Angel / Box Office Watch)
ZERO_FRIDAY = {"Deadline $5.0M": 5.0e6, "Angel $5.5M": 5.5e6}
ZERO_FRI_ERR = 0.08      # log-sd of a studio Friday estimate vs the final Friday (assumed)
ZERO_EARLY_ACCESS = 0.9e6  # early-access gross inside the Friday estimate; scenario where
                           # the resolution source leaves it out of the 3-day weekend
HG_FRIDAY = {"Deadline ~$3.5M": 3.5e6}
HG_FRI_ERR = 0.05        # established holdover: estimates are closer (assumed)
HG_RID = "rl2490269697"


def multipliers():
    d = pd.read_csv(PROCESSED / "bom_daily.csv", parse_dates=["date"])
    extra = OUT / "bom_daily_dec11.csv"                      # fresher HG dailies
    if extra.exists():
        e = pd.read_csv(extra, parse_dates=["date"])
        d = pd.concat([d[~d.release_id.isin(e.release_id)], e[d.columns]])
    rel = pd.read_csv(PROCESSED / "bom_releases.csv").set_index("release_id")
    p = d.pivot_table(index="release_id", columns="day_in_release", values="daily_gross")
    first = d[d.day_in_release == 1].set_index("release_id")[["date", "dow", "theaters"]]
    f = first[first.dow == "Fri"].join(rel[["title", "distributor", "genres", "mpa"]])
    for k, days in {"w1": (1, 2, 3), "w3": (15, 16, 17), "w4": (22, 23, 24)}.items():
        g = p.reindex(f.index)
        f[f"{k}_fri"] = g[days[0]]
        f[k] = g[list(days)].sum(axis=1, min_count=3)
        f[f"{k}_x"] = f[k] / f[f"{k}_fri"]
    f["year"], f["md"] = f.date.dt.year, f.date.dt.strftime("%m-%d")
    return f[~f.year.isin([2020, 2021])]


def groups(f):
    wide = f[(f.theaters >= 1500) & f.w1_x.notna()]
    g = {
        "zero: Angel Studios openers": wide[wide.distributor.str.contains("Angel", na=False)],
        "zero: December 1-20 openers": wide[(wide.md >= "12-01") & (wide.md <= "12-20")],
        "zero: all wide openers": wide,
    }
    hg = f[(f.md >= "11-19") & (f.md <= "11-23") & (f.theaters >= 2500) & f.w4_x.notna()
           & (f.index != HG_RID)]
    g["hg: Nov 19-23 openers, weekend 4"] = hg
    return g


def simulate(fridays, fri_err, log_mult_mu, log_mult_sd, minus=0.0, seed=SEED):
    """Monte Carlo weekend gross ($M): Friday x multiplier, both log-normal."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, fri in fridays.items():
        fr = fri * np.exp(rng.normal(0, fri_err, N_SIMS))
        out[name] = (fr * np.exp(rng.normal(log_mult_mu, log_mult_sd, N_SIMS)) - minus) / 1e6
    return out


def ladder():
    path = sorted(glob.glob(str(OUT / "pm_ladders_*.csv")))[-1]
    l = pd.read_csv(path)
    l["mid"] = (l.book_bid.fillna(0) + l.book_ask) / 2
    l["market_norm"] = l.mid / l.groupby("event").mid.transform("sum")
    return l, path


def bracket_probs(sims, lad):
    rows = []
    for r in lad.itertuples():
        lo = -np.inf if pd.isna(r.low_m) else r.low_m
        hi = np.inf if pd.isna(r.high_m) else r.high_m
        row = {"bracket": r.bracket, "bid": r.book_bid, "ask": r.book_ask,
               "market_norm": round(r.market_norm, 3)}
        for name, s in sims.items():
            # rules: a value exactly on a boundary resolves to the higher bracket
            row[name] = round(float(np.mean((s >= lo) & (s < hi))), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    f = multipliers()
    G = groups(f)
    comp_rows = []
    print("=== Comparable films: weekend / Friday multipliers")
    for name, g in G.items():
        col = "w4_x" if name.startswith("hg") else "w1_x"
        x = np.log(g[col])
        print(f"  {name:38s} n={len(g):4d}  median {g[col].median():.2f}x  "
              f"mean {np.exp(x.mean()):.2f}x  log-sd {x.std():.3f}")
        comp_rows.append(g.assign(group=name)[["group", "title", "date", "distributor", "w1_fri",
                                                "w1", "w1_x", "w3_x", "w4_fri", "w4", "w4_x"]])
    pd.concat(comp_rows).to_csv(OUT / "fm_comps.csv", index=False)

    lad, lpath = ladder()
    print(f"\nlive ladder: {lpath}")
    out = []

    # --- Zero A.D.: primary = Angel openers; alternatives shown for comparison
    print(f"\n=== Zero A.D. opening (ASSUMED Friday estimates {ZERO_FRIDAY}, "
          f"estimate error log-sd {ZERO_FRI_ERR})")
    sims = {}
    for gname, short in [("zero: Angel Studios openers", "Angel"),
                         ("zero: December 1-20 openers", "Dec"), ("zero: all wide openers", "all")]:
        x = np.log(G[gname].w1_x)
        for k, v in simulate(ZERO_FRIDAY, ZERO_FRI_ERR, x.mean(), x.std()).items():
            sims[f"{short} | {k}"] = v
    x = np.log(G["zero: Angel Studios openers"].w1_x)
    for k, v in simulate(ZERO_FRIDAY, ZERO_FRI_ERR, x.mean(), x.std(),
                         minus=ZERO_EARLY_ACCESS).items():
        sims[f"Angel, early access excluded | {k}"] = v
    for k, v in sims.items():
        print(f"  {k:48s} median ${np.median(v):5.1f}M  80% range "
              f"${np.percentile(v, 10):.1f}-{np.percentile(v, 90):.1f}M")
    t = bracket_probs(sims, lad[lad.event == "zero_ad_opening"])
    print(t.to_string(index=False))
    out.append(t.assign(event="zero_ad_opening"))

    # --- Hunger Games week 4: own week-3 multiplier + comparables' change
    hgc = G["hg: Nov 19-23 openers, weekend 4"]
    chg = np.log(hgc.w4_x / hgc.w3_x)
    own = f.loc[HG_RID]
    mu = np.log(own.w3_x) + chg.mean()
    print(f"\n=== Hunger Games weekend 4 (ASSUMED Friday {HG_FRIDAY}, error log-sd {HG_FRI_ERR})")
    print(f"  own weekend-3 multiplier {own.w3_x:.3f}x; comparables' change w3->w4: "
          f"mean {np.exp(chg.mean()):.3f}x, log-sd {chg.std():.3f} (n={len(hgc)})")
    print(hgc.assign(change=hgc.w4_x - hgc.w3_x)[["title", "w3_x", "w4_x", "change"]]
          .round(3).to_string(index=False))
    sims = simulate(HG_FRIDAY, HG_FRI_ERR, mu, chg.std())
    # cross-check: the comparables' own w4 multipliers, ignoring HG's history
    xw = np.log(hgc.w4_x)
    sims.update({f"comps' w4 multiplier only | {k}": v
                 for k, v in simulate(HG_FRIDAY, HG_FRI_ERR, xw.mean(), xw.std()).items()})
    for k, v in sims.items():
        print(f"  {k:48s} median ${np.median(v):5.2f}M  80% range "
              f"${np.percentile(v, 10):.2f}-{np.percentile(v, 90):.2f}M")
    t = bracket_probs(sims, lad[lad.event == "hg_weekend_4"])
    print(t.to_string(index=False))
    out.append(t.assign(event="hg_weekend_4"))
    pd.concat(out).to_csv(OUT / "fm_brackets.csv", index=False)


if __name__ == "__main__":
    main()
