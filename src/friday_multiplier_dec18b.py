"""Preview-adjusted forecasts for the Dec 18-20 openings, version b
(copy of friday_multiplier_dec18.py, rebuilt around Thursday previews).

Why: preview money is a one-off; it does not repeat on Saturday/Sunday. Doomsday's
$75M previews are 42% of its $180M Friday and Dune's $20M are 50% of $40M, far
above typical comps, so an all-in Friday multiplier overstates both weekends.

Scenarios per film (all in $M, 200,000 Monte Carlo draws):
 (a) preview-adjusted comps: 18 big openers from The Numbers /domestic
     (bets/dec18b/thenumbers/; 16 found: no working path for Infinity War or The Batman).
     Friday-only multiplier
     m = (3-day - previews) / (Friday - previews), Friday and 3-day incl. previews.
     Forecast = previews + (Friday - previews) x m, m log-normal (comps' log mean/sd),
     Friday-only sales with 10% (log-sd 0.10) error.
 (b) franchise only: same method with Endgame / Infinity War / Age of Ultron for
     Avengers and Dune: Part Two for Dune. Dune has n=1, so its spread is borrowed
     from (a) (no spread can be estimated from one film).
 (c) Deadline Saturday projection (Avengers $370M+, Dune $80-85M -> 82.5), log-normal,
     centre shifted by the bias measured in src/deadline_projections.py, sd from the
     same file: the $50M+ projections if n >= 10, otherwise 0.04 (log10 units).
     Also written: c with sd 0.03 / 0.04 / 0.06 for the sensitivity check.
Friday (incl. previews): $180M Avengers, $40M Dune (Deadline / Box Office Mojo /
The Numbers all agree). Previews: The Numbers JSON in bets/dec18/thenumbers/.
Usage : python src/friday_multiplier_dec18b.py  (after src/fetch_dec18b.py and
                                                 src/deadline_projections.py parse)
Output: bets/dec18b/fm_comps.csv, bets/dec18b/fm_scenarios.csv, bets/dec18b/fm_brackets.csv
"""
import glob
import json

import numpy as np
import pandas as pd

from common import PROCESSED, ROOT

OUT = ROOT / "bets" / "dec18b"
TN_NOW = ROOT / "bets" / "dec18" / "thenumbers"       # Dec 19 pull for the two films
N_SIMS, SEED = 200_000, 0
FRI_ONLY_ERR = 0.10                                    # log-sd on Friday-only sales
FILMS = {
    "avengers": {"event": "avengers_opening", "friday": 180.0, "tn": "Avengers-Doomsday-(2026)",
                 "deadline": 370.0,
                 "franchise": ["Avengers: Endgame", "Avengers: Infinity War", "Avengers: Age of Ultron"]},  # IW missing
    "dune": {"event": "dune_opening", "friday": 40.0, "tn": "Dune-Part-Three-(2026)",
             "deadline": 82.5, "franchise": ["Dune: Part Two"]},
}
C_SD_DEFAULT, C_SD_MIN_N, C_SENS = 0.04, 10, [0.03, 0.04, 0.06]


def tn_entries(path):
    return pd.DataFrame(json.load(open(path))["data"]["chart_entries"])


def previews_now(film):
    f = sorted(glob.glob(str(TN_NOW / f"{FILMS[film]['tn']}_domestic_*Z.json")))[-1]
    e = tn_entries(f)
    return float(e.loc[e.chart_type == "Previews", "revenue"].iloc[0]) / 1e6, f


def comps():
    from fetch_dec18b import TN_COMPS
    rows = []
    for title, path in TN_COMPS.items():
        f = OUT / "thenumbers" / f"{path}_domestic.json"
        if not f.exists():
            print(f"  !! missing {f.name}")
            continue
        e = tn_entries(f)
        prev = e.loc[e.chart_type == "Previews", "revenue"]
        daily = e[e.chart_type == "Daily"].sort_values("chart_date")
        if prev.empty or len(daily) < 3:
            print(f"  !! {title}: previews {'missing' if prev.empty else 'ok'}, {len(daily)} daily rows")
            continue
        d = daily.set_index("days_in_release")
        # Friday 'Daily' row includes previews (e.g. Force Awakens $119.1M incl. $57M);
        # 3-day = the 'Weekend' row starting on the opening Friday (= Fri+Sat+Sun)
        fri_incl = float(d.loc[1, "revenue"])
        wk = e[(e.chart_type == "Weekend") & (e.chart_date == d.loc[1, "chart_date"])]
        three = float(wk.revenue.iloc[0]) if len(wk) else float(d.loc[[1, 2, 3], "revenue"].sum())
        p = float(prev.iloc[0])
        rows.append({"title": title, "release": d.loc[1, "chart_date"], "previews_m": p / 1e6,
                     "friday_incl_m": fri_incl / 1e6, "three_day_m": three / 1e6,
                     "preview_share": p / fri_incl,
                     "fri_only_mult": (three - p) / (fri_incl - p),
                     "allin_mult": three / fri_incl, "first_day": d.loc[1, "chart_date"],
                     "third_day": d.loc[3, "chart_date"], "file": f.name})
    return pd.DataFrame(rows)


def deadline_error():
    E = pd.read_csv(PROCESSED / "deadline_saturday_errors.csv")
    E = E[E.in_stats]          # step-1 rule: wide, chart line, BOM actual, not a holiday weekend
    big = E[E.projection >= 50]
    if len(big) >= C_SD_MIN_N:
        return big.log10_err.mean(), big.log10_err.std(), f"$50M+ projections, n={len(big)}"
    return E.log10_err.mean(), C_SD_DEFAULT, (f"$50M+ n={len(big)} < {C_SD_MIN_N}: sd {C_SD_DEFAULT}, "
                                             f"bias from all wide openers (n={len(E)})")


def sim_preview(fri, prev, mu, sd, rng):
    fo = (fri - prev) * np.exp(rng.normal(0, FRI_ONLY_ERR, N_SIMS))
    return prev + fo * np.exp(rng.normal(mu, sd, N_SIMS))


def bracket_probs(sims, lad):
    rows = []
    for r in lad.itertuples():
        lo = -np.inf if pd.isna(r.low_m) else r.low_m
        hi = np.inf if pd.isna(r.high_m) else r.high_m
        row = {"bracket": r.bracket, "low_m": r.low_m, "bid": r.book_bid, "ask": r.book_ask,
               "no_ask": r.no_ask, "market_norm": round(r.market_norm, 4)}
        for name, s in sims.items():
            # rules: a value exactly on a boundary resolves to the higher bracket
            row[name] = round(float(np.mean((s >= lo) & (s < hi))), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    C = comps()
    C.to_csv(OUT / "fm_comps.csv", index=False)
    print("=== The Numbers comps: Friday-only multiplier = (3-day - previews) / (Friday - previews)")
    print(C[["title", "release", "previews_m", "friday_incl_m", "three_day_m", "preview_share",
             "fri_only_mult", "allin_mult"]].round(3).to_string(index=False))
    la = np.log(C.fri_only_mult)
    print(f"  all comps n={len(C)}: mean {np.exp(la.mean()):.3f}x, log-sd {la.std():.3f}")

    bias, sd, why = deadline_error()
    print(f"\n=== Deadline Saturday error (log10 actual/projection): bias {bias:+.4f} "
          f"(x{10 ** bias:.3f}), sd {sd:.4f} [{why}]")

    lpath = sorted(glob.glob(str(OUT / "pm_ladders_*.csv")))[-1]
    lad = pd.read_csv(lpath)
    lad["mid"] = (lad.book_bid.fillna(0) + lad.book_ask.fillna(lad.book_bid)) / 2
    lad["market_norm"] = lad.mid / lad.groupby("event").mid.transform("sum")
    print(f"\nlive ladder: {lpath}")

    out, scen = [], []
    for i, (film, F) in enumerate(FILMS.items()):
        rng = np.random.default_rng(SEED + i)
        prev, src = previews_now(film)
        fri = F["friday"]
        fr = C[C.title.isin(F["franchise"])]
        lf = np.log(fr.fri_only_mult)
        sd_b = lf.std() if len(fr) >= 2 else la.std()
        sims = {
            "a": sim_preview(fri, prev, la.mean(), la.std(), rng),
            "b": sim_preview(fri, prev, lf.mean(), sd_b, rng),
        }
        z = rng.normal(0, 1, N_SIMS)
        centre = F["deadline"] * 10 ** bias
        sims["c"] = centre * 10 ** (sd * z)
        for s in C_SENS:
            sims[f"c_sd{s}"] = centre * 10 ** (s * z)
        print(f"\n=== {film}: Friday ${fri:.0f}M incl. previews ${prev:.1f}M ({prev / fri:.0%}; "
              f"{src.split('/')[-1]}); Friday-only ${fri - prev:.1f}M")
        print(f"  (b) franchise comps: {', '.join(fr.title)} -> mean {np.exp(lf.mean()):.3f}x, "
              f"log-sd {sd_b:.3f}{'' if len(fr) >= 2 else ' (borrowed from (a): n=1)'}")
        print(f"  (c) Deadline ${F['deadline']}M x {10 ** bias:.3f} = centre ${centre:.1f}M, sd {sd:.4f} log10")
        for k, v in sims.items():
            scen.append({"film": film, "scenario": k, "median": np.median(v),
                         "p10": np.percentile(v, 10), "p90": np.percentile(v, 90)})
            print(f"  {k:9s} median ${np.median(v):6.1f}M  80% range "
                  f"${np.percentile(v, 10):.1f}-{np.percentile(v, 90):.1f}M")
        out.append(bracket_probs(sims, lad[lad.event == F["event"]]).assign(event=F["event"]))
    pd.DataFrame(scen).round(2).to_csv(OUT / "fm_scenarios.csv", index=False)
    pd.concat(out).to_csv(OUT / "fm_brackets.csv", index=False)


if __name__ == "__main__":
    main()
