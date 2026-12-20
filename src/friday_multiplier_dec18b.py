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
 (c) Deadline Saturday projection (Avengers $370M+, Dune $80-85M -> 82.5), log-normal
     (log10 units). The bias and sd depend on where the market sits (step 2.5,
     bets/dec18b/dvm_films.csv: one ladder per film, closed-bracket medians):
       live market median (newest ladder) below Deadline -> the "below" group's bias
         shrunk halfway toward the overall step-1 bias (+0.0169; only 13 films), and
         sd = max(group sd, overall step-1 sd 0.0268)
       otherwise -> the "above" group's bias and sd
     Overall step-1 figures: src/deadline_projections.py ($50M+ projections).
     Also written: c with sd 0.03 / 0.04 / 0.06 (same centre) for the sensitivity check.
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


def market_groups():
    """log10(actual / Deadline) by where the Sat 7 PM market median sat (step 2.5)."""
    F = pd.read_csv(OUT / "dvm_films.csv")
    F = F.sort_values("n_brackets", ascending=False).drop_duplicates("film")   # one ladder per film
    F = F[F.median_note.isna() & F.market_vs_deadline.isin(["below", "above"])]
    F["err"] = np.log10(F.actual / F.deadline_proj)
    return {k: (g.err.mean(), g.err.std(), len(g)) for k, g in F.groupby("market_vs_deadline")}


def live_median(g):
    """Median of the live bracket distribution (normalized mids), linear within a bracket."""
    g = g.sort_values("low_m", na_position="first")
    cum = 0.0
    for r in g.itertuples():
        if cum + r.market_norm >= 0.5:
            if pd.isna(r.low_m) or pd.isna(r.high_m):
                return r.high_m if pd.isna(r.low_m) else r.low_m
            return r.low_m + (0.5 - cum) / r.market_norm * (r.high_m - r.low_m)
        cum += r.market_norm
    return np.nan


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
    print(f"\n=== Deadline Saturday error (log10 actual/projection), overall: bias {bias:+.4f} "
          f"(x{10 ** bias:.3f}), sd {sd:.4f} [{why}]")
    G = market_groups()
    for k, (b, s, n) in G.items():
        print(f"  market {k} Deadline at Sat 7 PM: n={n}, bias {b:+.4f} (x{10 ** b:.3f}), sd {s:.4f}")
    b_below = (G["below"][0] + bias) / 2                 # shrink halfway to the overall bias
    s_below = max(G["below"][1], sd)
    print(f"  'below' branch after shrinkage: bias {b_below:+.4f} (x{10 ** b_below:.3f}), sd {s_below:.4f}; "
          f"'above' branch: bias {G['above'][0]:+.4f} (x{10 ** G['above'][0]:.3f}), sd {G['above'][1]:.4f}")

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
        med = live_median(lad[lad.event == F["event"]])
        branch = "below" if med < F["deadline"] else "above"
        c_bias, c_sd = (b_below, s_below) if branch == "below" else G["above"][:2]
        centre = F["deadline"] * 10 ** c_bias
        sims["c"] = centre * 10 ** (c_sd * z)
        for s in C_SENS:
            sims[f"c_sd{s}"] = centre * 10 ** (s * z)
        print(f"\n=== {film}: Friday ${fri:.0f}M incl. previews ${prev:.1f}M ({prev / fri:.0%}; "
              f"{src.split('/')[-1]}); Friday-only ${fri - prev:.1f}M")
        print(f"  (b) franchise comps: {', '.join(fr.title)} -> mean {np.exp(lf.mean()):.3f}x, "
              f"log-sd {sd_b:.3f}{'' if len(fr) >= 2 else ' (borrowed from (a): n=1)'}")
        print(f"  (c) live market median ${med:.1f}M is {branch.upper()} Deadline's ${F['deadline']}M -> "
              f"'{branch}' branch: centre ${F['deadline']}M x {10 ** c_bias:.3f} = ${centre:.1f}M, "
              f"sd {c_sd:.4f} log10")
        scen.append({"film": film, "scenario": "c_branch", "median": centre, "p10": np.nan,
                     "p90": np.nan, "note": f"{branch}; live market median {med:.2f}; "
                     f"bias {c_bias:+.4f}; sd {c_sd:.4f}"})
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
