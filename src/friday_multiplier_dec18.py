"""Friday-to-weekend multiplier forecasts for the Dec 18-20 bets
(copy of friday_multiplier.py, adapted).

Weekend gross = Friday x multiplier, multiplier = (Fri + Sat + Sun) / Fri of
comparable films. All Fridays here INCLUDE Thursday previews (Box Office Mojo's
convention, and The Numbers' Friday entry: its running total on Friday equals
the Friday figure, so previews are inside it).

Friday scenarios per film (2):
  - Box Office Mojo Friday, typed in by hand ("BOM $180M", "BOM $40M")
  - The Numbers Friday, read from the newest JSON in bets/dec18/thenumbers/
    (saved by src/fetch_thenumbers.py; no API call here)
  Friday error (log-sd): 0.10 if the figure is a rounded estimate, 0.05 if it
  looks exact. Rounded = flagged revenue_estimated by The Numbers, or a whole
  multiple of $100K. The same rule is applied to the BOM figures.
Comparable-film scenarios per film (2), Friday openers in data/processed/bom_daily.csv,
2020-21 excluded, wide = 1,500+ theaters:
  Avengers: wide openers with a Friday of $60M+ ; December openers with a $60M+ Friday
  Dune    : wide openers with a $25-60M Friday ; Warner Bros. or Legendary openers
            with a $25-60M Friday (Legendary from the team's TMDB production_companies,
            matched on IMDb id, since BOM lists only the distributor)
So each film has 2 x 2 = 4 scenarios. The combined event (Avengers + Dune) pairs
them: same Friday source, broad comps with broad, narrow with narrow -> 4
combined scenarios. The two films are drawn independently (different seeds).
Usage : python src/friday_multiplier_dec18.py   (after src/fetch_dec18.py and
                                                 src/fetch_thenumbers.py)
Output: bets/dec18/fm_comps.csv (one row per comparable film)
        bets/dec18/fm_brackets.csv (bracket probabilities for all six events)
"""
import glob
import json

import numpy as np
import pandas as pd

from common import PROCESSED, ROOT, TEAM

OUT = ROOT / "bets" / "dec18"
TN_DIR = OUT / "thenumbers"
N_SIMS, SEED = 200_000, 0
FRIDAY = "2026-12-18"

# --- typed in by hand: Box Office Mojo Friday Dec 18 (incl. Thursday previews), read Dec 19
BOM_FRIDAY = {"avengers": 180e6, "dune": 40e6}
TN_PATH = {"avengers": "Avengers-Doomsday-(2026)", "dune": "Dune-Part-Three-(2026)"}
ERR_ROUNDED, ERR_EXACT = 0.10, 0.05
FILM_EVENTS = {"avengers": ["avengers_opening", "avengers_opening_tight", "avengers_opening_high"],
               "dune": ["dune_opening", "dune_opening_tight"]}


def looks_rounded(x, flagged=False):
    return bool(flagged) or x % 100_000 == 0


def fridays(film):
    """{scenario name: (Friday gross, log-sd error)} for one film."""
    out = {}
    b = BOM_FRIDAY[film]
    out[f"BOM ${b / 1e6:.0f}M"] = (b, ERR_ROUNDED if looks_rounded(b) else ERR_EXACT)
    files = sorted(glob.glob(str(TN_DIR / f"{TN_PATH[film]}_domestic_*Z.json")))
    if not files:
        print(f"  !! no The Numbers JSON for {film}: run src/fetch_thenumbers.py")
        return out
    e = [x for x in json.load(open(files[-1]))["data"]["chart_entries"]
         if x["chart_date"] == FRIDAY and x["chart_type"] == "Daily"]
    if not e:
        print(f"  !! The Numbers has no Friday entry for {film} in {files[-1]}")
        return out
    e = e[0]
    rounded = looks_rounded(e["revenue"], e.get("revenue_estimated"))
    out[f"TN ${e['revenue'] / 1e6:.1f}M{' est.' if rounded else ''}"] = (
        e["revenue"], ERR_ROUNDED if rounded else ERR_EXACT)
    return out


def multipliers():
    d = pd.read_csv(PROCESSED / "bom_daily.csv", parse_dates=["date"])
    extra = OUT / "bom_daily_dec18.csv"
    if extra.exists():
        e = pd.read_csv(extra, parse_dates=["date"])
        d = pd.concat([d[~d.release_id.isin(e.release_id)], e[d.columns]])
    rel = pd.read_csv(PROCESSED / "bom_releases.csv").set_index("release_id")
    p = d.pivot_table(index="release_id", columns="day_in_release", values="daily_gross")
    first = d[d.day_in_release == 1].set_index("release_id")[["date", "dow", "theaters"]]
    f = first[first.dow == "Fri"].join(rel[["title", "distributor", "imdb_id"]])
    g = p.reindex(f.index)
    f["w1_fri"] = g[1]
    f["w1"] = g[[1, 2, 3]].sum(axis=1, min_count=3)
    f["w1_x"] = f.w1 / f.w1_fri
    tm = pd.read_csv(TEAM / "tmdb_movies.csv", usecols=["imdb_id", "production_companies"])
    leg = set(tm[tm.production_companies.str.contains("Legendary", na=False)].imdb_id)
    f["legendary"] = f.imdb_id.isin(leg)
    f["year"], f["month"] = f.date.dt.year, f.date.dt.month
    return f[~f.year.isin([2020, 2021])]


def groups(f):
    wide = f[(f.theaters >= 1500) & f.w1_x.notna()]
    big = wide[wide.w1_fri >= 60e6]
    mid = wide[(wide.w1_fri >= 25e6) & (wide.w1_fri < 60e6)]
    return {
        "avengers": {"wide $60M+ Fri": big, "December $60M+ Fri": big[big.month == 12]},
        "dune": {"wide $25-60M Fri": mid,
                 "WB/Legendary $25-60M Fri": mid[mid.distributor.str.contains("Warner", na=False)
                                                 | mid.legendary]},
    }


def simulate(fri, fri_err, log_mult_mu, log_mult_sd, rng):
    """Monte Carlo weekend gross ($M): Friday x multiplier, both log-normal."""
    fr = fri * np.exp(rng.normal(0, fri_err, N_SIMS))
    return fr * np.exp(rng.normal(log_mult_mu, log_mult_sd, N_SIMS)) / 1e6


def ladder():
    path = sorted(glob.glob(str(OUT / "pm_ladders_*.csv")))[-1]
    l = pd.read_csv(path)
    l["mid"] = (l.book_bid.fillna(0) + l.book_ask.fillna(l.book_bid)) / 2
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


def summarize(sims):
    for k, v in sims.items():
        print(f"  {k:58s} median ${np.median(v):6.1f}M  80% range "
              f"${np.percentile(v, 10):.1f}-{np.percentile(v, 90):.1f}M")


def main():
    f = multipliers()
    G = groups(f)
    comp_rows = []
    print("=== Comparable films: weekend / Friday multipliers (Friday incl. previews)")
    for film, gs in G.items():
        for name, g in gs.items():
            x = np.log(g.w1_x)
            print(f"  {film:8s} {name:26s} n={len(g):4d}  median {g.w1_x.median():.2f}x  "
                  f"mean {np.exp(x.mean()):.2f}x  log-sd {x.std():.3f}")
            comp_rows.append(g.assign(film=film, group=name)[
                ["film", "group", "title", "date", "distributor", "legendary", "theaters",
                 "w1_fri", "w1", "w1_x"]])
    comps = pd.concat(comp_rows)
    comps.to_csv(OUT / "fm_comps.csv", index=False)
    print("\nAvengers comps (December, $60M+ Friday):")
    print(G["avengers"]["December $60M+ Fri"][["title", "date", "w1_fri", "w1_x"]]
          .round(3).to_string(index=False))

    lad, lpath = ladder()
    print(f"\nlive ladder: {lpath}")
    film_sims = {}
    for film, seed in [("avengers", SEED), ("dune", SEED + 1)]:   # independent draws per film
        rng = np.random.default_rng(seed)
        fr = fridays(film)
        print(f"\n=== {film}: Friday scenarios {{name: (gross, error log-sd)}} = {fr}")
        sims = {}
        for gname, g in G[film].items():
            x = np.log(g.w1_x)
            for fname, (fri, err) in fr.items():
                sims[f"{gname} | {fname}"] = simulate(fri, err, x.mean(), x.std(), rng)
        summarize(sims)
        film_sims[film] = sims

    # combined: pair Avengers and Dune scenarios with the same Friday source and
    # the same comp breadth (broad with broad, narrow with narrow)
    combined = {}
    av, du = list(film_sims["avengers"].items()), list(film_sims["dune"].items())
    for (an, a), (dn, d) in zip(av, du):
        breadth = "broad comps" if an.startswith("wide") else "narrow comps"
        source = an.split(" | ")[1].split()[0]
        combined[f"combined | {breadth} | {source}"] = a + d
    print("\n=== combined (Avengers + Dune); pairs:")
    for (an, _), (dn, _) in zip(av, du):
        print(f"  {an}  +  {dn}")
    summarize(combined)

    out = []
    for film, events in FILM_EVENTS.items():
        for ev in events:
            out.append(bracket_probs(film_sims[film], lad[lad.event == ev]).assign(event=ev))
    out.append(bracket_probs(combined, lad[lad.event == "combined_opening"])
               .assign(event="combined_opening"))
    fm = pd.concat(out)
    fm.to_csv(OUT / "fm_brackets.csv", index=False)
    for ev, t in fm.groupby("event", sort=False):
        print(f"\n--- {ev}")
        print(t.dropna(axis=1, how="all").drop(columns="event").to_string(index=False))


if __name__ == "__main__":
    main()
