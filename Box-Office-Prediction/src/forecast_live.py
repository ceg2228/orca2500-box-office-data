"""Live forecasts for our betting events, compared with current Polymarket prices.

  python src/forecast_live.py            # all events below
Re-run on the day you place a bet: it re-downloads live prices, Wikipedia views
and the latest Box Office Mojo daily figures.

What is MEASURED (downloaded) vs ASSUMED (typed below, printed with every run):
- measured: market prices, franchise / director track record, Wikipedia views,
  Godzilla Minus Zero's daily grosses to date
- assumed : opening theater count (studios announce it ~2 days before release),
  MPA rating and genres (copied from the previous film in the franchise)
"""
import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from common import PROCESSED, ROOT, get_json
from features import CATEGORICAL, NUMERIC, features, load_history, weekend_pairs
from models import (DROP_CATEGORICAL, DROP_NUMERIC, DROP_TARGET, OPENING_HALF_LIFE,
                    OPENING_MIN_THEATERS, OPENING_TARGET, LogNormalModel, bracket_prob)

GAMMA = "https://gamma-api.polymarket.com/events"
PV = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
      "all-access/user/{a}/daily/{s}/{e}")
OPEN_NUM = [c for c in NUMERIC if c != "year_trend"] + ["log_theaters_sq"]

# --- upcoming openings ------------------------------------------------------
# imdb / wikipedia from Wikidata (Q124714245, Q113244839). Director from Wikidata.
OPENINGS = [
    {"slug": "dune-part-three-opening-weekend-box-office", "title": "Dune: Part Three",
     "imdb_id": "tt31378509", "wiki": "Dune:_Part_Three", "release_date": "2026-12-18",
     "director": "Denis Villeneuve", "prev_title": "Dune: Part Two",
     "ASSUMED_theaters": [3800, 4071, 4300],   # 4,071 = Dune: Part Two's opening count
     "n_competitors": 1},                      # Avengers: Doomsday, same day
    {"slug": "avengers-doomsday-opening-weekend-box-office", "title": "Avengers: Doomsday",
     "imdb_id": "tt21357150", "wiki": "Avengers:_Doomsday", "release_date": "2026-12-18",
     "director": "Anthony Russo, Joe Russo", "prev_title": "Avengers: Endgame",
     "ASSUMED_theaters": [4400, 4662, 4800],   # 4,662 = Endgame's opening count
     "n_competitors": 1},
]


def live_ladder(slug):
    ev = get_json(GAMMA, "polymarket/live", params={"slug": slug}, refresh=True)[0]
    rows = []
    for m in ev["markets"]:
        from fetch_polymarket import parse_bracket
        lo, hi = parse_bracket(m["groupItemTitle"])
        bid, ask = m.get("bestBid"), m.get("bestAsk")
        rows.append({"bracket": m["groupItemTitle"], "low_m": lo, "high_m": hi,
                     "bid": bid, "ask": ask,
                     "mid": (float(bid or 0) + float(ask)) / 2 if ask is not None else None})
    df = pd.DataFrame(rows)
    df["market_norm"] = df.mid / df.mid.sum()
    return df, datetime.now(timezone.utc).isoformat(timespec="minutes")


def wiki_views(article, end_day, days=7):
    """Sum of user pageviews for the `days` days ending end_day (inclusive).
    None if the download failed or a day is missing (see data/raw/fetch_log.csv)."""
    s = (end_day - timedelta(days=days - 1)).strftime("%Y%m%d")
    data = get_json(PV.format(a=article, s=s, e=end_day.strftime("%Y%m%d")), "wiki_live", refresh=True)
    items = (data or {}).get("items", [])
    return sum(i["views"] for i in items) if len(items) == days else None


def latest_wiki_window(article, last_day, max_back=3):
    """Wikimedia publishes a day's views a few hours after midnight UTC, so
    yesterday may not exist yet: step back up to max_back days.
    Returns (views in 7 days, views in the 28 days before those, last day used)."""
    for back in range(max_back + 1):
        d = last_day - timedelta(days=back)
        v7 = wiki_views(article, d)
        if v7:
            return v7, wiki_views(article, d - timedelta(days=28), days=28), d
    return None, None, None


def opening_forecasts(F):
    train = F[~F.is_rerelease & F.log_open.notna() & (F.opening_theaters_chart >= OPENING_MIN_THEATERS)]
    model = LogNormalModel(OPEN_NUM, CATEGORICAL, OPENING_TARGET, sigma_by="log_theaters",
                           half_life_years=OPENING_HALF_LIFE, date_col="release_date").fit(train)
    today = date.today()
    for o in OPENINGS:
        rel = pd.Timestamp(o["release_date"])
        prev = F[F.title == o["prev_title"]].iloc[0]
        # Wikipedia: views in the 7 days before release. Before then, the latest 7
        # complete days are used and flagged: views rise as release nears, so an
        # early run understates interest.
        last_day = min(rel.date() - timedelta(days=1), today - timedelta(days=1))
        v7, v_base, used_day = latest_wiki_window(o["wiki"], last_day)
        early = used_day is None or used_day < rel.date() - timedelta(days=1)
        ladder, quoted = live_ladder(o["slug"])
        print(f"\n=== {o['title']} opening ({o['release_date']}) — market quoted {quoted} UTC")
        if v7:
            wiki_txt = f"Wikipedia views in the 7 days to {used_day} = {v7:,}"
        else:
            wiki_txt = ("Wikipedia views UNAVAILABLE (download failed; see data/raw/fetch_log.csv) "
                        "-> forecast runs with Wikipedia treated as missing")
        print(f"  measured : previous installment {o['prev_title']} opened "
              f"${prev.target_opening_gross/1e6:.1f}M; {wiki_txt}"
              + ("  [EARLY: release-week views not available yet]" if early and v7 else ""))
        results = {}
        for th in o["ASSUMED_theaters"]:
            row = pd.DataFrame([{
                "log_theaters": np.log10(th), "log_theaters_sq": (np.log10(th) - 3.5) ** 2,
                "log_budget": np.nan, "budget_missing": 1,
                "log_wiki_d7": np.log10(v7) if v7 else np.nan,
                "log_wiki_growth": np.log10(v7) - np.log10(v_base / 4) if v7 and v_base else np.nan,
                "wiki_missing": int(not v7),
                "franchise_prev_log_open": np.log10(prev.target_opening_gross), "franchise_prev_missing": 0,
                "is_sequel_kw": 1, "is_franchise": 1,
                "director_prev_log_open": F.loc[F.director.fillna("").str.contains(
                    o["director"].split(",")[0]) & F.log_open.notna(), "log_open"].mean(),
                "director_prev_missing": 0,
                "cast_prev_log_open": np.nan, "cast_prev_missing": 1,
                "holiday_weekend": 0, "covid_era": 0, "n_competitors": o["n_competitors"],
                "year_trend": rel.year - 2015, "runtime": prev.runtime, "english": 1,
                "month": str(rel.month), "rating": prev.rating,
                **{c: prev[c] for c in NUMERIC if c.startswith("g_")},
            }])
            mu, sig = model.predict(row)
            results[th] = [bracket_prob(model, mu[0], sig[0], r.low_m, r.high_m)
                           for r in ladder.itertuples()]
            print(f"  ASSUMED {th:,} theaters, rating {prev.rating}: model median "
                  f"${10**mu[0]/1e6:.0f}M, 80% range ${10**(mu[0]-1.2816*sig[0])/1e6:.0f}M–"
                  f"${10**(mu[0]+1.2816*sig[0])/1e6:.0f}M")
        for th, p in results.items():
            ladder[f"model_{th}"] = p
        print(ladder.drop(columns=["low_m", "high_m"]).round(3).to_string(index=False))


def godzilla_forecast(F, n_sims=20000, seed=0):
    """Total domestic gross through Dec 15 = gross to date + simulated remaining
    days. Weekends via the drop model; weekdays via the film's own recent
    weekday/weekend ratio (assumption: it stays the same)."""
    from fetch_boxoffice import daily_rows
    slug = "godzilla-minus-zero-total-domestic-gross-by-december-15-20261108"
    ladder, quoted = live_ladder(slug)
    rel = pd.read_csv(PROCESSED / "bom_releases.csv")
    rid = rel[rel.title.str.contains("Godzilla Minus Zero", na=False)].release_id.iloc[0]
    from common import cached_get
    cached_get(f"https://www.boxofficemojo.com/release/{rid}/", "bom/releases", ext="html", refresh=True)
    d = pd.DataFrame(daily_rows(rid))
    d["date"] = pd.to_datetime(d.date)
    d = d.sort_values("date")
    last = d.date.max()
    to_date = d.daily_gross.sum()
    print(f"\n=== Godzilla Minus Zero total through Dec 15 — market quoted {quoted} UTC")
    est = ("estimate flag not shown on the page" if d.estimated.isna().all()
           else f"{int(d.estimated.fillna(False).astype(bool).sum())} estimated days")
    print(f"  measured : ${to_date/1e6:.2f}M through {last.date()} (BOM daily, {est})")
    print(d.tail(7)[["date", "dow", "daily_gross", "theaters", "estimated"]].to_string(index=False))
    end = pd.Timestamp("2026-12-15")
    # simple, transparent projection: each remaining day = same weekday one week
    # earlier x weekly hold, weekly hold drawn from the drop model's spread
    P = weekend_pairs(pd.read_csv(PROCESSED / "bom_weekends.csv"), F, pd.read_csv(PROCESSED / "bom_daily.csv"))
    P = P[P.prev_theaters >= 500]
    m = LogNormalModel(DROP_NUMERIC, DROP_CATEGORICAL, DROP_TARGET, sigma_by="log_prev_gross",
                       half_life_years=3, date_col="end").fit(P)
    g = P[P.release_id == rid].tail(1)
    mu, sig = m.predict(g)
    rng = np.random.default_rng(seed)
    days = pd.date_range(last + pd.Timedelta(days=1), end)
    last_week = d.set_index("date").daily_gross
    totals = np.full(n_sims, to_date)
    hold = 10 ** rng.normal(mu[0], sig[0], n_sims)   # weekly share kept
    for day in days:
        k = int(np.ceil((day - last).days / 7))
        base = last_week.get(day - pd.Timedelta(days=7 * k), np.nan)
        if np.isnan(base):
            continue
        totals += base * hold ** k
    print(f"  model: weekly hold median {10**mu[0]:.0%}; simulated total median "
          f"${np.median(totals)/1e6:.2f}M, 99th percentile ${np.percentile(totals, 99)/1e6:.2f}M")
    lo = lambda r: 0 if pd.isna(r.low_m) else r.low_m * 1e6
    hi = lambda r: np.inf if pd.isna(r.high_m) else r.high_m * 1e6
    ladder["model"] = [np.mean((totals >= lo(r)) & (totals < hi(r))) for r in ladder.itertuples()]
    print(ladder.drop(columns=["low_m", "high_m"]).round(4).to_string(index=False))


if __name__ == "__main__":
    F = features(pd.read_csv(PROCESSED / "films.csv"), load_history(ROOT))
    opening_forecasts(F)
    godzilla_forecast(F)
