"""Stage 4: cross-checks for the Dec 11-13 bets, next to the Friday-multiplier
forecast (src/friday_multiplier.py). None of these is the betting model; they
test whether other, independent signals agree with it.

Zero A.D. opening
  1. pre-release opening model (LogNormalModel, the team's final opening model
     as configured in forecast_live.py), with Zero A.D.'s pre-release facts
  2. Wikipedia: Angel Studios openings regressed on views in the 7 days before release
  3. Google Trends (team CSV, chart 2): opening gross per Trends point on the
     opening Friday, for films on the same Trends scale
Hunger Games 4th weekend
  4. weekend-to-weekend drop (weekend 3 -> 4) of films that opened the same
     pre-Thanksgiving Friday, applied to the actual weekend 3

ASSUMED inputs are typed below and printed. Output: data/dec11/crosschecks.csv
Usage: python src/crosscheck_dec11.py
"""
import numpy as np
import pandas as pd

from common import PROCESSED, ROOT
from features import CATEGORICAL, NUMERIC, features, load_history
from models import OPENING_HALF_LIFE, OPENING_MIN_THEATERS, OPENING_TARGET, LogNormalModel

OUT = ROOT / "data" / "dec11"
OPEN_NUM = [c for c in NUMERIC if c != "year_trend"] + ["log_theaters_sq"]
REL = pd.Timestamp("2026-12-11")

# --- ASSUMED (from trade reports / The Numbers page, Dec 9-11) ---------------
ZERO = {"theaters": 3400, "runtime": 115, "rating": "PG-13", "genres": ["Drama", "History"],
        "director": "Alejandro Monteverde", "top3_cast": ["Deva Cassel", "Jamie Ward", "Sam Worthington"],
        "n_competitors": 0}
# Google Trends chart 2 (same scale): value on the opening Friday, and 3-day opening ($M)
TRENDS_COMPS = {"Godzilla Minus Zero": ("2026-11-06", 30.64), "Hexed": ("2026-11-27", 20.13),
                "Focker In-Law": ("2026-11-27", 25.61), "Violent Night 2": ("2026-12-04", 7.56)}
HG_W3 = 22140866.0          # Box Office Mojo, Dec 4-6


def prerelease(F, rows):
    wiki = pd.read_csv(OUT / "wiki_dec11.csv", parse_dates=["date"])
    z = wiki[wiki.article.str.startswith("Zero")].set_index("date").views
    v7 = z[REL - pd.Timedelta(days=7): REL - pd.Timedelta(days=1)].sum()
    v_base = z[REL - pd.Timedelta(days=56): REL - pd.Timedelta(days=29)].sum()
    prior = F[F.release_date < REL]
    dir_prev = prior.loc[prior.director.fillna("").str.contains(ZERO["director"]), "log_open"].mean()
    cast_prev = prior.loc[prior._cast.map(lambda c: any(x in c for x in ZERO["top3_cast"])), "log_open"].mean()
    train = F[~F.is_rerelease & F.log_open.notna() & (F.opening_theaters_chart >= OPENING_MIN_THEATERS)]
    m = LogNormalModel(OPEN_NUM, CATEGORICAL, OPENING_TARGET, sigma_by="log_theaters",
                       half_life_years=OPENING_HALF_LIFE, date_col="release_date").fit(train)
    row = {c: 0 for c in OPEN_NUM}
    row.update({
        "log_theaters": np.log10(ZERO["theaters"]), "log_theaters_sq": (np.log10(ZERO["theaters"]) - 3.5) ** 2,
        "log_budget": np.nan, "budget_missing": 1,
        "log_wiki_d7": np.log10(v7), "log_wiki_growth": np.log10(v7) - np.log10(v_base / 4), "wiki_missing": 0,
        "franchise_prev_log_open": np.nan, "franchise_prev_missing": 1,
        "director_prev_log_open": dir_prev, "director_prev_missing": int(np.isnan(dir_prev)),
        "cast_prev_log_open": cast_prev, "cast_prev_missing": int(np.isnan(cast_prev)),
        "n_competitors": ZERO["n_competitors"], "runtime": ZERO["runtime"], "english": 1,
        "month": "12", "rating": ZERO["rating"], **{f"g_{g}": 1 for g in ZERO["genres"]}})
    mu, sig = m.predict(pd.DataFrame([row]))
    lo, hi = 10 ** (mu[0] - 1.2816 * sig[0]) / 1e6, 10 ** (mu[0] + 1.2816 * sig[0]) / 1e6
    print(f"1. pre-release model: Wikipedia 7d={v7:,.0f}, growth x{v7 / (v_base / 4):.1f}, director prev "
          f"${10 ** dir_prev / 1e6:.1f}M, cast prev ${10 ** cast_prev / 1e6:.1f}M -> median "
          f"${10 ** mu[0] / 1e6:.1f}M, 80% range ${lo:.1f}-{hi:.1f}M")
    rows.append({"event": "zero_ad_opening", "check": "pre-release opening model",
                 "median_M": 10 ** mu[0] / 1e6, "p10_M": lo, "p90_M": hi})
    return v7


def wiki_angel(F, v7, rows):
    a = F[F.distributor.str.contains("Angel", na=False) & F.wiki_views_d7.notna() & F.log_open.notna()
          & (F.release_date < REL)]
    x, y = np.log10(a.wiki_views_d7), a.log_open
    b, c = np.polyfit(x, y, 1)
    resid = y - (b * x + c)
    pred = b * np.log10(v7) + c
    sd = resid.std(ddof=2)
    print(f"2. Wikipedia, Angel openings (n={len(a)}): slope {b:.2f}, r={np.corrcoef(x, y)[0, 1]:.2f}, "
          f"residual sd {sd:.2f} (log10) -> median ${10 ** pred / 1e6:.1f}M, 80% range "
          f"${10 ** (pred - 1.2816 * sd) / 1e6:.1f}-{10 ** (pred + 1.2816 * sd) / 1e6:.1f}M")
    rows.append({"event": "zero_ad_opening", "check": f"Wikipedia views, Angel openings (n={len(a)})",
                 "median_M": 10 ** pred / 1e6, "p10_M": 10 ** (pred - 1.2816 * sd) / 1e6,
                 "p90_M": 10 ** (pred + 1.2816 * sd) / 1e6})


def trends(rows):
    t = pd.read_csv(OUT / "trends" / "trends_chart2_zero_vs_recent_openers.csv", parse_dates=["Time"]).set_index("Time")
    per_pt = {k: m / t.loc[d, k] for k, (d, m) in TRENDS_COMPS.items()}
    z = t.loc["2026-12-11", "Zero A. D.: The Birth of Christ"]
    lg = np.log(list(per_pt.values()))
    print(f"3. Google Trends chart 2: $M per Trends point on opening Friday "
          f"{ {k: round(v, 2) for k, v in per_pt.items()} }; Zero A.D. = {z} (Dec 11 is a PARTIAL day)")
    print(f"   -> median ${z * np.exp(lg.mean()):.1f}M, range ${z * min(per_pt.values()):.1f}-"
          f"{z * max(per_pt.values()):.1f}M; nearest comparable (Violent Night 2, Dec 4) "
          f"${z * per_pt['Violent Night 2']:.1f}M")
    rows.append({"event": "zero_ad_opening", "check": "Google Trends (chart 2, 4 comparables)",
                 "median_M": z * np.exp(lg.mean()), "p10_M": z * min(per_pt.values()),
                 "p90_M": z * max(per_pt.values())})


def hg_drop(rows):
    c = pd.read_csv(OUT / "fm_comps.csv")
    c = c[c.group.str.startswith("hg")]
    d = pd.read_csv(PROCESSED / "bom_daily.csv")
    p = d.pivot_table(index="release_id", columns="day_in_release", values="daily_gross")
    rel = pd.read_csv(PROCESSED / "bom_releases.csv").sort_values("opening_gross", ascending=False)
    rel = rel.drop_duplicates("title").set_index("title").release_id   # original, not re-releases
    ids = rel.reindex(c.title).dropna()
    w3 = p.loc[ids, [15, 16, 17]].sum(axis=1)
    w4 = p.loc[ids, [22, 23, 24]].sum(axis=1)
    kept = np.log(w4 / w3)
    med = HG_W3 * np.exp(kept.mean()) / 1e6
    lo, hi = (HG_W3 * np.exp(kept.mean() + z * kept.std()) / 1e6 for z in (-1.2816, 1.2816))
    print(f"4. Hunger Games weekend 3->4 drop of same-calendar films (n={len(kept)}): "
          f"median drop {1 - np.exp(kept.median()):.0%} ({', '.join(f'{1 - np.exp(k):.0%}' for k in kept)})")
    print(f"   -> weekend 4 = ${HG_W3 / 1e6:.2f}M x share kept: median ${med:.1f}M, 80% range ${lo:.1f}-{hi:.1f}M")
    rows.append({"event": "hg_weekend_4", "check": f"weekend 3->4 drop, same-calendar films (n={len(kept)})",
                 "median_M": med, "p10_M": lo, "p90_M": hi})


def main():
    F = features(pd.read_csv(PROCESSED / "films.csv"), load_history(ROOT))
    F["release_date"] = pd.to_datetime(F.release_date)
    rows = []
    print(f"ASSUMED Zero A.D. facts: {ZERO}")
    v7 = prerelease(F, rows)
    wiki_angel(F, v7, rows)
    trends(rows)
    hg_drop(rows)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "crosschecks.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
