"""Pre-release features for the opening-weekend model.

Rule: a feature for film F may only use information available before F's
opening Friday. Track-record features (director, cast, franchise) are built
from films that opened STRICTLY EARLIER than F in our data, so the backtest
never sees the future.

Input : data/processed/films.csv
        + team files in data/raw/team/ (history before 2015, see load_history):
          box_office_mojo_clean.csv (BOM all-time top-1000 openings, 1983-2026),
          movies_merged.csv (its TMDB match: director), tmdb_movies.csv (cast)
        These are used ONLY for track-record features (what a director, cast or
        franchise opened to before), never as training rows: they contain only
        openings above ~$22.7M, so training on them would bias the model upward.
Output: features(df) -> DataFrame with one row per film, model columns listed
        in NUMERIC / CATEGORICAL below.
"""
import re

import numpy as np
import pandas as pd

GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Drama", "Family",
          "Fantasy", "Horror", "Music", "Mystery", "Romance", "Sci-Fi", "Thriller",
          "Biography", "History", "Documentary"]


def franchise_key(title):
    """Stem used to link films of one franchise: text before ':' / ' - ', with
    trailing sequel numbers removed. 'Dune: Part Two' -> 'dune'."""
    t = str(title).lower()
    t = re.split(r":| - | – ", t)[0]
    t = re.sub(r"\s+(\d+|ii|iii|iv|v|vi|part \w+)$", "", t.strip())
    t = re.sub(r"^the\s+", "", t)
    return t.strip()


def _prior_mean(df, key_col, value_col="log_open", how="mean", strict=True):
    """For each row, mean (or most recent, how="last") of value_col over EARLIER
    films sharing a key in key_col (lists of keys allowed). Rows must be sorted
    by release_date. Re-releases never count as track record.

    strict=True (default, used everywhere since the leakage audit): an earlier
      film counts only if its opening weekend was over and reported
      (open_known_date = Monday after it) at least one day before this film's
      release. The pre-audit rule counted any film RELEASED earlier, so a film
      released on Wednesday fed the track record of a film opening two days
      later, before its own opening weekend had happened.
    strict=False reproduces the pre-audit rule, kept only so the before/after
    comparison can be reproduced."""
    out = np.full(len(df), np.nan)
    hist = {}  # key -> list of (date it became usable, value)
    usable = df.open_known_date if strict else df.release_date
    for i, (keys, date, val) in enumerate(zip(df[key_col], df.release_date, df[value_col])):
        cutoff = date - pd.Timedelta(days=1) if strict else date - pd.Timedelta(microseconds=1)
        prev = sorted((d, v) for k in keys for (d, v) in hist.get(k, []) if d <= cutoff)
        if prev:
            out[i] = prev[-1][1] if how == "last" else np.mean([v for _, v in prev])
        if pd.notna(val) and not df.is_rerelease.iat[i]:
            for k in keys:
                hist.setdefault(k, []).append((usable.iat[i], val))
    return out


def load_history(root, before="2015-01-01"):
    """Pre-2015 openings from the team's Box Office Mojo top-1000 file, with
    director (movies_merged.csv) and top cast (tmdb_movies.csv via TMDB id).
    Returns None if the files are not present."""
    from pathlib import Path
    root = Path(root)
    need = [root / "data" / "raw" / "team" / f for f in ("box_office_mojo_clean.csv", "movies_merged.csv", "tmdb_movies.csv")]
    if not all(f.exists() for f in need):
        return None
    top = pd.read_csv(need[0], parse_dates=["Date"])
    mer = pd.read_csv(need[1])[["Rank", "id", "director"]]
    tm = pd.read_csv(need[2], usecols=["id", "cast"], low_memory=False).drop_duplicates("id")
    h = top.merge(mer, on="Rank", how="left").merge(tm, on="id", how="left")
    h = h[h.Date < before]
    return pd.DataFrame({"title": h.Release, "release_date": h.Date,
                         "target_opening_gross": h.Opening, "director": h.director,
                         "cast": h.cast, "_history": 1})


def _open_known_date(df):
    """Day after the opening weekend ends (Monday actuals). For the team's
    pre-2015 history rows (no weekend dates) use release date + 3 days."""
    from check_resolution import bom_end_date
    out = []
    for code, dates, rel in zip(df.get("opening_week_code"), df.get("opening_weekend_dates"),
                                df.release_date):
        if isinstance(code, str) and isinstance(dates, str):
            end = bom_end_date(int(code[:4]), dates)
            out.append(pd.Timestamp(end) + pd.Timedelta(days=1) if end else pd.NaT)
        else:
            out.append(rel + pd.Timedelta(days=3))
    return pd.to_datetime(pd.Series(out, index=df.index))


def features(films, history=None, strict=True):
    """strict: see _prior_mean. Always True except to reproduce pre-audit numbers."""
    df = films.copy()
    df["_history"] = 0
    if history is not None:
        df = pd.concat([df, history], ignore_index=True)
    df["release_date"] = pd.to_datetime(df.release_date)
    df = df.sort_values("release_date").reset_index(drop=True)
    df["log_open"] = np.log10(df.target_opening_gross)
    df["is_rerelease"] = df.is_rerelease.astype("boolean").fillna(False).astype(bool)
    if "opening_week_code" not in df:
        df["opening_week_code"] = np.nan
        df["opening_weekend_dates"] = np.nan
    df["open_known_date"] = _open_known_date(df)

    # size of release (theater count is announced by the studio before opening)
    df["log_theaters"] = np.log10(df.opening_theaters_chart.fillna(df.opening_theaters))
    df["log_theaters_sq"] = (df.log_theaters - 3.5) ** 2   # curvature (centered at ~3,200)
    budget = df.budget_tmdb.fillna(df.budget_bom)
    df["log_budget"] = np.log10(budget.where(budget >= 1e5))
    df["budget_missing"] = df.log_budget.isna().astype(int)

    # pre-release interest (Wikipedia views in the 7 days before release)
    if "wiki_views_d7" in df:
        df["log_wiki_d7"] = np.log10(df.wiki_views_d7.clip(lower=1))
        df["log_wiki_growth"] = np.log10(df.wiki_views_d7.clip(lower=1)) - \
            np.log10(df.wiki_views_d29_56.clip(lower=1) / 4)  # vs 4-week baseline, per week
    else:
        df["log_wiki_d7"] = np.nan
        df["log_wiki_growth"] = np.nan
    df["wiki_missing"] = df.log_wiki_d7.isna().astype(int)

    # franchise / sequel
    df["fkey"] = df.title.map(franchise_key)
    df["_fk"] = df.fkey.map(lambda k: [k] if len(k) >= 4 else [])
    df["franchise_prev_log_open"] = _prior_mean(df, "_fk", how="last", strict=strict)
    df["is_sequel_kw"] = df.keywords.str.contains(r"(?:^|\|)sequel(?:\||$)", na=False).astype(int)
    df["is_franchise"] = (df.franchise_prev_log_open.notna() | (df.is_sequel_kw == 1)).astype(int)
    df["franchise_prev_missing"] = df.franchise_prev_log_open.isna().astype(int)

    # track record of director and top-3 cast (earlier films in our data)
    df["_dir"] = df.director.fillna("").map(lambda s: [x.strip() for x in s.split(",") if x.strip()])
    df["_cast"] = df.cast.fillna("").map(lambda s: [x.strip() for x in s.split(",")[:3] if x.strip()])
    df["director_prev_log_open"] = _prior_mean(df, "_dir", strict=strict)
    df["cast_prev_log_open"] = _prior_mean(df, "_cast", strict=strict)
    for c in ["director_prev_log_open", "cast_prev_log_open"]:
        df[c.replace("_log_open", "_missing")] = df[c].isna().astype(int)

    # calendar and competition
    df["month"] = df.release_date.dt.month.astype(str)
    df["holiday_weekend"] = df.opening_is_holiday_weekend.astype("boolean").fillna(False).astype(int)
    df["covid_era"] = df.release_date.between("2020-03-01", "2021-12-31").astype(int)
    df["n_competitors"] = df.n_wide_openers_same_weekend
    df["year_trend"] = df.release_date.dt.year - 2015

    # content
    df["rating"] = df.mpa.fillna(df.certification_us).fillna("Unrated").replace(
        {"NR": "Unrated", "": "Unrated"})
    for g in GENRES:
        df[f"g_{g}"] = df.genres.str.contains(g, na=False).astype(int)
    df["runtime"] = df.runtime_min
    df["english"] = (df.original_language.fillna("en") == "en").astype(int)
    return df[df._history == 0].drop(columns="_history").reset_index(drop=True)


# Missing numeric values are replaced by the TRAINING median inside the model
# and flagged by the *_missing columns, so the model knows they were missing.
NUMERIC = ["log_theaters", "log_budget", "budget_missing", "log_wiki_d7", "log_wiki_growth",
           "wiki_missing", "franchise_prev_log_open", "franchise_prev_missing", "is_sequel_kw",
           "is_franchise", "director_prev_log_open", "director_prev_missing", "cast_prev_log_open",
           "cast_prev_missing", "holiday_weekend", "covid_era", "n_competitors", "year_trend",
           "runtime", "english"] + [f"g_{g}" for g in GENRES]
CATEGORICAL = ["month", "rating"]


def weekend_pairs(weekends, film_feats, daily=None):
    """One row per (film, weekend k>=2): previous weekend k-1 is known, target is
    log10(gross_k / gross_{k-1}). Standard Fri-Sun charts only.

    Everything here is known before weekend k starts: last weekend's gross and
    theaters, the calendar, scheduled openers, and the theater count for weekend k
    (studios report it by Thursday; theater_change_ratio, as in the team's
    second_weekend_model.py)."""
    from check_resolution import bom_end_date
    w = weekends[weekends.occasion.isna()].copy()
    holiday_weeks = set(weekends.loc[weekends.occasion.notna(), "week_code"])
    w["end"] = [bom_end_date(y, d) for y, d in zip(w.year, w.dates)]
    w["end"] = pd.to_datetime(w.end)
    w["is_new_wide"] = w.new_this_week & (w.theaters >= 2000)
    n_new = w.groupby("week_code").is_new_wide.sum()

    w = w.sort_values(["release_id", "weeks_in_release"])
    prev = w.groupby("release_id").shift(1)
    prev2 = w.groupby("release_id").shift(2)
    ok = (w.weeks_in_release - prev.weeks_in_release == 1) & (prev.weekend_gross > 0) & (w.weekend_gross > 0)
    p = pd.DataFrame({
        "release_id": w.release_id, "release": w.release, "week_code": w.week_code,
        "end": w.end, "week_n": w.weeks_in_release, "gross": w.weekend_gross,
        "prev_gross": prev.weekend_gross, "theaters": w.theaters, "prev_theaters": prev.theaters,
        "estimated": w.estimated, "prev_end": prev.end,
    })[ok]
    pp = prev2[ok]
    p["log_prev_gross"] = np.log10(p.prev_gross)
    p["log_prev_theaters"] = np.log10(p.prev_theaters.clip(lower=1))
    p["log_prev_avg"] = p.log_prev_gross - p.log_prev_theaters
    p["theater_change_ratio"] = (p.theaters - p.prev_theaters) / p.prev_theaters
    consec = (w.weeks_in_release[ok] - pp.weeks_in_release == 2)
    p["prev_share_kept"] = np.where(consec & (pp.weekend_gross > 0),
                                    np.log10(p.prev_gross / pp.weekend_gross), np.nan)
    p["prev_share_missing"] = np.isnan(p.prev_share_kept).astype(int)
    p["target_holiday"] = p.week_code.isin(holiday_weeks).astype(int)
    prev_code = prev.week_code[ok]
    p["post_holiday"] = prev_code.isin(holiday_weeks).astype(int)
    p["target_december"] = (p.end.dt.month == 12).astype(int)
    p["n_new_wide"] = p.week_code.map(n_new).fillna(0)
    p["log_share_kept"] = np.log10(p.gross / p.prev_gross)

    # Daily grosses (bom_daily.csv): known before weekend k starts.
    #  prev_sun_fri : Sunday / Friday of weekend k-1 (front-loaded films drop more)
    #  weekday_hold : Mon+Tue+Wed after weekend k-1, relative to weekend k-1.
    #                 Wednesday actuals are published Thursday; Thursday's are not
    #                 used because they come out on Friday.
    if daily is not None:
        dd = daily.copy()
        dd["date"] = pd.to_datetime(dd.date)
        g = dd.set_index(["release_id", "date"]).daily_gross
        def day(offset):
            idx = pd.MultiIndex.from_arrays([p.release_id, p.prev_end + pd.Timedelta(days=offset)])
            return g.reindex(idx).to_numpy()
        fri, sun = day(-2), day(0)
        mon_wed = day(1) + day(2) + day(3)
        p["prev_sun_fri"] = np.log10(sun / fri)
        p["weekday_hold"] = np.log10(mon_wed / p.prev_gross)
    else:
        p["prev_sun_fri"] = np.nan
        p["weekday_hold"] = np.nan
    p["daily_missing"] = (p.prev_sun_fri.isna() | p.weekday_hold.isna()).astype(int)

    cols = ["release_id", "rating", "is_franchise", "covid_era", "g_Horror", "g_Family",
            "g_Animation", "g_Documentary", "is_rerelease", "title"]
    p = p.merge(film_feats[cols], on="release_id", how="left")
    for c in ["is_franchise", "covid_era", "g_Horror", "g_Family", "g_Animation", "g_Documentary"]:
        p[c] = p[c].fillna(0)
    p["covid_era"] = p.end.between("2020-03-01", "2021-12-31").astype(int)
    p["rating"] = p.rating.fillna("Unrated")
    return p.sort_values("end").reset_index(drop=True)
