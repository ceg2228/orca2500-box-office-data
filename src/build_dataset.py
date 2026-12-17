"""Build one clean table per wide release: data/processed/films.csv

Joins (on IMDb id, never on title):
  bom_releases.csv  (Box Office Mojo release page)   -> film facts
  bom_weekends.csv  (Box Office Mojo weekend charts) -> weekend 1/2 grosses
  tmdb_movies.csv   (the team's TMDB export, data/raw/team/) -> cast, director, keywords
  wiki_pageviews.csv                                 -> pre-release interest

Columns starting with `target_` are OUTCOMES. Never use them as model inputs.
Every other column is information that existed before opening Friday, except
those listed in POST_RELEASE_TMDB, which are dropped here on purpose (TMDB
revenue, ratings, vote counts and popularity are measured after release, so
using them would leak the answer into the model).

Nothing is filled in: a value missing from every source stays blank.
Usage: python src/build_dataset.py [--tmdb path/to/tmdb_movies.csv]
"""
import argparse
from datetime import timedelta

import pandas as pd

from common import PROCESSED, ROOT, TEAM
from fetch_wiki_views import release_date

TMDB_KEEP = ["imdb_id", "id", "release_date", "director", "cast", "writers", "producers", "keywords",
             "certification_us", "budget", "original_language", "production_companies",
             "production_countries"]
POST_RELEASE_TMDB = ["revenue", "vote_average", "vote_count", "popularity",
                     "imdb_rating", "imdb_votes", "status"]


def load_inputs(tmdb_path=None):
    """Read the four input tables exactly as saved by the fetch scripts."""
    rel = pd.read_csv(PROCESSED / "bom_releases.csv")
    rel["release_date"] = pd.to_datetime(rel.release_date_text.map(release_date))
    wk = pd.read_csv(PROCESSED / "bom_weekends.csv")
    tm = pd.read_csv(tmdb_path or TEAM / "tmdb_movies.csv", low_memory=False,
                     usecols=lambda c: c in TMDB_KEEP)
    pv_path = PROCESSED / "wiki_pageviews.csv"
    pv = pd.read_csv(pv_path, parse_dates=["date"]) if pv_path.exists() else None
    return rel, wk, tm, pv


def build(rel, wk, tm, pv, pre_audit=False):
    """Pure function: input tables -> films table. Used by main() and by
    src/leakage_test.py, which calls it on data truncated at a cutoff date.
    pre_audit=True reproduces the old (leaky) Wikipedia windows, only for the
    before/after comparison in src/honest_eval.py."""
    rel = rel.rename(columns={"budget": "budget_bom", "opening_gross": "target_opening_gross_bom_page"})

    # Weekend grosses from the standard Fri-Sun charts (holiday 4/5-day pages excluded)
    wk = wk[wk.occasion.isna()]
    w1 = wk[wk.weeks_in_release == 1].drop_duplicates("release_id")
    w2 = wk[wk.weeks_in_release == 2].drop_duplicates("release_id")
    w1 = w1[["release_id", "week_code", "dates", "long_weekend", "weekend_gross", "theaters",
             "rank", "estimated"]].rename(columns={
        "week_code": "opening_week_code", "dates": "opening_weekend_dates",
        "long_weekend": "opening_is_holiday_weekend", "weekend_gross": "target_opening_gross",
        "theaters": "opening_theaters_chart", "rank": "target_opening_rank",
        "estimated": "opening_gross_is_estimate"})
    w2 = w2[["release_id", "weekend_gross", "theaters", "estimated"]].rename(columns={
        "weekend_gross": "target_weekend2_gross", "theaters": "weekend2_theaters",
        "estimated": "weekend2_gross_is_estimate"})
    df = rel.merge(w1, on="release_id", how="left").merge(w2, on="release_id", how="left")
    df["target_weekend2_drop"] = 1 - df.target_weekend2_gross / df.target_opening_gross

    # Competition: other films opening the same weekend in >= 2000 theaters
    wide_open = df[df.opening_theaters_chart >= 2000]
    n_wide = wide_open.groupby("opening_week_code").size()
    df["n_wide_openers_same_weekend"] = df.opening_week_code.map(n_wide).fillna(0) - (
        df.opening_theaters_chart >= 2000).astype(int)
    df.loc[df.opening_week_code.isna(), "n_wide_openers_same_weekend"] = None

    # Team TMDB export: keep pre-release columns only
    tm = tm.dropna(subset=["imdb_id"]).drop_duplicates("imdb_id")
    tm = tm.rename(columns={"id": "tmdb_id", "budget": "budget_tmdb",
                            "release_date": "release_date_tmdb"})
    tm.loc[tm.budget_tmdb == 0, "budget_tmdb"] = None  # TMDB stores unknown budget as 0
    df = df.merge(tm, on="imdb_id", how="left")
    # Re-releases (anniversary runs, IMAX re-runs) share the original's IMDb id.
    orig_year = pd.to_datetime(df.release_date_tmdb, errors="coerce").dt.year
    df["is_rerelease"] = (orig_year <= df.release_date.dt.year - 2) | \
        df.title.str.contains("re-release|IMAX", case=False, na=False)
    # a later BOM release reusing an earlier release's IMDb id is a re-run/recut
    df = df.sort_values("release_date")
    df["is_rerelease"] |= df.imdb_id.duplicated(keep="first")

    # Wikipedia pageviews before opening Friday (dates are UTC days)
    if pv is not None:
        # Windows are computed per RELEASE, not per IMDb id: a re-release shares
        # the original's IMDb id, and grouping by IMDb id added the re-release's
        # pre-release views (from years later) to the original's window. Found by
        # src/leakage_test.py in the Dec 2026 audit.
        pv = pv.merge(df[["release_id", "imdb_id", "release_date"]].dropna(), on="imdb_id")
        pv["days_before"] = (pv.release_date - pv.date).dt.days
        for lo, hi, name in [(1, 7, "wiki_views_d7"), (1, 28, "wiki_views_d28"),
                             (29, 56, "wiki_views_d29_56")]:
            s = pv[(pv.days_before >= lo) & (pv.days_before <= hi)]
            key = "imdb_id" if pre_audit else "release_id"
            g = s.groupby(key).views.agg(["sum", "count"])
            # only report a window if every day in it is present
            full = g[g["count"] == hi - lo + 1]["sum"]
            df[name] = df[key].map(full)
    df["year"] = df.release_date.dt.year
    df["month"] = df.release_date.dt.month
    return df.sort_values("release_date")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmdb", default=str(TEAM / "tmdb_movies.csv"))
    a = ap.parse_args()
    df = build(*load_inputs(a.tmdb))

    # sanity check: release page opening vs weekend chart opening
    both = df.dropna(subset=["target_opening_gross", "target_opening_gross_bom_page"])
    agree = (both.target_opening_gross == both.target_opening_gross_bom_page).mean()

    df.to_csv(PROCESSED / "films.csv", index=False)
    print(f"films: {len(df)}  with opening gross: {df.target_opening_gross.notna().sum()}  "
          f"with TMDB match: {df.tmdb_id.notna().sum()}  "
          f"re-releases flagged: {df.is_rerelease.sum()}  "
          f"with 28-day pageviews: {df.get('wiki_views_d28', pd.Series()).notna().sum()}")
    print(f"weekend-chart opening == release-page opening for {agree:.1%} of films")


if __name__ == "__main__":
    main()
