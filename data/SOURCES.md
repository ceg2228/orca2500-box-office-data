# Data sources

Every table below was produced by a script in `src/` from public web pages or
APIs. No values were typed in, estimated or imputed; missing stays blank.
`data/raw/fetch_log.csv` lists every URL downloaded, its HTTP status and time
(UTC). Raw downloads (~650 MB) are not committed; re-run the scripts to
rebuild them (they are cached locally after the first run).

| File (data/processed/) | One row per | Source | Script |
|---|---|---|---|
| `bom_weekends.csv` | film × weekend, 2015 – latest final weekend | Box Office Mojo weekend charts, e.g. https://www.boxofficemojo.com/weekend/2025W47/ (+ holiday pages `/occasion/...`) | `fetch_boxoffice.py` |
| `bom_releases.csv` | film that ever played in ≥ 600 theaters | Box Office Mojo release pages, e.g. https://www.boxofficemojo.com/release/rl2185003777/ | `fetch_boxoffice.py` |
| `pm_events.csv` | Polymarket box-office event (resolved + open), with full rules text | https://gamma-api.polymarket.com/events?tag_id=51 | `fetch_polymarket.py` |
| `pm_markets.csv` | resolved bracket contract: bounds, which bracket won, YES price at event end − 2.5 days (`p_fri0000utc`; **often Saturday, do not use**, see `pm_snapshots.csv`) / 3 days / 7 days before close | Gamma API + https://clob.polymarket.com/prices-history | `fetch_polymarket.py` |
| `pm_active.csv` | open bracket contract, with time quoted | same | `fetch_polymarket.py` |
| `pm_bom_matched.csv`, `pm_bom_mismatches.csv` | resolved weekend event: does BOM gross fall in the bracket Polymarket paid? | derived | `check_resolution.py` |
| `wiki_articles.csv` | film → English Wikipedia article | Wikidata (IMDb id, property P345), https://query.wikidata.org | `fetch_wiki_views.py` |
| `wiki_pageviews.csv` | film × day, 60 days before to 21 days after release | Wikimedia Pageviews API (user agents only) | `fetch_wiki_views.py` |
| `bom_daily.csv` | film × day | Box Office Mojo release pages (daily table), parsed from the saved pages; checked: weekday labels match dates 100%, Fri+Sat+Sun = weekend chart for 96.6% of a 87-film sample (98.9% within 1%) | `fetch_boxoffice.build_daily` |
| `dev_eval.csv` | model variant | model selection on 2023 | `dev_eval.py` |
| `backtest_contracts.csv`, `backtest_summary.csv`, `backtest_significance.csv` | Polymarket bracket contract / scorer / comparison | rolling backtest 2024-2026 | `backtest.py`, `significance.py` |
| `pm_snapshots.csv` | resolved bracket contract: market price at Friday 00:00 UTC of the Box Office Mojo weekend, time of the price point used, and the old snapshot for comparison | cached CLOB price histories | `market_snapshot.py` |
| `backtest_contracts_pre_audit.csv` | same as `backtest_contracts.csv` with the pre-audit features and old snapshot (kept only for the before/after table) | rolling backtest | `backtest.py` |
| `leakage_test.csv`, `leakage_test_pre_audit.csv` | cutoff date x feature: rows compared, rows that differ, PASS/FAIL | rebuilt features on data cut at 5 dates | `leakage_test.py` |
| `honest_eval_contracts.csv`, `honest_eval_scores.csv`, `honest_eval_calibration.csv`, `honest_eval_continuous.csv`, `honest_eval_betting.csv` | 2026 test contracts / scores / calibration bins / interval coverage / betting check | fixed split, train < 2026 | `honest_eval.py` |
| `films.csv` | wide release: facts, weekend 1–2 gross, TMDB credits, pageview windows | join of the above + team file `data/raw/team/tmdb_movies.csv`, on IMDb id | `build_dataset.py` |

## Known limitations (checked, not hidden)
- **Resolution source.** Most Polymarket box-office markets resolve on The
  Numbers (the-numbers.com), which refuses automated downloads (HTTP 403).
  BOM matched Polymarket's winning bracket for 254 of 279 resolved weekend
  events; 1 real disagreement (Wildwood weekend 2: BOM $9.012M vs winning
  bracket 7–9m), 9 Wednesday 5-day openings that need daily figures, 13
  title mismatches, 2 events with no single winner. See `pm_bom_mismatches.csv`.
- **Estimates.** `estimated == True` rows in `bom_weekends.csv` are studio
  estimates that BOM had not yet replaced with actuals when downloaded.
- **Budget** is listed on only ~34% of BOM release pages; TMDB adds more.
- **Price history**: 85 of 1,737 resolved contracts returned no price data.
- **Post-release columns** of the TMDB export (revenue, ratings, vote counts,
  popularity) are deliberately excluded from `films.csv` (they leak the outcome).
- **Wikipedia**: 1,951 of 2,030 films have an English article; 1,715 releases have
  all 28 pre-release days of views (1,751 before the Dec 2026 audit: 36 releases had
  been given the views of another release of the same title, e.g. an original
  getting its re-release's views; now left missing). 55 requests returned "not
  found", 1 was refused.
- **Market snapshot**: 1,195 of 1,276 matched contracts have a price within 48 hours
  before Friday 00:00 UTC of their weekend (`pm_snapshots.csv`).
- **Team TMDB export** (`data/raw/team/tmdb_movies.csv`, 53,911 films): add its download
  source and date here. It does not include Dune: Part Three or Avengers: Doomsday;
  their IMDb ids come from Wikidata (Q124714245, Q113244839).
