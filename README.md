# Box Office Prediction-Market Project

Clean Dec 11 snapshot (Bets 2 and 3), built from commit `028451e` of branch
`dec11-bet-2-3` (code from `96dc413`, Dec 11 data and docs added in `028451e`). Same code, same model, same numbers; files were only moved
into the layout below. Files that were being unused were put in `archive/` (see `archive/ARCHIVE_MANIFEST.md`).

Every number in `data/` was downloaded by a script in `src/`. Nothing is typed in
by hand, estimated, or imputed (except the clearly marked ASSUMED inputs in the
Dec 11 bet scripts). See `data/SOURCES.md` for what each table contains and where it came from.

## Folder layout
```
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/                      # all active Python (run every command from the project root)
│   ├── common.py             #   paths (ROOT, data/raw, data/processed, data/raw/team)+cached HTTP
│   ├── fetch_polymarket.py   #   19-21: data, downloaded to data/raw/; tables to data/processed
│   ├── fetch_boxoffice.py
│   ├── fetch_wiki_views.py
│   ├── check_resolution.py  # match polymarket events to Box Office Mojo films
│   ├── market_snapshot.py   #   records market price for each bracket at friday 00:00 UTC 
│   ├── build_dataset.py     #   joins everything + tmdb_movies.csv info films.csv
│   ├── features.py           #   feature engineering (imported) - turns films.csv > model inputs
│   ├── models.py             #   model classes (imported) - defines LogNormalModel and math ?
│   ├── dev_eval.py           #   choose settings on 2023 ?
│   ├── backtest.py            # 28-29: = rolling test ? against polymarket 2024-26. 
│   ├── significance.py
│   ├── leakage_test.py        # prove that nothing is leaky
│   ├── honest_eval.py          # train before 2026, test on 2026 ?
│   ├── forecast_live.py      #   3. live forecasts (prerelease model against live pricing for current openings)
│   ├── fetch_dec11.py        #   33-37: Dec 11 bets specific (Bet 2 Zero A.D. opening, Bet 3 Hunger Games wk 4)
│   ├── friday_multiplier.py  
│   ├── validate_friday.py
│   ├── crosscheck_dec11.py
│   └── bets_dec11.py
├── data/
│   ├── SOURCES.md
│   ├── raw/
│   │   ├── fetch_log.csv     # every URL downloaded (the ~650 MB cache itself is not committed)
│   │   └── team/             # team-supplied inputs
│   │       ├── tmdb_movies.csv          (63 MB)
│   │       ├── box_office_mojo_clean.csv
│   │       └── movies_merged.csv
│   └── processed/            # generated CSVs (films.csv, bom_*.csv, pm_*.csv, backtest_*, honest_eval_*, leakage_test*)
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_models_and_backtest.ipynb
│   ├── 03_leakage_audit.ipynb
│   ├── 04_validation_all_models.ipynb   # report section 5 figures
│   ├── figures/                         # PNG copies of the section 5 figures
│   └── make_notebook.py, make_notebook_02.py, make_notebook_03.py, make_notebook_04.py   # regenerate the notebooks
├── bets/
│   └── dec11/                # Dec 11 bet inputs/outputs + README_DEC11.md (stages, assumptions, results)
│       ├── pm_ladders_2026-12-12T0107Z.csv, pm_history_2026-12-12T0107Z.csv   # final live pull
│       ├── bom_daily_dec11.csv, bom_weekend_2026W49.csv, wiki_dec11.csv, fetch_log_dec11.csv
│       ├── trends/           # team Google Trends CSVs (chart 2 is read by crosscheck_dec11.py)
│       ├── fm_comps.csv, fm_brackets.csv, val_*.csv, crosschecks.csv
│       └── bets_candidates.csv, bets_sensitivity.csv, bets_chosen.csv
└── archive/                  # quarantined, unused files (nothing deleted)
```

## Setup
```bash
pip install -r requirements.txt      # pandas must be < 3
```

## Run order (from the project root)
```bash
# 1. data (downloads are cached in data/raw/<source>/; re-running is cheap once cached)
python src/fetch_polymarket.py     # resolved + live Polymarket box-office markets and price history
python src/fetch_boxoffice.py      # Box Office Mojo weekend charts 2015-now + release pages
python -c "import sys; sys.path.insert(0,'src'); from fetch_boxoffice import build_daily; build_daily()"   # daily grosses
python src/check_resolution.py     # does BOM gross fall in the bracket Polymarket resolved YES?
python src/fetch_wiki_views.py     # Wikipedia pageviews around each release
python src/build_dataset.py        # joins everything (+ data/raw/team/tmdb_movies.csv) into data/processed/films.csv
python src/market_snapshot.py      # market price at Friday 00:00 UTC of each resolved weekend

# 2. models and validation (work from data/processed/ only, no downloads)
python src/dev_eval.py             # model selection on 2023
python src/backtest.py             # rolling backtest vs Polymarket 2024-2026
python src/significance.py         # paired bootstrap
python src/leakage_test.py         # exit code 1 if any feature uses future data
python src/honest_eval.py          # fixed split (train < 2026, test 2026)

# 3. live forecasts (re-run on the day of each bet)
python src/forecast_live.py

# 4. Dec 11 bets (Bets 2 and 3); outputs in bets/dec11/. Details: bets/dec11/README_DEC11.md
python src/fetch_dec11.py          # LIVE pull (network): adds a newer pm_ladders_<stamp>.csv, which the next
                                   # steps then use. Skip it to reproduce the Dec 11 numbers exactly.
python src/friday_multiplier.py
python src/validate_friday.py      # needs only data/processed/
python src/crosscheck_dec11.py
python src/bets_dec11.py
```
Notebooks: open them from `notebooks/` (they read `../data/processed/`). Regenerate the leakage audit with
`python notebooks/make_notebook_03.py && jupyter nbconvert --execute --inplace notebooks/03_leakage_audit.ipynb`.

Report section 5 figures (all three methods vs the market): run `python src/validate_friday.py` and
`python src/deadline_vs_market.py`, then `python notebooks/make_notebook_04.py && jupyter nbconvert --to notebook --execute --inplace notebooks/04_validation_all_models.ipynb`.
PNG copies are written to `notebooks/figures/`.

Optional Kaggle / Hugging Face data you download yourself goes in `data/raw/kaggle/`
(see `archive/old_docs/README_PIPELINE.md` for the links).

## Things to know
- **Resolution source.** Most Polymarket box-office markets resolve on **The Numbers**
  (https://www.the-numbers.com), falling back to Box Office Mojo. The Numbers refuses
  automated downloads, so the scripts use Box Office Mojo and `check_resolution.py` lists
  every case where the two would disagree. Before betting, check the film's page on The Numbers by hand.
- **Leakage.** The market price to compare with is `p_snapshot` in `pm_snapshots.csv`
  (Friday 00:00 UTC). **Do not use `p_fri0000utc` in `pm_markets.csv`** (often Saturday).
  Never use `total_gross_to_date` or later weekends as features for an earlier weekend.
  Run `python src/leakage_test.py` after any feature change.
- `*_pre_audit.csv` files in `data/processed/` are still active: `backtest.py` and
  `leakage_test.py --pre-audit` write them and notebook 03 reads them for the before/after table.
- **TMDB** attribution: this product uses the TMDB API but is not endorsed or certified by TMDB.
