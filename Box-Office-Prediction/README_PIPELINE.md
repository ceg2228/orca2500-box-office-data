# Box Office Prediction-Market Project — data pipeline

Every number in `data/` was downloaded by a script in `src/`. Nothing is typed in
by hand, estimated, or imputed. Raw downloads are kept unchanged in `data/raw/`
(file names are hashes of the URL; `data/raw/fetch_log.csv` maps each file to its
URL, HTTP status and download time). See `data/SOURCES.md` for what each table
contains and where it came from.

## Setup
```bash
pip install requests pandas beautifulsoup4 lxml
```

## Run order
```bash
# 1. data (downloads are cached; re-running is cheap)
python src/fetch_polymarket.py     # resolved + live Polymarket box-office markets and price history
python src/fetch_boxoffice.py      # Box Office Mojo weekend charts 2015-now + release pages
python -c "import sys; sys.path.insert(0,'src'); from fetch_boxoffice import build_daily; build_daily()"   # daily grosses from the saved release pages
python src/check_resolution.py     # does BOM gross fall in the bracket Polymarket resolved YES?
python src/fetch_wiki_views.py     # Wikipedia pageviews around each release
python src/build_dataset.py        # joins everything (+ team tmdb_movies.csv) into data/processed/films.csv

# 2. models and validation
python src/dev_eval.py             # model selection on 2023 (kept apart from the Polymarket test)
python src/backtest.py             # rolling backtest vs Polymarket 2024-2026 (Brier scores)
python src/significance.py         # paired bootstrap: are the differences bigger than noise?

# 3. live forecasts for our bets (re-run on the day of each bet)
python src/forecast_live.py
```
Notebooks (run after the steps above): `exploratory/01_exploratory_analysis.ipynb`,
`exploratory/02_models_and_backtest.ipynb` (regenerate with the `make_notebook*.py` scripts).

Team files used: `tmdb_movies.csv` (director, cast, keywords, budget),
`box_office_mojo_clean.csv` + `movies_merged.csv` (pre-2015 openings for track-record
features), `second_weekend_model.py` (its two specifications are baselines in the backtest).

## Data you download yourself (optional, needs a Kaggle / Hugging Face login)
Put files in `data/raw/kaggle/`:
- https://www.kaggle.com/datasets/harios/box-office-data-1984-to-2024-from-boxofficemojo
- https://www.kaggle.com/datasets/parthdande/movies-box-office-collection-data-2000-2024
- https://www.kaggle.com/datasets/narmelan/opening-weekend-box-office-performance-50mm
- https://www.kaggle.com/competitions/tmdb-box-office-prediction/data
- https://huggingface.co/datasets/ashen97/TMDB-box-office

`build_dataset.py` reads the team's `tmdb_movies.csv` from this folder.

## Things to know
- **Resolution source.** Most Polymarket box-office markets resolve on **The Numbers**
  (https://www.the-numbers.com), falling back to Box Office Mojo; 2024-era markets
  used Box Office Mojo. The Numbers refuses automated downloads (HTTP 403), so the
  scripts use Box Office Mojo and `check_resolution.py` lists every case where the
  two would disagree. Before betting, check the film's page on The Numbers by hand.
- **Leakage.** For backtests use only information available before the weekend:
  Polymarket price columns `p_fri0000utc` / `p_minus3d` / `p_minus7d`, pageviews
  dated before Friday of opening weekend, BOM budget/genre/MPA. Never use
  `total_gross_to_date` or later weekends as features for an earlier weekend.
- **TMDB** attribution: this product uses the TMDB API but is not endorsed or
  certified by TMDB.
