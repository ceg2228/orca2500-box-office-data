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
python src/fetch_polymarket.py     # resolved + live Polymarket box-office markets and price history
python src/fetch_boxoffice.py      # Box Office Mojo weekend charts 2015–now + release pages
python src/check_resolution.py     # does BOM gross fall in the bracket Polymarket resolved YES?
python src/fetch_wiki_views.py     # Wikipedia pageviews around each release (needs bom_releases.csv)
python src/build_dataset.py        # joins everything into data/processed/films.csv
# optional: python src/fetch_tmdb.py  (TMDB API; not needed, tmdb_movies.csv already covers ~95% of films)
```
Re-running is cheap: finished downloads are read from the cache. Live data
(open Polymarket markets, the latest BOM weekends, recent pageviews) is always
re-downloaded.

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
