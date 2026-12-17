# Archive manifest

Nothing here is read, imported or called by any file in `src/` or `notebooks/`
(checked by tracing every import, `read_csv`/`to_csv`/`open` call and notebook path
in the Dec 11 snapshot, commit `96dc413` on branch `dec11-bet-2-3`). Nothing was deleted;
every file is byte-for-byte the version from that commit. Original location in brackets.

## duplicates/
| File | Why it is not active |
|---|---|
| `tmbd_data.txt` (`Box-Office-Prediction/`) | Same 53,911 × 30 table as `data/raw/team/tmdb_movies.csv` (checked: `DataFrame.equals` is True), only with every field quoted; no script reads it. 65.7 MB. |
| `secondweek` (repo root) | Byte-identical copy of `legacy_baselines/second_weekend.csv` with no extension. |

## legacy_baselines/
| File | Why it is not active |
|---|---|
| `second_weekend_model.py` (`Box-Office-Prediction/`) | Teammate's original second-weekend baseline; never imported. Its two specifications were re-implemented in `src/models.py` (team regression) and are still scored in `backtest.py` / `honest_eval.py`. |
| `second_weekend.csv` (`Box-Office-Prediction/`) | Only input of `second_weekend_model.py` (read via a bare relative path); no active script reads it. |

## old_scrapes/
| File | Why it is not active |
|---|---|
| `box office mojo data.html`, `box office mojo 2.html` … `5.html` | Saved Box Office Mojo all-time-openings pages; only read by `legacy_notebooks/Data Cleaning.ipynb`, whose output `box_office_mojo_clean.csv` is kept in `data/raw/team/`. |
| `box_office_mojo_raw.csv` | Intermediate output of `Data Cleaning.ipynb` before cleaning; no script reads it. |
| `boxoffice.html.html` | Byte-identical to `opening weekend.html`; never read. |
| `opening weekend.html` | Early manual page save; never read (the pipeline downloads BOM pages itself into the `data/raw/` cache). |
| `secondweekend.html` | Early manual page save; never read. |

## legacy_notebooks/
| File | Why it is not active |
|---|---|
| `Data Cleaning.ipynb` (`Box-Office-Prediction/`) | One-off notebook that turned the HTML scrapes into `box_office_mojo_clean.csv`; not part of the run order. Kept for provenance (re-run it from inside `archive/` next to `old_scrapes/` files if ever needed). |

## unused_scripts/
| File | Why it is not active |
|---|---|
| `fetch_tmdb.py` (`Box-Office-Prediction/src/`) | Alternative TMDB downloader (needs an API key) that was never part of the run order; the pipeline uses the team export `data/raw/team/tmdb_movies.csv` instead. Imports `common`, so run it from `src/` if revived. |

## old_docs/
| File | Why it is not active |
|---|---|
| `README_root_original.md` (repo root `README.md`) | Placeholder ("We killed this"); replaced by the new root `README.md`. |
| `README_PIPELINE.md` (`Box-Office-Prediction/`) | Old pipeline guide; its content (with updated paths) is now in the root `README.md`. |

## dec11_superseded_snapshots/ (added from commit `028451e`, `data/dec11/`)
Every Dec 11 script reads only the newest ladder (`sorted(glob("pm_ladders_*.csv"))[-1]`),
and no script reads `pm_history_*.csv`. The newest pair (`*_2026-12-12T0107Z.csv`) stays in
`bets/dec11/`; re-running with these older files moved gives byte-identical outputs.
| File | Why it is not active |
|---|---|
| `pm_ladders_2026-12-11T2237Z.csv`, `…T2251Z`, `…T2318Z`, `…12-12T0020Z`, `…12-12T0106Z` | Earlier live order-book pulls, superseded by `pm_ladders_2026-12-12T0107Z.csv`; kept as a price record. |
| `pm_history_2026-12-11T2251Z.csv`, `…T2318Z`, `…12-12T0020Z`, `…12-12T0106Z` | Earlier hourly price-history pulls, superseded by `pm_history_2026-12-12T0107Z.csv` (never read by a script). |

## old_docs/ (addition)
| File | Why it is not active |
|---|---|
| `data_dec11.gitignore` (`data/dec11/.gitignore`, ignores `raw/`) | Replaced by the root `.gitignore` rule `bets/*/raw/`. |

Not copied at all: five `.DS_Store` files from commit `028451e` (macOS Finder metadata, not project files).
