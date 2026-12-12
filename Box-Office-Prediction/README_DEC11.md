# Dec 11-13 bets: Zero A.D. opening + Hunger Games 4th weekend

Built on Justine's `jl74-leakage-audit` branch. **Only new files were added**;
no existing file was changed.

## New files
| File | What it does |
|---|---|
| `src/fetch_dec11.py` | Stage 1. Downloads the live Polymarket ladders (YES and NO order books), hourly price history, Box Office Mojo dailies, the Dec 4-6 weekend chart and Wikipedia views into `data/dec11/`. Re-run right before betting. |
| `src/friday_multiplier.py` | Stage 2. Weekend = Friday estimate x (weekend / Friday) of comparable films, simulated 200,000 times -> bracket probabilities. **Friday estimates are typed in at the top (ASSUMED); update them when new estimates come out.** |
| `src/validate_friday.py` | Stage 3. Backtest of the same method on 115 past Polymarket events against the market price at Friday 7pm ET. |
| `src/crosscheck_dec11.py` | Stage 4. Pre-release model, Wikipedia, Google Trends and weekend-drop cross-checks. |
| `src/bets_dec11.py` | Stage 5. Our probability q = w x model + (1 - w) x market, quarter-Kelly stakes capped at $200, expected P&L = s x q / p - s, expected Brier. |
| `data/dec11/` | All outputs, plus the team's Google Trends CSVs in `data/dec11/trends/`. |
| `src/.gitignore`, `data/dec11/.gitignore` | Keep `__pycache__/` and the raw download cache out of git. |

## Run it (from the `Box-Office-Prediction` folder)
```bash
pip install requests pandas beautifulsoup4 lxml scipy scikit-learn
```
```bash
python src/fetch_dec11.py
```
```bash
python src/friday_multiplier.py
```
```bash
python src/validate_friday.py
```
```bash
python src/crosscheck_dec11.py
```
```bash
python src/bets_dec11.py
```
For a last-minute re-run before betting, only `fetch_dec11.py`, `friday_multiplier.py`
and `bets_dec11.py` are needed (about 2 minutes). `validate_friday.py` and
`crosscheck_dec11.py` use saved data only and give the same numbers every run.

## Things to know
- **Polymarket retired its old price-history service** (`clob.polymarket.com/prices-history`)
  in December 2026. `fetch_dec11.py` uses the replacement,
  `data-api.polymarket.com/v2/prices-history` (at most 15 days per request).
  Justine's `fetch_polymarket.py` still uses the old one, so it can no longer
  download price histories; the saved data in `data/processed/` is unaffected.
- **Box Office Mojo changed its page layout on Dec 11, 2026**; Justine's fix in
  `fetch_boxoffice.py` handles it.
- **ASSUMED inputs** (printed on every run): Friday estimates and their error,
  the early-access scenario for Zero A.D., theater count and other pre-release
  facts in `crosscheck_dec11.py`, and the scenario weights and model weight w in
  `bets_dec11.py`.
- Results as of Dec 11, 6:18pm ET: once the spread is paid, the market is
  close to fair. Candidates: Zero A.D. NO on 12-14m (edge +4.5c) or NO on
  16-18m (Brier-friendly); Hunger Games NO on 14-17m (edge +1.6c).
- Bet 1 (Godzilla Minus Zero, YES on <$100M, $200 at 0.997, q = 0.999) was sent
  Dec 10, 8:34pm ET. Its email says "Dec 11" next to the entry price; that is a
  typo for Dec 10.
