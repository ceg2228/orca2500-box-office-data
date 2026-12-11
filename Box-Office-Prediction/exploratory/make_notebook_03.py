"""Generates exploratory/03_leakage_audit.ipynb. Run first:
  python src/build_dataset.py && python src/market_snapshot.py && python src/backtest.py
  python src/leakage_test.py && python src/leakage_test.py --pre-audit && python src/honest_eval.py
then: python exploratory/make_notebook_03.py && jupyter nbconvert --execute --inplace ...
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Leakage audit and honest evaluation

**Change of goal.** Earlier we tried to make the model beat Polymarket. That was the
wrong target. A market aggregates everything public (studio tracking, presales,
Thursday previews) with real money behind it, so a simple model *should not* beat
it, and if it seems to, the likeliest cause is **leakage** (the model, or the
comparison, using information that did not exist yet).

The new goal: a model that uses only information available before each weekend,
is well calibrated, and is compared fairly with the market. Being worse than the
market is the expected result.

Report sections this notebook supports: *5. Validation*, *7. What went wrong*, *8. Limitations*.

**Reading guide.** The forecast moment is **Friday 00:00 UTC** of the weekend
(Thursday 7pm US Eastern), before Thursday-preview grosses are reported.
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
DATA = Path('..') / 'data' / 'processed'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
GRAY, INK, INK2 = '#b3b3b3', '#191919', '#666666'
plt.rcParams.update({'figure.figsize': (8, 4.2), 'figure.dpi': 110, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': '#ececec',
    'axes.axisbelow': True, 'axes.titlelocation': 'left', 'axes.titlesize': 12,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK})
pd.set_option('display.max_colwidth', 120)
""")

md("""
## 1. Audit of every feature

**Leaky** = used information from after the forecast moment (fixed, see section 2).
**Unsure** = probably fine, but we cannot prove the value we have equals the value
that was public at the forecast moment. **Safe** = known before the forecast moment.

### Opening-weekend model (`src/features.py`, `src/build_dataset.py`)

| Feature | Verdict | Reason |
|---|---|---|
| `log_wiki_d7`, `log_wiki_growth`, `wiki_missing` (Wikipedia views 1-7 days before release, growth vs days 29-56) | **Leaky, fixed** | Windows were grouped by IMDb id. A re-release shares the original's IMDb id, and views were downloaded around only one of the two dates, so 36 releases got views measured around the *other* release of the same title (for an original, that is views from years later). Now computed per release; those 36 become missing (flagged by `wiki_missing`). Found by the leakage test (section 3). Timing itself is fine: the last day counted is the Thursday UTC day, which ends exactly at the forecast moment. |
| `franchise_prev_log_open`, `franchise_prev_missing`, `is_franchise` (previous installment's opening) | **Leaky (minor), fixed** | Counted any film *released* earlier, even if its opening weekend had not happened yet. *Interstellar*'s Wednesday limited opening fed its own Friday "previous installment". Now a film counts only once its opening weekend has been reported (the Monday after) at least a day before the new release. |
| `director_prev_log_open`, `cast_prev_log_open` (+ `_missing` flags) | **Leaky (minor), fixed** | Same rule as above (1 director value and 7 cast values changed, e.g. a cast member's film released two days earlier). |
| `log_theaters`, `log_theaters_sq` | **Unsure** | Opening theater count from Box Office Mojo's weekend chart (published Sunday). Studios announce it Wednesday/Thursday and the final number is normally the same, but we have no archive of the Thursday announcements to prove it. In live forecasts we must use the announced count. |
| `n_competitors` | **Unsure (same reason)** | Number of other films opening that weekend in 2,000+ theaters. The release schedule is public weeks ahead; the 2,000 cut uses their final theater counts. |
| `log_budget`, `budget_missing` | **Unsure** | From the team's TMDB export (download date unknown) or Box Office Mojo. Budgets are usually reported before release but can be revised later. |
| `is_sequel_kw` | **Unsure** | TMDB keyword "sequel", from a later snapshot. Being a sequel is known in advance, but keywords are user-edited. |
| `rating`, genre flags `g_*`, `runtime`, `english` | Safe | MPA rating, genres, runtime and language are public before release. |
| `month`, `holiday_weekend`, `covid_era` | Safe | Calendar. (`covid_era` is defined with hindsight but is 0 for every test film.) |
| `year_trend` | Safe | Calendar; not in the final model. |

### Weekend-to-weekend (drop) model (`weekend_pairs` in `src/features.py`)

| Feature | Verdict | Reason |
|---|---|---|
| `log_prev_gross`, `log_prev_theaters`, `log_prev_avg` | Safe | Last weekend's actuals, public by Monday. |
| `prev_share_kept`, `prev_share_missing`, `week_n` | Safe | Built with `shift(1)` / `shift(2)` within each film, sorted by week; the current weekend is never included. |
| `weekday_hold` (Mon-Wed gross / last weekend) | Safe, with a timing assumption | Wednesday actuals are published Thursday, before the forecast moment; Thursday's are not used. |
| `prev_sun_fri`, `daily_missing` | Safe | Days of last weekend. |
| `theater_change_ratio` | **Unsure** | Uses the theater count for the weekend being forecast (as the teammate's model does). Same issue as `log_theaters`. |
| `n_new_wide` | **Unsure** | New films that weekend in 2,000+ theaters (schedule known; final counts used). |
| `target_holiday`, `post_holiday`, `target_december` | Safe | Calendar. |
| `rating`, `g_*`, `is_franchise`, `covid_era` | Safe | Pre-release facts (see above). |

### Pipeline checks (the ten questions)

| Check | Verdict | What we found |
|---|---|---|
| 1. Full-dataset statistics as features | Safe | No `groupby().transform('mean')` over all films. The only group counts are same-weekend counts (competitors), which are schedule information. |
| 2. Current row inside its own feature | Fixed | Track-record features exclude the film itself, but a film could feed its own record through an earlier limited release (*Interstellar*); fixed with the "weekend must be reported" rule. |
| 3. Unsorted data | Safe | Track records loop over films sorted by release date; weekend pairs are sorted by film and week before `shift`. |
| 4. Stats that should reset | Not applicable | Career track records are meant to accumulate across years. |
| 5. Information from after the forecast moment | **Leaky, fixed: the MARKET price** | The market price was read at "event end − 2.5 days", assuming every event ends Sunday 12:00 UTC. Of the 243 matched events, 120 end Monday 12:00 UTC, so their price was read on **Saturday 00:00 UTC**, after Thursday previews and most of Friday were known; 163 in total were read after Friday 00:00 UTC (section 4 shows the table). This made the market look better than it was. Now read at Friday 00:00 UTC of the Box Office Mojo weekend (`src/market_snapshot.py`). TMDB revenue, ratings and popularity were already dropped. |
| 6. Preprocessing fit on all data | Safe | Medians for missing values, standardization, recency weights and the spread model are fit inside `LogNormalModel.fit` on training rows only. |
| 7. Random train/test split | Safe | Rolling backtest by date (training ends 7 days before each event) and a fixed split (train before 2026, test 2026). |
| 8. Tuning on the test set | **Unsure (disclosed)** | Model versions were chosen on 2023 films (`dev_eval.py`), but we looked at the 2024-2026 Polymarket results many times while building, and some choices (the market+model stacking rule, how many earlier events it needs) were made after seeing them. Nothing was changed after this audit. The only truly unseen data are events from December 2026 on. |
| 9. Duplicate rows | Fixed | Re-releases share an IMDb id; they are flagged and kept out of training and track records. The Wikipedia leak above was exactly a duplicate-join problem. A test film is never in its own training set. |
| 10. Timestamps | Safe after fix | Wikipedia days are UTC; the last day counted ends at Friday 00:00 UTC. Box Office Mojo dates are US dates. The market snapshot is now tied to the actual weekend, not to the event's end date. |

**Two further notes.** (a) Our film list contains films that *ever* reached 600
theaters, which depends on the future for limited releases. The leakage test
below shows this does not change any feature; it does affect the reference model
`opening_v0_first_try`, which trains on all films. (b) The team's pre-2015 history
(all-time top-1000 openings) keeps only openings above about $22.7M. This is a fixed
cut, not information about the film being predicted, but it makes older directors'
and actors' track records look larger than they were.
""")

md("""
## 2. Changes made

1. **Market price at the fair time** (`src/market_snapshot.py`, new): Friday 00:00
   UTC of the weekend, from the cached hourly price history. A price older than 48
   hours counts as missing. The backtest and the evaluation use it (`p_snapshot`).
2. **Wikipedia windows per release, not per IMDb id** (`src/build_dataset.py`).
3. **Track-record rule** (`_prior_mean` in `src/features.py`): an earlier film counts
   only once its opening weekend has been reported.
4. **`build_dataset.build()`** is now a function, so the leakage test can rebuild the
   data from a cut-off copy. The rebuilt pre-audit table is byte-identical to the
   old `films.csv`, so the "before" numbers are reproducible.
5. **Leakage test** (`src/leakage_test.py`, new) and **honest evaluation**
   (`src/honest_eval.py`, new).
6. Nothing else: the models, features and target were not changed.
""")

md("""
## 3. Leakage test

For five cutoff Fridays D, all features are built twice: from the full data, and
from only the data that existed by D's weekend (films released by D, weekend
charts up to the weekend starting on D, daily grosses and Wikipedia views up to
that Sunday). Every film released by D and every weekend pair up to D's weekend
must have identical features in both. A planted leak (a director's average
opening over *all* films) checks that the test can fail.
""")
code("""
lt = pd.read_csv(DATA / 'leakage_test.csv')
real = lt[~lt.table.str.startswith('planted')]
summary = real.groupby(['cutoff', 'table']).agg(features=('feature', 'size'),
    rows_compared=('rows_compared', 'first'), features_failed=('result', lambda r: (r == 'FAIL').sum()))
planted = lt[lt.table.str.startswith('planted')].set_index('cutoff')[['rows_different', 'result']]
display(summary)
display(planted.rename(columns={'rows_different': 'films where planted leak differs'}))
print(f"real features: {(real.result == 'PASS').sum()} checks passed, {(real.result == 'FAIL').sum()} failed")
""")
md("""
**Result:** all feature checks pass at every cutoff, and the planted leak is caught at
every cutoff. Before the Wikipedia fix the same test failed on `log_wiki_d7`,
`log_wiki_growth` and `wiki_missing` (2-10 films per cutoff).

**What the test cannot see.** It compares "before D" with "everything", so it misses
leaks between two films that both opened before D. The track-record timing issue
(a film released on Wednesday feeding a film released two days later) is that kind
of leak. It was found by reading the code, not by the test, which is why the
pre-audit rule also passes (`leakage_test_pre_audit.csv`). It also cannot check
the undated tables (TMDB budget, cast, keywords), which is why those are "unsure".
""")

md("""
## 4. Honest test: train before 2026, test on 2026 Polymarket events

One split, decided in advance. Training uses films and weekends whose results were
public before 2026-01-01; the test is every resolved 2026 weekend event we could
match to Box Office Mojo. All forecasters are scored on the **same contracts**
(brackets that had a price at both the old and the fair snapshot time).

- **Brier** and **log loss** per bracket contract (lower is better; log loss clips
  probabilities to [0.001, 0.999]).
- **Brier skill score** against **climatology**: the distribution of all
  training-period openings (or weekend-to-weekend changes), ignoring which film it
  is; the box-office version of "always predict the average". Positive = better
  than climatology. For later weekends, climatology is the teammate's "average" model.
- **Equal odds** = 1 / number of brackets.
""")
code("""
sc = pd.read_csv(DATA / 'honest_eval_scores.csv')
names = {'market_old_snapshot_norm': 'market, OLD snapshot (often Saturday), normalized',
         'market_fair_norm': 'market, fair snapshot (Friday 00:00 UTC), normalized',
         'market_fair': 'market, fair snapshot, raw price',
         'equal_odds': 'equal odds',
         'opening_model': 'our opening model (after fixes)',
         'opening_model_pre_audit': 'our opening model (before fixes)',
         'climatology_opening': 'climatology',
         'drop_model': 'our drop model (after fixes)',
         'drop_model_pre_audit': 'our drop model (before fixes)',
         'drop_team_regression': "teammate's regression",
         'climatology_drop': "climatology (= teammate's average)"}
t = sc[sc.forecaster.isin(names)].assign(forecaster=lambda d: d.forecaster.map(names))
t[['brier', 'log_loss', 'brier_skill_vs_climatology']] = t[['brier', 'log_loss',
    'brier_skill_vs_climatology']].round(4)
t.sort_values(['set', 'brier'])
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
for ax, s in zip(axes, ['opening', 'later weekends']):
    d = t[t.set == s].sort_values('brier', ascending=False)
    colors = [ORANGE if f.startswith('market') else GRAY if ('climatology' in f or 'equal' in f)
              else AQUA if 'teammate' in f else BLUE for f in d.forecaster]
    ax.barh(d.forecaster, d.brier, color=colors, height=0.65)
    for i, v in enumerate(d.brier):
        ax.text(v, i, f'  {v:.3f}', va='center', fontsize=8, color=INK2)
    ax.set_title(f'2026 test, {s}'); ax.grid(axis='y', visible=False)
    ax.set_xlabel('Brier score per contract (lower is better)')
plt.tight_layout(); plt.show()
""")
md("""
Orange = market, blue = our models, aqua = the teammate's regression, gray = naive baselines. `n` = the contracts and
events columns in the table above.
""")

md("### When was the old market price read?")
code("""
snap = pd.read_csv(DATA / 'pm_snapshots.csv')
ev = snap.groupby('event_id').old_snapshot_hours_after_friday.first()
(ev.round(0).value_counts().sort_index().rename_axis('old snapshot: hours after Friday 00:00 UTC')
   .rename('events').to_frame())
""")
md("""
0 = the fair time. +12 = Friday noon UTC (morning in the US, after Thursday previews are
reported); +24 = Saturday 00:00 UTC (Friday evening in the US, most of Friday known).
Negative values were read too early (harmless for leakage, but a stale price).
""")

md("### Before vs after the fixes")
code("""
b = sc.set_index(['set', 'forecaster']).brier
rows = []
for s, mdl in [('opening', 'opening_model'), ('later weekends', 'drop_model')]:
    rows.append({'set': s, 'what': 'our model', 'before fixes': b[(s, mdl + '_pre_audit')],
                 'after fixes': b[(s, mdl)]})
    rows.append({'set': s, 'what': 'market (normalized)', 'before fixes': b[(s, 'market_old_snapshot_norm')],
                 'after fixes': b[(s, 'market_fair_norm')]})
ba = pd.DataFrame(rows); ba['change'] = ba['after fixes'] - ba['before fixes']
ba.round(4)
""")
md("""
- **Our models barely moved** (changes in the fourth decimal). The feature leaks were
  real but touched few films, and none of the 2026 test films.
- **The market comparison moved a lot.** Read at the fair time, the market's Brier
  score is roughly 0.007-0.009 worse. The old snapshot gave the market up to a day
  of extra information, so the "gap" between us and the market was exaggerated.
  The market is still far better than our model.
""")

md("### Rolling backtest 2024-2026, before vs after")
code("""
new = pd.read_csv(DATA / 'backtest_contracts.csv')
old = pd.read_csv(DATA / 'backtest_contracts_pre_audit.csv')
def brier(p, y): return float(np.mean((p - y) ** 2))
rows = []
for label, d in [('before fixes', old), ('after fixes', new)]:
    for s, m in [('opening', 'p_opening_model'), ('later weekends', 'p_drop_model')]:
        g = d[d.weekend_kind == 'opening'] if s == 'opening' else d[d.weekend_kind != 'opening']
        rows.append({'version': label, 'set': s, 'events': g.event_id.nunique(), 'contracts': len(g),
                     'market raw': brier(g.p_market, g.outcome),
                     'market normalized': brier(g.p_market_norm, g.outcome),
                     'our model': brier(g[m], g.outcome)})
pd.DataFrame(rows).round(4)
""")
md("""
The event count drops slightly after the fix (from 237 to 228 events: some events
had no price within 48 hours before their Friday). Same pattern as the fixed split: model unchanged, market
noticeably worse at the fair time, market still clearly better than the model.
""")

md("## 5. Calibration on the 2026 test")
code("""
cal = pd.read_csv(DATA / 'honest_eval_calibration.csv')
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
for ax, s, mdl in [(axes[0], 'opening', 'opening_model'), (axes[1], 'later weekends', 'drop_model')]:
    ax.plot([0, 1], [0, 1], color=GRAY, ls='--', lw=1.2, label='perfect calibration')
    for f, color, lab in [('market (fair time, normalized)', ORANGE, 'market (fair time)'),
                          (mdl, BLUE, 'our model')]:
        c = cal[(cal.set == s) & (cal.forecaster == f)]
        ax.plot(c.avg_forecast, c.share_won, marker='o', ms=6, lw=2, color=color, label=lab)
    ax.set_title(f'2026 test, {s}'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel('Forecast probability'); ax.set_ylabel('Share that resolved YES')
    ax.legend(frameon=False, loc='upper left')
plt.tight_layout(); plt.show()
cal.round(3)
""")
code("""
cont = pd.read_csv(DATA / 'honest_eval_continuous.csv').T.rename(columns={0: 'value'})
cont.round(3)
""")
md("""
Two different pictures:
- On **all 150 wide releases of 2026**, the opening model's ranges are well
  calibrated: about 50% of films land inside its 50% range, 80% inside its 80% range,
  95% inside its 95% range.
- On the **films Polymarket lists**, our model is overconfident: brackets it rates
  highly win less often than it says. Polymarket lists the films with the most
  buzz, and for those the market knows things we don't (presales, tracking).
""")

md("## 6. Betting check (would the model have made money?)")
code("""
bets = pd.read_csv(DATA / 'honest_eval_betting.csv')
bets.round(3)
""")
md("""
Rule: buy one YES share whenever the model's probability is above the cost of a
share, where cost = fair-time price + half the bid/ask spread, plus a 1% fee.
- **Spread:** the historical price series has no bid/ask, so we test three
  assumed half-spreads: 0, 1¢, and 2.7¢ (half the median spread we measured on live
  box-office brackets on Dec 5, 2026, in `pm_active.csv`).
- **Fee:** these markets' API data list a fee schedule with rate 0.01, charged to
  the taker. We apply 1% of the price paid. Polymarket's exact fee formula may differ
  slightly; check the market page before betting.
- **Sample size:** see the `bets` and `events_with_bets` columns. Bets within one
  event are not independent, so the 95% interval is a bootstrap over events.

**Result:** the model alone loses money in every version, and more as the spread
grows. Most intervals still include zero (the sample is small: about 100-250 bets
in 80-100 events), so the data cannot prove a loss in every case, but with the
realistic 2.7¢ half-spread the opening-model loss is clearly below zero, and there
is no sign of a profit anywhere. The model should not be used on its own to pick bets.
""")

md("""
## 7. What this means, in plain English

1. **Our model uses only information from before the weekend.** We checked every
   feature by hand and with an automatic test that rebuilds the data as it looked on
   five past dates. We found and fixed three leaks. Two were in the model
   (Wikipedia views from a later re-release; a film's own early limited opening
   counted as its track record), and both were tiny. The big one was in the
   **comparison**: the market's price was often read on Saturday, after Thursday
   previews and Friday's gross were known.
2. **With a fair comparison, the market still wins clearly.** On the 2026 test,
   Brier score per contract: market about 0.090 vs our model 0.162 for openings,
   0.110 vs 0.150 for later weekends. That is the expected result: the market
   sees presales, tracking and previews; we see theater counts, budgets, Wikipedia
   views and track records.
3. **Our model does carry real information.** It beats climatology clearly
   (Brier skill about +0.15 for openings, +0.13 for later weekends), and its ranges
   are well calibrated on all 2026 wide releases. Our drop model also beats the
   teammate's regression on the same contracts (0.150 vs 0.179).
4. **Our model is overconfident on the buzzy films Polymarket lists.** For openings
   it does worse than "equal odds" on those brackets (0.162 vs 0.142); for later
   weekends it is slightly better (0.150 vs 0.154). On its own it loses money after
   the spread and fees.
5. **Two earlier claims are withdrawn.** (a) The "favourite-longshot bias" we
   reported mostly disappears at the fair snapshot time (notebook 02, section 4).
   (b) Adding our model to the market does not reliably improve on the market
   alone.
6. **How we will bet.** Start from the market price (normalized). Use the model only
   as a cross-check, and treat a large disagreement as a reason to look for what we
   are missing, not as an edge. Keep stakes small. Record every bet before the
   result is known.
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
out = Path(__file__).parent / '03_leakage_audit.ipynb'
nbf.write(nb, out); print('wrote', out)
