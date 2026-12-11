"""Generates exploratory/02_models_and_backtest.ipynb. Run the pipeline first:
  python src/dev_eval.py && python src/backtest.py
then: python exploratory/make_notebook_02.py && jupyter nbconvert --execute --inplace ...
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Models and backtest against Polymarket

**Goal:** turn data into a probability for every bracket of a Polymarket box-office
ladder, and compare it fairly with the market's own price. The market aggregates
presales, tracking and previews, so we expect it to be better; the point is an
honest, well-calibrated model, not a winning one (see notebook 03, leakage audit).

Report sections this notebook supports: *4. Method*, *5. Validation on past events*,
*8. Limitations*. Every number is computed below from files written by
`src/dev_eval.py` and `src/backtest.py`.

**How the validation avoids look-ahead**
- *Model choice* was made on a separate development period (train on films before
  2023, test on 2023 films), never on the Polymarket events.
- *Backtest*: each Polymarket event (2024-2026) is predicted by a model trained only
  on films / weekends that ended at least 7 days earlier.
- *Market benchmark*: the YES price at Friday 00:00 UTC of the weekend (Thursday
  7pm US Eastern), before Thursday previews or any weekend gross are reported.
  *Corrected in the leakage audit:* earlier versions read many prices on Saturday
  00:00 UTC, which made the market look better than it was (notebook 03).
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
dev = pd.read_csv(DATA / 'dev_eval.csv')
summ = pd.read_csv(DATA / 'backtest_summary.csv')
bt = pd.read_csv(DATA / 'backtest_contracts.csv')
""")

md("""
## 1. The two models

| | Opening-weekend model | Weekend-to-weekend (drop) model |
|---|---|---|
| Predicts | log10(opening gross) | log10(this weekend / last weekend) |
| Trained on | wide releases (1,000+ theaters), 2015 onward | consecutive weekends of wide releases |
| Inputs | theater count (+ curvature), budget, Wikipedia views 7 days before release and their growth, franchise's previous opening, director's and top-3 cast's previous openings, month, rating, genres, competing openers, holiday weekend, COVID flag | last weekend's gross, theaters, per-theater average, **Mon-Wed gross vs last weekend**, **Sunday/Friday ratio**, theater change, previous week's hold, holiday/December/post-holiday, new wide openers, genre flags, rating |
| Method | ridge regression, recent years weighted more (half-life 3 years) | same |
| Uncertainty | normal error; spread depends on film size | same |
| Baselines | first version (all films, year trend) | teammate's two models from `second_weekend_model.py` (average; regression on opening size + theater change) |

A bracket's probability is the area of the predicted distribution between the
bracket's bounds.
""")

md("## 2. Model selection on the development period (2023 films)")
code("""
show = dev[dev.variant.str.contains('hetero')].copy()
show[['bias', 'rmse', 'loglik', 'sigma']] = show[['bias', 'rmse', 'loglik', 'sigma']].round(3)
show
""")
md("""
Lower RMSE and higher log-likelihood are better (both on the log10 scale; an RMSE of
0.12 means a typical miss of about 30%). In the drop model, the daily-gross features
(Mon-Wed hold, Sunday/Friday) and the extra calendar/genre features clearly beat the
teammate's specification, which in turn beats the plain average.
""")

md("## 3. Backtest against Polymarket (resolved events 2024-2026)")
code("""
pd.set_option('display.max_colwidth', 80)
s = summ.copy(); s['brier'] = s.brier.round(4)
s[['set', 'scorer', 'brier', 'contracts', 'events', 'note']].fillna('')
""")
code("""
def bar(set_name, title):
    d = summ[summ.set == set_name].sort_values('brier', ascending=False)
    mk = d[d.scorer.str.startswith('market (')].brier.iloc[0]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1))
    colors = [ORANGE if s.startswith('market') else BLUE for s in d.scorer]
    ax.barh(d.scorer, d.brier, color=colors, height=0.65)
    ax.axvline(mk, color=INK, lw=1.2, ls='--')
    for i, v in enumerate(d.brier):
        ax.text(v, i, f'  {v:.4f}', va='center', fontsize=8, color=INK2)
    ax.set_title(title); ax.set_xlabel('Brier score per bracket contract (lower is better)')
    ax.grid(axis='y', visible=False)
    ax.text(mk, len(d) - 0.4, ' market', fontsize=8, color=INK)
    plt.show()
bar('opening', 'Opening weekends: Brier score by forecaster')
bar('later weekends', 'Later weekends: Brier score by forecaster')
""")
md("""
Orange = market-based forecasts, blue = our models (alone or combined with the market).
""")

md("""
## 3b. Are the differences bigger than noise?
Paired bootstrap over events (`src/significance.py`): resample whole events 5,000
times and recompute the Brier difference. A negative difference means the second
forecaster is better; if the 95% interval excludes 0, the difference is unlikely to
be luck.
""")
code("""
sig = pd.read_csv(DATA / 'backtest_significance.csv')
sig[['brier_diff', 'ci_low', 'ci_high', 'share_of_resamples_b_better']] = sig[
    ['brier_diff', 'ci_low', 'ci_high', 'share_of_resamples_b_better']].round(4)
sig
""")
md("""
**What we can and cannot claim** (numbers after the leakage audit)
- Normalizing the market's bracket prices to sum to 1 is a reliable improvement
  over the raw price (both sets).
- Our weekend-to-weekend model beats both of the teammate's models by a clear
  margin.
- Combining our opening model with the market beats the *raw* price, but not the
  normalized or recalibrated market: there is **no evidence our model adds
  information** the market lacks. (Before the audit this looked "suggestive";
  that came from the leaky Saturday prices.)
- Adding the drop model to the market makes it slightly *worse* (interval
  excludes zero): the market already prices what the model knows.
""")

md("## 4. Calibration: our model vs the market on the same contracts")
code("""
def calib(ax, p, y, label, color):
    bins = [0, .05, .15, .3, .5, .7, .85, 1.0001]
    c = pd.DataFrame({'p': p, 'y': y}).assign(b=lambda d: pd.cut(d.p, bins, right=False))
    g = c.groupby('b', observed=True).agg(p=('p', 'mean'), y=('y', 'mean'), n=('p', 'size'))
    ax.plot(g.p, g.y, marker='o', ms=6, lw=2, color=color, label=label)

for kind, col in [('opening', 'p_opening_model'), ('later', 'p_drop_model')]:
    d = bt[bt.weekend_kind == 'opening'] if kind == 'opening' else bt[bt.weekend_kind != 'opening']
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color=GRAY, ls='--', lw=1.2, label='perfect calibration')
    calib(ax, d.p_market_norm, d.outcome, 'market (normalized)', ORANGE)
    calib(ax, d[col], d.outcome, 'our model', BLUE)
    ax.set_title(f'Calibration, {kind} weekends'); ax.set_xlabel('Forecast probability')
    ax.set_ylabel('Share that resolved YES'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc='upper left'); plt.show()
""")

code("""
# the same calibration, as numbers with sample sizes (market price, raw)
bins = [0, .05, .15, .3, .5, .7, .85, 1.0001]
rows = []
for kind, d in [('opening', bt[bt.weekend_kind == 'opening']), ('later', bt[bt.weekend_kind != 'opening'])]:
    g = d.assign(b=pd.cut(d.p_market, bins, right=False)).groupby('b', observed=True)
    rows.append(pd.DataFrame({'set': kind, 'avg price': g.p_market.mean().round(3),
                              'share won': g.outcome.mean().round(3), 'contracts': g.size(),
                              'events': g.event_id.nunique()}))
pd.concat(rows)
""")
md("""
**Reading the calibration**
- *Our model alone is overconfident*: brackets it rates highly win far less often than
  it says. On its own it must not be used for staking; the stacked forecast
  (market + model, refit on earlier events) is what we use.
- *The market is roughly calibrated at the fair time.* Brackets priced 70c and up
  won more often than their price in openings, but those bins hold only 16-22
  contracts. **Withdrawn claim:** before the audit we reported a clear
  "favourite-longshot bias" (30-50c brackets winning only 28%); with the price read at
  the fair time that pattern mostly disappears, so it was largely an artifact of the
  leaky Saturday price. Check the `contracts` column before trusting any bin.
""")

md("## 5. Where is the model furthest from the market? (largest errors)")
code("""
o = bt[bt.weekend_kind == 'opening'].groupby('event_id').agg(
    film=('film', 'first'), year=('year', 'first'), model_median_M=('mu_opening_model_M', 'first'))
won = bt[bt.outcome == 1].set_index('event_id')[['bracket']].rename(columns={'bracket': 'winning bracket'})
o = o.join(won)
o['model_median_M'] = o.model_median_M.round(1)
pm = pd.read_csv(DATA / 'pm_bom_matched.csv').set_index('event_id')[['bom_weekend_gross']]
o = o.join(pm); o['actual_M'] = (o.bom_weekend_gross / 1e6).round(1)
o['actual / model'] = (o.actual_M / o.model_median_M).round(2)
o.drop(columns='bom_weekend_gross').sort_values('actual / model').iloc[np.r_[0:6, -6:0]]
""")
code("""
print(f"median actual / model across Polymarket opening events: {o['actual / model'].median():.2f}")
""")
md("""
Read the table above: the largest under-predictions include an online-first
property (*Backrooms*), a blockbuster sequel whose size presales revealed
(*Deadpool & Wolverine*) and an overseas release (*Ramayana*); the largest
over-predictions are mid-size releases such as *Rule Breakers*, *Ella McCay* and the
faith sequel *I Can Only Imagine 2*. The median above shows a remaining systematic
under-prediction of the films Polymarket
chooses to list: listed films have more buzz than our features capture.
""")

md("""
## 6. Limitations (for report section 8)

1. **Missing information the market has.** Studio tracking and presales drive the
   price of big openings; we have no presale data. Theater counts are known only
   about two days before release, so a forecast made earlier must assume one.
2. **Resolution source.** Most markets resolve on The Numbers, which blocks
   automated download; our target comes from Box Office Mojo. They agreed on the
   winning bracket for 254 of 279 resolved events (one genuine disagreement).
3. **Franchise linking by title is noisy.** Reboots and spin-offs (e.g. an animated
   Spider-Man linked to a live-action one) get treated as sequels.
4. **Budget** is missing for part of the films and is a self-reported figure.
5. **Wikipedia views** are an imperfect proxy for interest and are missing for some
   films (no article, or the article was created late).
6. **Daily grosses** used for the drop model assume Monday-Wednesday actuals are
   public before Friday 00:00 UTC (they normally are; Thursday's are not used).
7. **Small test set.** 228 resolved weekend events with a fair-time price (140
   openings, 88 later weekends); differences in Brier score of a few thousandths
   are within noise.
8. **One model error with known shape:** a normal distribution on the log scale;
   real outcomes have fatter tails (surprise breakouts).
9. **We looked at the test events while building.** Model versions were chosen on
   2023 films, but the 2024-2026 Polymarket results were viewed many times during
   development. Only events from December 2026 on are truly unseen.
10. **Leakage audit.** Every feature was audited and an automatic leakage test was
   added; see notebook 03 for the table of leaky / safe / unsure features.
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
out = Path(__file__).parent / '02_models_and_backtest.ipynb'
nbf.write(nb, out); print('wrote', out)
