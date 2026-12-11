"""Generates exploratory/01_exploratory_analysis.ipynb (run, then execute with
jupyter nbconvert --execute). Kept as a script so the notebook is reproducible."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Exploratory analysis: box office brackets on Polymarket

**Question for this phase:** what does the data say about the size of a film's
opening (and second) weekend, and how good is the market at pricing it?

All numbers below are computed from `data/processed/` (built by the scripts in
`src/`, see `data/SOURCES.md`). Nothing is typed in by hand. Re-run top to bottom
to reproduce.

**Our events (betting window Dec 7-21):**
- *Dune: Part Three* opening weekend (Dec 18-20): valid
- *Avengers: Doomsday* opening weekend (Dec 18-20): valid
- *Focker-In-Law* 2nd weekend, *Violent Night 2* opening, *Above the Below* opening:
  all for Dec 4-6, which closes **before** the window opens, so they need replacing.
  Likely replacements are the second-weekend markets for Dec 11-13 (section 5).
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path('..') / 'data' / 'processed'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'   # validated categorical slots 1-3
GRAY, INK, INK2 = '#b3b3b3', '#191919', '#666666'
plt.rcParams.update({
    'figure.figsize': (8, 4.2), 'figure.dpi': 110, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': '#ececec',
    'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.titlelocation': 'left',
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlecolor': INK})
M = 1e6

films = pd.read_csv(DATA / 'films.csv', parse_dates=['release_date'])
weekends = pd.read_csv(DATA / 'bom_weekends.csv')
pm_ev = pd.read_csv(DATA / 'pm_events.csv')
pm_mk = pd.read_csv(DATA / 'pm_markets.csv')
pm_live = pd.read_csv(DATA / 'pm_active.csv')

# Analysis set: first-run films (no re-releases) with a known opening weekend
f = films[~films.is_rerelease & films.target_opening_gross.notna()].copy()
f['log_open'] = np.log10(f.target_opening_gross)
wide = f[f.opening_theaters_chart >= 2000].copy()   # roughly the films Polymarket lists
print(f'first-run films with an opening: {len(f)}   wide (>=2,000 theaters): {len(wide)}')
print(f'release years {f.year.min()}-{f.year.max()}')
""")

md("## 1. What is in the data")
code("""
fig, ax = plt.subplots()
counts = wide.groupby('year').size()
ax.bar(counts.index, counts.values, color=BLUE, width=0.8)
ax.set_title('Wide releases per year (opening in 2,000+ theaters)')
ax.set_xlabel('Release year'); ax.set_ylabel('Films')
plt.show()
counts.to_frame('wide releases').T
""")
md("""
2020-21 are the COVID years (theaters closed or limited). Treat them with care:
either drop them or add a flag when modelling.
""")

md("## 2. The target: opening-weekend gross")
code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(wide.target_opening_gross / M, bins=50, color=BLUE)
axes[0].set_title('Opening gross ($M), raw'); axes[0].set_xlabel('$M'); axes[0].set_ylabel('Films')
axes[1].hist(wide.log_open, bins=40, color=BLUE)
axes[1].set_title('Opening gross, log10 scale'); axes[1].set_xlabel('log10($)')
ticks = [6, 7, 8, 8.5]
axes[1].set_xticks(ticks, ['$1M', '$10M', '$100M', '$316M'])
plt.tight_layout(); plt.show()
print((wide.target_opening_gross / M).describe(percentiles=[.1, .25, .5, .75, .9]).round(1).rename('opening, $M'))
""")
md("""
The raw gross is heavily right-skewed (a few blockbusters); on a log scale it is
close to bell-shaped. **Model log(gross)**. A regression on the log scale with
roughly normal errors gives a full probability distribution, which is exactly
what we need to price every bracket of a Polymarket ladder.
""")

md("## 3. What moves the opening? (only information known before release)")
code("""
def scatter(ax, x, y, title, xlabel, logx=False):
    ok = x.notna() & y.notna()
    ax.scatter(x[ok], y[ok], s=10, color=BLUE, alpha=0.45, linewidths=0)
    if logx: ax.set_xscale('log')
    r = np.corrcoef(np.log10(x[ok]) if logx else x[ok], y[ok])[0, 1]
    ax.set_title(f'{title}  (r = {r:.2f}, n = {ok.sum()})', fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_yticks([6, 7, 8], ['$1M', '$10M', '$100M'])

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
scatter(axes[0], wide.opening_theaters_chart, wide.log_open, 'Theaters', 'Opening theaters')
budget = wide.budget_tmdb.fillna(wide.budget_bom)
scatter(axes[1], budget, wide.log_open, 'Budget', 'Budget ($, log)', logx=True)
if 'wiki_views_d7' in wide:
    scatter(axes[2], wide.wiki_views_d7, wide.log_open, 'Wikipedia views, 7 days pre-release',
            'views (log)', logx=True)
else:
    axes[2].set_title('Wikipedia pageviews: not built yet', fontsize=10)
axes[0].set_ylabel('Opening gross (log)')
plt.tight_layout(); plt.show()
print(f'budget known for {budget.notna().mean():.0%} of wide films')
""")
md("""
Theater count is known about a week before release (studios announce it), budget
is reported in advance for most studio films, and Wikipedia views measure
pre-release interest. The correlations above say how much each one helps on its own.
""")

code("""
def by_group(col, title, top=None, min_n=15):
    g = wide.groupby(col).target_opening_gross.agg(['median', 'size'])
    g = g[g['size'] >= min_n].sort_values('median')
    if top: g = g.tail(top)
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(g) + 1))
    ax.barh(g.index.astype(str), g['median'] / M, color=BLUE, height=0.7)
    for i, (m, n) in enumerate(zip(g['median'], g['size'])):
        ax.text(m / M, i, f'  ${m/M:.0f}M (n={n})', va='center', fontsize=8, color=INK2)
    ax.set_title(title); ax.set_xlabel('Median opening ($M)'); ax.grid(axis='y', visible=False)
    plt.show()

import calendar
wide['month_name'] = wide.month.map(lambda m: calendar.month_abbr[int(m)])
by_group('month_name', 'Median opening by release month')
by_group('mpa', 'Median opening by MPA rating')
g = wide.assign(genre=wide.genres.str.split('|')).explode('genre')
gg = g.groupby('genre').target_opening_gross.agg(['median', 'size'])
gg = gg[gg['size'] >= 30].sort_values('median')
fig, ax = plt.subplots(figsize=(8, 0.35 * len(gg) + 1))
ax.barh(gg.index, gg['median'] / M, color=BLUE, height=0.7)
for i, (m, n) in enumerate(zip(gg['median'], gg['size'])):
    ax.text(m / M, i, f'  ${m/M:.0f}M (n={n})', va='center', fontsize=8, color=INK2)
ax.set_title('Median opening by genre (a film can count in several)'); ax.set_xlabel('$M')
ax.grid(axis='y', visible=False); plt.show()
""")

code("""
by_group('n_wide_openers_same_weekend', 'Median opening by number of other wide openers that weekend', min_n=10)
""")

md("""
## 4. Our two valid events: Dune: Part Three and Avengers: Doomsday

Both open on **the same weekend (Dec 18-20)**, so they compete for screens and
audiences. Below: how earlier films in each franchise opened, and what the market
currently implies (prices from `pm_active.csv`, quoted at the time shown).
""")
code("""
comps = weekends[(weekends.weeks_in_release == 1) & weekends.occasion.isna() &
                 weekends.release.str.match(r'^(Dune|Avengers)', na=False) &
                 ~weekends.release.str.contains('IMAX|Re-release|Encore', na=False) &
                 (weekends.theaters >= 2000)]
comps = comps[['release', 'year', 'dates', 'weekend_gross', 'theaters']].sort_values('year')
comps.assign(weekend_gross_M=(comps.weekend_gross / M).round(1)).drop(columns='weekend_gross')
""")
code("""
def live_ladder(slug_start, title, comps_M):
    m = pm_live[pm_live.slug.str.startswith(slug_start)].copy()
    m = m[m.slug == m.slug.iloc[0]]
    m['mid'] = (m.best_bid.fillna(0) + m.best_ask) / 2
    m = m.sort_values('low_m', na_position='first')
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(m.bracket, m.mid, color=BLUE, width=0.7)
    for i, v in enumerate(m.mid):
        ax.text(i, v, f'{v:.0%}', ha='center', va='bottom', fontsize=8, color=INK2)
    ax.set_title(title); ax.set_ylabel('Market probability (mid-price)')
    ax.set_ylim(0, 1); ax.grid(axis='x', visible=False)
    ax.text(1, -0.28, 'Earlier films: ' + ', '.join(f'{k} \\\\${v:.0f}M' for k, v in comps_M.items()),
            transform=ax.transAxes, ha='right', fontsize=8, color=INK2)
    plt.show()
    print(f"quoted {m.quoted_utc.iloc[0]}  sum of mid-prices = {m.mid.sum():.2f}  "
          f"(a consistent ladder sums to about 1; gaps come from wide bid-ask spreads)")
    return m[['bracket', 'best_bid', 'best_ask', 'mid', 'volume_usd']]

cg = comps.set_index('release').weekend_gross / M
live_ladder('dune-part-three-opening-weekend', 'Dune: Part Three: market bracket prices',
            {k: v for k, v in cg.items() if k.startswith('Dune')})
""")
code("""
live_ladder('avengers-doomsday-opening-weekend-box-office', 'Avengers: Doomsday: market bracket prices',
            {k: v for k, v in cg.items() if k.startswith('Avengers')})
""")
md("""
**What to look for** (at the quote time printed above; prices move): the market
puts most of its weight on Dune: Part Three opening above Part Two's $82.5M, and on
Avengers: Doomsday beating Endgame's $357M record.
For films this big, studios' tracking and presale numbers (which we do not have)
drive the price, so our edge here is probably small. Size these bets small, or
hold cash, unless the model disagrees by a lot *and* we can explain why.
""")

md("""
## 5. Second weekends: where our data is strongest

For a 2nd-weekend market the opening is already known, so the forecast reduces
to one number: **the drop from weekend 1 to weekend 2**.
""")
code("""
d = wide.dropna(subset=['target_weekend2_drop']).copy()
d = d[(d.target_weekend2_drop > -1) & (d.target_weekend2_drop < 1)]
fig, ax = plt.subplots()
ax.hist(d.target_weekend2_drop * 100, bins=50, color=BLUE)
ax.axvline(d.target_weekend2_drop.median() * 100, color=INK, lw=1.5, ls='--')
ax.text(d.target_weekend2_drop.median() * 100, ax.get_ylim()[1] * 0.92,
        f'  median {d.target_weekend2_drop.median():.0%}', fontsize=9, color=INK)
ax.set_title(f'Weekend-2 drop, wide releases (n={len(d)})')
ax.set_xlabel('% drop from opening weekend'); ax.set_ylabel('Films')
plt.show()
""")
code("""
d['december'] = d.month == 12
d['horror'] = d.genres.str.contains('Horror', na=False)
d['size'] = pd.cut(d.target_opening_gross / M, [0, 10, 30, 80, 1e9],
                   labels=['<$10M', '$10-30M', '$30-80M', '$80M+'])
tbl = pd.concat({
    'by opening size': d.groupby('size', observed=True).target_weekend2_drop.agg(['median', 'size']),
    'December release': d.groupby('december').target_weekend2_drop.agg(['median', 'size']),
    'Horror': d.groupby('horror').target_weekend2_drop.agg(['median', 'size']),
})
tbl['median'] = (tbl['median'] * 100).round(0).astype(int).astype(str) + '%'
tbl
""")
code("""
dec = d[d.december].sort_values('release_date', ascending=False)
dec[['title', 'release_date', 'target_opening_gross', 'target_weekend2_gross', 'target_weekend2_drop']] \\
    .head(15).assign(target_weekend2_drop=lambda x: (x.target_weekend2_drop * 100).round(0)) \\
    .rename(columns={'target_weekend2_drop': 'drop_%'})
""")
md("""
The December rows matter for us: the replacement events would be 2nd weekends on
Dec 11-13, just before the holidays. Compare the December median with the
overall median above before assuming a 'normal' drop.
""")

md("""
## 6. Is the market well calibrated? (the bar we have to beat)

For every resolved Polymarket bracket contract we have the YES price at Friday 00:00
UTC of the weekend (Thursday 7pm US Eastern, before Thursday-preview grosses are
reported) and whether it won. If the market is well calibrated, contracts priced at
20c should win about 20% of the time. Only standard 3-day weekends matched to Box
Office Mojo are used (the Friday is taken from the Box Office Mojo weekend).

*Corrected in the leakage audit (notebook 03):* an earlier version of this section
read many prices on Saturday 00:00 UTC, after previews and most of Friday were
known, which made the market look better calibrated than it was.
""")
code("""
mk = pm_mk.merge(pm_ev[['event_id', 'weekend_days', 'volume_usd']].rename(
    columns={'volume_usd': 'event_volume'}), on='event_id')
mk = mk[mk.weekend_kind.notna() & (mk.weekend_kind != 'other_weekend') & (mk.weekend_days == 3)]
# fair-time price: Friday 00:00 UTC of the Box Office Mojo weekend (src/market_snapshot.py).
# The earlier version used p_fri0000utc, which for many events was read on Saturday
# (leakage audit, notebook 03).
snap = pd.read_csv(DATA / 'pm_snapshots.csv')[['market_id', 'p_snapshot']]
mk = mk.merge(snap, on='market_id').dropna(subset=['p_snapshot', 'resolved_yes'])
mk['p'] = mk.p_snapshot
bins = [0, .05, .15, .3, .5, .7, .85, .95, 1.0001]
mk['bin'] = pd.cut(mk.p, bins, right=False)
cal = mk.groupby('bin', observed=True).agg(price=('p', 'mean'), won=('resolved_yes', 'mean'), n=('p', 'size'))
fig, ax = plt.subplots(figsize=(5.5, 5.2))
ax.plot([0, 1], [0, 1], color=GRAY, lw=1.2, ls='--', label='perfect calibration')
ax.plot(cal.price, cal.won, color=BLUE, lw=2, marker='o', ms=7, label='Polymarket')
for _, r in cal.iterrows():
    ax.annotate(f'n={int(r.n)}', (r.price, r.won), textcoords='offset points', xytext=(6, -12),
                fontsize=8, color=INK2)
ax.set_xlabel('Market price at Friday 00:00 UTC'); ax.set_ylabel('Share that resolved YES')
ax.set_title('Market calibration, resolved bracket contracts'); ax.legend(frameon=False, loc='upper left')
ax.set_xlim(0, 1); ax.set_ylim(0, 1); plt.show()
brier = ((mk.p - mk.resolved_yes) ** 2).mean()
n_ev = mk.groupby('event_id').size()
naive = (((1 / mk.event_id.map(n_ev)) - mk.resolved_yes) ** 2).mean()
print(f'contracts: {len(mk)}  events: {mk.event_id.nunique()}')
print(f'Brier score, market price:            {brier:.4f}')
print(f'Brier score, equal odds on brackets:  {naive:.4f}  (no-information baseline)')
""")
code("""
mk['type'] = np.where(mk.weekend_kind == 'opening', 'opening weekend', 'later weekend')
mk['liquidity'] = pd.qcut(mk.event_volume, 3, labels=['low volume', 'mid volume', 'high volume'])
def brier_by(col):
    g = mk.assign(sq=(mk.p - mk.resolved_yes) ** 2).groupby(col, observed=True)
    return pd.DataFrame({'brier': g.sq.mean(), 'contracts': g.size(),
                         'events': g.event_id.nunique(),
                         'brackets per event': g.size() / g.event_id.nunique()})
pd.concat({'weekend type': brier_by('type'), 'event volume': brier_by('liquidity')}).round(4)
""")
md("""
Lower Brier = better. This table tests the **edge hypothesis** from our proposal:
if low-volume and later-weekend markets have worse Brier scores, that is where a
model has room to beat the market. **Caution:** a per-contract Brier score depends
on how many brackets an event has and how close the outcome is to a bracket edge,
so differences between groups are suggestive, not proof. Compare a model and the
market on the *same* contracts. Our model's Brier score on the same contracts
(section 7, next phase) is what we compare with these numbers.
""")

md("""
## 7. Next steps (modelling phase)
1. **Baseline model:** linear regression of log10(opening) on log(theaters),
   log(budget), log(Wikipedia views), month, MPA, genre flags, number of competing
   openers. Cross-validate by year (train on earlier years, test on later ones).
2. **Bracket probabilities:** use the residual spread to turn the predicted log gross
   into a normal distribution, then integrate over each bracket.
3. **Backtest against the market:** compute the model's Brier score on the same
   resolved contracts as section 6 and compare with the market's.
4. **Second-weekend model:** regress the drop on opening size, genre, December, horror,
   and theater change; it is the best candidate for our replacement events.
5. **Franchise history** (director's and franchise's previous openings) as extra features.
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
out = Path(__file__).parent / '01_exploratory_analysis.ipynb'
nbf.write(nb, out); print('wrote', out)
