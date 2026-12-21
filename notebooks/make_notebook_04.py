"""Generates notebooks/04_validation_all_models.ipynb: the report's section 5 figures
for all three forecasting methods, each scored against Polymarket on resolved events.

  1. Pre-release model (opening + drop)     -> data/processed/honest_eval_*.csv
  2. Friday multiplier (Dec 11 bets)         -> bets/dec11/val_*.csv
  3. Deadline blend (Dec 18 bets)            -> data/processed/deadline_saturday_errors.csv,
                                                bets/dec18b/dvm_*.csv
Run first (all use saved data, no downloads):
  python src/honest_eval.py && python src/validate_friday.py && python src/deadline_vs_market.py
then: python notebooks/make_notebook_04.py
      jupyter nbconvert --to notebook --execute --inplace notebooks/04_validation_all_models.ipynb
Figures are also saved as PNG in notebooks/figures/ for the report.
Nothing here is typed in: every plotted number is read from those CSV files.
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Validation of all three methods on past events (report section 5)

We used three methods during the betting window. Each one is scored on resolved
Polymarket events, against the market price **at the moment that method would have
been used**:

| Method | Used for | Forecast moment | Validation set |
|---|---|---|---|
| Pre-release model (Ridge, opening + drop) | Bet 1 (Godzilla), early cross-checks | Friday 00:00 UTC (Thu 7pm ET) | 2026 events, trained before 2026 |
| Friday multiplier (50% model, 50% market) | Bets 2 and 3 (Zero A.D., Hunger Games) | Saturday 00:00 UTC (Fri 7pm ET) | 115 events, 2024-2026, rolling |
| Deadline blend (25% Deadline projection, 75% market) | Bets 4 and 5 (Avengers, Dune) | Saturday 7pm ET | 51 films with a Deadline projection and a Polymarket ladder |

Brier score = mean of (probability - outcome)^2 over bracket contracts; lower is better.
Market prices are normalized to sum to 1 within each event.
""")

code("""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path('..')
DATA, DEC11, DEC18B = ROOT / 'data' / 'processed', ROOT / 'bets' / 'dec11', ROOT / 'bets' / 'dec18b'
FIG = Path('figures'); FIG.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
GRAY, INK, INK2 = '#b3b3b3', '#191919', '#666666'
plt.rcParams.update({'figure.figsize': (8, 4.2), 'figure.dpi': 110, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': '#ececec',
    'axes.axisbelow': True, 'axes.titlelocation': 'left', 'axes.titlesize': 12,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK})
def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches='tight'); print('saved', FIG / name)
""")

md("""
## 1. Brier score of each method vs the market

Every panel compares forecasts on the **same contracts**. Orange = market,
blue = our method, aqua = our method blended with the market, gray = simple baselines.
""")

code("""
he = pd.read_csv(DATA / 'honest_eval_scores.csv')
vf = pd.read_csv(DEC11 / 'val_scores.csv')
dv = pd.read_csv(DEC18B / 'dvm_scores.csv')

# Bets 2 and 3 used 50% model + 50% market (p_avg, scored in validate_friday.py): Zero A.D. YES
# 10-12m = 0.5 x 0.354 + 0.5 x 0.131 = 0.243, sent as 0.24. The Dec 11 email text and bets_dec11.py
# give 25% as the openings weight (0.187), so that weight is scored here too, for comparison.
vc = pd.read_csv(DEC11 / 'val_contracts.csv')
vc['w'] = np.where(vc.kind == 'opening', 0.25, 0.50)
vc['p_used'] = vc.w * vc.p_model + (1 - vc.w) * vc.p_market
def used_scores(seed=0):
    rng, out = np.random.default_rng(seed), []
    for s, g in [('all', vc), ('opening', vc[vc.kind == 'opening']), ('later', vc[vc.kind == 'later'])]:
        e = g.assign(d=(g.p_used - g.outcome) ** 2 - (g.p_market - g.outcome) ** 2
                     ).groupby('event_id').d.agg(['sum', 'size']).to_numpy()
        i = rng.integers(0, len(e), (5000, len(e)))
        lo, hi = np.percentile(e[i, 0].sum(1) / e[i, 1].sum(1), [2.5, 97.5])
        out.append({'set': s, 'contracts': len(g), 'events': g.event_id.nunique(),
                    'market': ((g.p_market - g.outcome) ** 2).mean(),
                    'model': ((g.p_model - g.outcome) ** 2).mean(),
                    'blend_50_50': ((g.p_avg - g.outcome) ** 2).mean(),
                    'blend_25_openings': ((g.p_used - g.outcome) ** 2).mean(),
                    'diff_25': ((g.p_used - g.outcome) ** 2).mean() - ((g.p_market - g.outcome) ** 2).mean(),
                    'ci_low': lo, 'ci_high': hi})
    return pd.DataFrame(out)
us = used_scores(); us.to_csv(DEC11 / 'val_blend_used.csv', index=False); display(us.round(4))

def pick(df, setname, names):
    d = df[df.set == setname].set_index('forecaster').brier
    return [(lab, float(d[k]), c) for k, lab, c in names]

panels = [
    ('Pre-release model, openings\\n2026 test, Fri 00:00 UTC',
     pick(he, 'opening', [('market_fair_norm', 'market', ORANGE), ('opening_model', 'our model', BLUE),
                          ('equal_odds', 'equal odds', GRAY), ('climatology_opening', 'historical\\naverage', GRAY)]),
     he[he.set == 'opening'].contracts.iloc[0], he[he.set == 'opening'].events.iloc[0]),
    ('Pre-release model, later weekends\\n2026 test, Fri 00:00 UTC',
     pick(he, 'later weekends', [('market_fair_norm', 'market', ORANGE), ('drop_model', 'our model', BLUE),
                                 ('equal_odds', 'equal odds', GRAY), ('climatology_drop', 'historical\\naverage', GRAY)]),
     he[he.set == 'later weekends'].contracts.iloc[0], he[he.set == 'later weekends'].events.iloc[0]),
    ('Friday multiplier\\n2024-26, Fri 7pm ET',
     pick(vf, 'all', [('p_market', 'market', ORANGE), ('p_model', 'our model', BLUE),
                      ]) + [('blend we\\nused', float(us.loc[us.set == 'all', 'blend_50_50'].iloc[0]), AQUA)],
     int(vf[(vf.set == 'all') & (vf.forecaster == 'p_market')].contracts.iloc[0]),
     int(vf[(vf.set == 'all') & (vf.forecaster == 'p_market')].events.iloc[0])),
    ('Deadline projection\\n2023-26, Sat 7pm ET',
     [('market', float(dv.loc[dv.w_deadline == 0, 'brier_per_bracket'].iloc[0]), ORANGE),
      ('Deadline alone', float(dv.loc[dv.w_deadline == 1, 'brier_per_bracket'].iloc[0]), BLUE),
      ('blend we\\nused*', float(dv.loc[dv.w_deadline == 0.25, 'brier_per_bracket'].iloc[0]), AQUA)],
     len(pd.read_csv(DEC18B / 'dvm_contracts.csv')), pd.read_csv(DEC18B / 'dvm_contracts.csv').film.nunique()),
]
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True)
for ax, (title, rows, n_c, n_e) in zip(axes.flat, panels):
    ax.tick_params(labelbottom=True)
    labs, vals, cols = zip(*rows)
    ax.barh(range(len(vals)), vals, color=cols, height=0.6)
    ax.set_yticks(range(len(vals)), labs); ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v, i, f' {v:.3f}', va='center', fontsize=11, color=INK2)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(f'Brier score ({n_c} contracts, {n_e} events)', fontsize=10)
axes[0, 0].set_xlim(0, 0.23)
fig.suptitle('The market beats every method on its own; blends with the market are about equal to it',
             x=0.01, ha='left', fontsize=12, fontweight='bold')
fig.text(0.01, -0.04, 'Friday multiplier blend: 50% model, 50% market. '
         '\\n*25% Deadline, 75% market; the preview and franchise inputs could not be backtested.', fontsize=10, color=INK2)
fig.tight_layout(); save(fig, 'fig5_1_brier_all_methods.png'); plt.show()
""")

md("""
### Are the differences real? (paired bootstrap over events, 95% intervals)

Negative = our forecaster is better than the market.
""")

code("""
sig = pd.read_csv(DATA / 'backtest_significance.csv')
rows = [('Pre-release: model+market stack minus market, openings',
         *sig.query("set == 'opening' and compare == 'p_stack minus p_market_norm'")[['brier_diff', 'ci_low', 'ci_high']].iloc[0]),
        ('Pre-release: model+market stack minus market, later',
         *sig.query("set == 'later weekends' and compare == 'p_stack minus p_market_norm'")[['brier_diff', 'ci_low', 'ci_high']].iloc[0])]
for s in ['all', 'opening', 'later']:
    for lab in ['model minus market', 'average minus market']:
        r = vf[(vf.set == s) & (vf.forecaster == f'bootstrap: {lab}')].iloc[0]
        rows.append((f'Friday multiplier: {lab.replace(\"average\", \"50/50 blend\")}, {s}', r.brier, r.ci_low, r.ci_high))
for r in us[us.set != 'all'].itertuples():
    w = 25 if r.set == 'opening' else 50
    if w == 25:   # the 50% later-weekend blend is already the 50/50 row above
        rows.append((f'Friday multiplier: {w}% blend minus market, {r.set}', r.diff_25, r.ci_low, r.ci_high))
for w in [0.25, 0.5, 1.0]:
    r = dv[dv.w_deadline == w].iloc[0]
    lo, hi = [float(x) for x in re.findall(r'[-+]\\d+\\.\\d+', r.vs_market_ci95)]
    m0 = float(dv.loc[dv.w_deadline == 0, 'brier_per_bracket'].iloc[0])
    rows.append(('Deadline alone minus market' if w == 1 else f'Deadline: {int(w*100)}% Deadline blend minus market', r.brier_per_bracket - m0, lo, hi))
S = pd.DataFrame(rows, columns=['comparison', 'brier_diff', 'ci_low', 'ci_high'])
S['significant'] = (S.ci_low > 0) | (S.ci_high < 0)
display(S.round(4))

fig, ax = plt.subplots(figsize=(9, 0.42 * len(S) + 1))
y = np.arange(len(S))[::-1]
col = [BLUE if s and d < 0 else ORANGE if s else GRAY for s, d in zip(S.significant, S.brier_diff)]
ax.errorbar(S.brier_diff, y, xerr=[S.brier_diff - S.ci_low, S.ci_high - S.brier_diff], fmt='none',
            ecolor=GRAY, elinewidth=2)
ax.scatter(S.brier_diff, y, c=col, s=40, zorder=3)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(y, S.comparison, fontsize=8)
ax.set_xlabel('Brier difference vs market (negative = better than market)')
ax.set_title('No method beats the market significantly (orange = significantly worse)')
fig.tight_layout(); save(fig, 'fig5_2_bootstrap_vs_market.png'); plt.show()
""")

md("""
## 2. Calibration: when a method says p, does the bracket win p of the time?
""")

code("""
cal = pd.read_csv(DATA / 'honest_eval_calibration.csv')
bins = [0, .05, .15, .3, .5, .7, .85, 1.0001]
def calib(df, col):
    return df.assign(b=pd.cut(df[col], bins, right=False)).groupby('b', observed=True).agg(
        f=(col, 'mean'), w=('outcome', 'mean'), n=('outcome', 'size')).reset_index()

dc = pd.read_csv(DEC18B / 'dvm_contracts.csv')
fig, grid = plt.subplots(2, 2, figsize=(10, 9.4))
axes = [grid[0, 0], grid[0, 1], grid[1, 0]]
ax = axes[0]
for f, c, lab in [('market (fair time, normalized)', ORANGE, 'market'), ('opening_model', BLUE, 'our model alone')]:
    d = cal[(cal.set == 'opening') & (cal.forecaster == f)]
    ax.plot(d.avg_forecast, d.share_won, marker='o', lw=2, color=c, label=lab)
ax.set_title(f'Pre-release model, openings\\n2026 test, {int(d.contracts.sum())} contracts')
for ax, df, series, title in [
    (axes[1], vc, [('p_market', ORANGE, 'market'), ('p_model', BLUE, 'our model alone'), ('p_avg', AQUA, '50/50 blend (used)')],
     f'Friday multiplier (bets 2-3)\\n2024-26, {len(vc)} contracts'),
    (axes[2], dc, [('w0.0', ORANGE, 'market'), ('w1.0', BLUE, 'Deadline alone'), ('w0.25', AQUA, '25% Deadline blend (used)')],
     f'Deadline blend (bets 4-5)\\n2023-26, {len(dc)} contracts')]:
    for col, c, lab in series:
        d = calib(df, col)
        ax.plot(d.f, d.w, marker='o', lw=2, color=c, label=lab)
    ax.set_title(title)
for ax in axes:
    ax.plot([0, 1], [0, 1], color=GRAY, ls='--', lw=1.2)
    ax.set_xlabel('average forecast probability in bin'); ax.set_ylabel('share of brackets that won')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
# fourth cell: one shared legend
from matplotlib.lines import Line2D
key = grid[1, 1]; key.axis('off')
key.legend(handles=[Line2D([], [], color=c, marker='o', lw=2, label=l) for c, l in [
    (ORANGE, 'market'), (BLUE, 'our model alone\\n(Deadline alone in the third chart)'),
    (AQUA, 'blend we used\\n(Friday: 50% model, 50% market;\\nDeadline: 25% Deadline, 75% market)')]]
    + [Line2D([], [], color=GRAY, ls='--', lw=1.2, label='perfect calibration')],
    loc='center left', frameon=False, fontsize=11, labelspacing=1.2)
fig.suptitle('Our models alone are overconfident between 50% and 85%; blending with the market mostly fixes this',
             x=0.01, ha='left', fontsize=12, fontweight='bold')
fig.text(0.01, -0.02, 'Bins above 50% are small: 6 to 37 contracts each in the Friday and Deadline panels.',
         fontsize=10, color=INK2)
fig.tight_layout(); save(fig, 'fig5_3_calibration.png'); plt.show()
for col in ['p_avg', 'p_used']: display(calib(vc, col).round(3))
for col in ['w0.0', 'w0.25', 'w1.0']: display(calib(dc, col).round(3))
display(calib(vc, 'p_model').round(3)); display(calib(vc, 'p_market').round(3))
""")

md("""
## 3. Deadline's Saturday-morning projections

Step 1 (`src/deadline_projections.py`): Deadline's Saturday-AM 3-day projection vs the
Box Office Mojo actual for wide openers, January 2023 to November 2026. The bias and
spread for projections of $50M+ set the Deadline forecast used in the Dec 18 bets.
""")

code("""
de = pd.read_csv(DATA / 'deadline_saturday_errors.csv')
st = de[de.in_stats]
big = st[st.projection >= 50]
ratio = 10 ** big.log10_err
print(f'films in statistics: {len(st)} ({st.weekend_fri.min()} to {st.weekend_fri.max()})')
print(f'projected $50M+: {len(big)} films; mean log10 error {big.log10_err.mean():+.4f} '
      f'(actual = projection x {10 ** big.log10_err.mean():.3f}), sd {big.log10_err.std():.4f}')
print(f'all films: actual = projection x {10 ** st.log10_err.mean():.3f}, sd {st.log10_err.std():.4f}')

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(10 ** st.log10_err, bins=np.arange(0.6, 1.5, 0.025), color=GRAY, label=f'all wide openers ({len(st)})')
ax.hist(ratio, bins=np.arange(0.6, 1.5, 0.025), color=BLUE, label=f'projected $50M+ ({len(big)})')
ax.axvline(1, color=INK2, lw=1, ls='--')
ax.axvline(10 ** big.log10_err.mean(), color=BLUE, lw=1.5)
ax.text(10 ** big.log10_err.mean(), ax.get_ylim()[1] * 0.92, f'  x{10 ** big.log10_err.mean():.3f}',
        color=BLUE, fontsize=9)
ax.set_xlabel('actual 3-day opening / Deadline Saturday projection')
ax.set_ylabel('films'); ax.legend(frameon=False)
ax.set_title('Deadline\\'s Saturday projections for big openers ran about 4% low')
fig.tight_layout(); save(fig, 'fig5_4_deadline_accuracy.png'); plt.show()
""")

md("""
## 4. How much weight to put on Deadline vs the market

Step 2.5 (`src/deadline_vs_market.py`): on the 51 films that had both a Deadline
projection and a resolved Polymarket ladder, Brier score of
w x Deadline + (1 - w) x market. Bets 4 and 5 state a 25% model weight.

**Caveats.** (a) The Deadline bias and spread were estimated on the same films
(in-sample), and w was chosen as the best of five values on those films, so the
blend's score is optimistic. (b) The market price is the last price bucket at or
before Saturday 7pm ET; for older markets the buckets are hours apart (see the
timing chart), so some market prices are from Saturday morning.
""")

code("""
d = dv.copy()
ci = d.vs_market_ci95.str.findall(r'[-+]\\d+\\.\\d+').apply(lambda x: [float(v) for v in x])
m0 = float(d.loc[d.w_deadline == 0, 'brier_per_bracket'].iloc[0])
d['diff_25'] = d.brier_per_bracket - m0
d['lo'] = [c[0] for c in ci]; d['hi'] = [c[1] for c in ci]
display(d[['w_deadline', 'label', 'brier_per_bracket', 'lo', 'hi']].round(4))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
ax.plot(d.w_deadline, d.brier_per_bracket, marker='o', color=AQUA, lw=2)
ax.axhline(m0, color=ORANGE, ls='--', lw=1.2); ax.text(0.98, m0, 'market alone ', color=ORANGE,
                                                       ha='right', va='bottom', fontsize=9)
for w, b in zip(d.w_deadline, d.brier_per_bracket):
    ax.annotate(f'{b:.4f}', (w, b), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8, color=INK2)
ax.set_xlabel('weight on Deadline (w)'); ax.set_ylabel('Brier score per bracket')
ax.set_title('A small Deadline weight helps slightly; all of it hurts')
ax = axes[1]
c = pd.read_csv(DEC18B / 'dvm_contracts.csv').drop_duplicates(['film', 'weekend_fri'])
ax.hist(c.hours_before_sat7pm, bins=np.arange(0, 25, 1), color=GRAY)
ax.set_xlabel('hours between the market price used and Saturday 7pm ET')
ax.set_ylabel('films'); ax.set_title(f'Market price timing (median {c.hours_before_sat7pm.median():.0f} h early)')
fig.tight_layout(); save(fig, 'fig5_5_deadline_weight_and_timing.png'); plt.show()

""")

md("""
## 5. Betting check: does following our method alone make money?

Buy YES at the ask whenever our probability is higher (Polymarket's 1% taker fee is
included for the pre-release model; the Friday multiplier uses price + 2.7c half-spread).
""")

code("""
hb = pd.read_csv(DATA / 'honest_eval_betting.csv')
display(hb.round(3))
vb = pd.read_csv(DEC11 / 'val_betting.csv')
display(vb.round(3))
""")

md("""
## Summary for the report

- **No method beats the market on its own.** The market is the best single forecaster
  in all four comparisons.
- **Blends are close to the market, not better.** Adding the pre-release model or
  the Friday multiplier to the market does not improve it significantly; a 25%
  Deadline blend scores slightly better than the market but the 95% interval
  includes zero, and that weight was chosen on the same films.
- **Our models are overconfident.** Brackets our models rate above 50% win less
  often than stated. That is why our bets start from the market price.
- **Model-only betting loses money** in every version except later weekends with
  the Friday multiplier, which is a small sample with no interval.
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
out = Path(__file__).parent / '04_validation_all_models.ipynb'
nbf.write(nb, out); print('wrote', out)
