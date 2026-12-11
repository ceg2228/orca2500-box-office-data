"""Honest evaluation after the leakage audit (Dec 2026).

One fixed time split, nothing tuned on it:
  train = films / weekends whose result was public before 2026-01-01
  test  = every resolved 2026 Polymarket weekend event we could match
          (openings and later weekends, 3-day weekends only)
The model specifications were frozen before this script was written (they
were chosen on 2023 films in dev_eval.py). See notebook 03 for the caveat that
the 2024-2026 events had been looked at before.

Scores per bracket contract: Brier, log loss, and Brier skill score against a
CLIMATOLOGY forecast (the distribution of all training-period openings, or of
all training-period weekend-to-weekend changes, ignoring the film; the
box-office version of "always predict the average win rate"). Also: an
equal-odds forecast (1 / number of brackets).

Before vs after: the same test contracts scored with
  - the pre-audit features (old track-record rule, old Wikipedia windows), and
  - the market price at the pre-audit snapshot time (endDate - 2.5 days, often
    Saturday 00:00 UTC) vs the fair one (Friday 00:00 UTC).

Betting check: 1 share YES whenever the model's probability exceeds what a
share would cost, with the bid/ask spread and fee as stated below.

Usage : python src/honest_eval.py
Output: data/processed/honest_eval_*.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from backtest import OPEN_NUM
from build_dataset import build, load_inputs
from common import PROCESSED, ROOT
from features import CATEGORICAL, features, load_history, weekend_pairs
from models import (DROP_CATEGORICAL, DROP_NUMERIC, DROP_TARGET, OPENING_HALF_LIFE,
                    OPENING_MIN_THEATERS, OPENING_TARGET, TEAM_DROP_NUMERIC,
                    LogNormalModel, bracket_prob)

SPLIT = pd.Timestamp("2026-01-01")
CLIP = 1e-3            # probabilities clipped to [0.001, 0.999] for log loss only
FEE_RATE = 0.01        # Polymarket API feeSchedule for these markets: rate 0.01, taker only
                       # (applied here as 1% of the price paid per share; see notebook 03)


def build_features(pre_audit):
    films = build(*load_inputs(), pre_audit=True) if pre_audit else pd.read_csv(PROCESSED / "films.csv")
    F = features(films, load_history(ROOT), strict=not pre_audit)
    F["release_date"] = pd.to_datetime(F.release_date)
    P = weekend_pairs(pd.read_csv(PROCESSED / "bom_weekends.csv"), F,
                      pd.read_csv(PROCESSED / "bom_daily.csv"))
    return F, P


def fit_models(F, P):
    tr_o = F[~F.is_rerelease & F.log_open.notna() & (F.opening_theaters_chart >= OPENING_MIN_THEATERS)
             & (F.open_known_date < SPLIT)]
    rr = P.is_rerelease.astype("boolean").fillna(False).astype(bool)
    tr_p = P[(P.prev_theaters >= 1000) & ~rr & (P.end + pd.Timedelta(days=1) < SPLIT)]
    m = {
        "opening_model": LogNormalModel(OPEN_NUM, CATEGORICAL, OPENING_TARGET, sigma_by="log_theaters",
                                        half_life_years=OPENING_HALF_LIFE,
                                        date_col="release_date").fit(tr_o),
        "climatology_opening": LogNormalModel([], [], OPENING_TARGET, alpha=1e-6).fit(tr_o),
        "drop_model": LogNormalModel(DROP_NUMERIC, DROP_CATEGORICAL, DROP_TARGET, sigma_by="log_prev_gross",
                                     half_life_years=3, date_col="end").fit(tr_p),
        "drop_team_regression": LogNormalModel(TEAM_DROP_NUMERIC, [], DROP_TARGET, alpha=1e-6).fit(tr_p),
        # the teammate's "average" model IS the climatology forecast for weekend changes
        "climatology_drop": LogNormalModel([], [], DROP_TARGET, alpha=1e-6).fit(tr_p),
    }
    return m, len(tr_o), len(tr_p)


def test_contracts(F, P, models):
    matched = pd.read_csv(PROCESSED / "pm_bom_matched.csv")
    matched = matched[matched.status.isin(["agree", "DISAGREE"]) & (matched.weekend_days == 3)]
    mk = pd.read_csv(PROCESSED / "pm_markets.csv").merge(
        pd.read_csv(PROCESSED / "pm_snapshots.csv")[["market_id", "p_snapshot", "friday_utc"]],
        on="market_id", how="left")
    rows = []
    for ev in matched.itertuples():
        con = mk[(mk.event_id == ev.event_id) & mk.resolved_yes.notna() & ~(mk.low_m.isna() & mk.high_m.isna())]
        if con.empty or con.friday_utc.isna().all():
            continue
        fri = pd.Timestamp(con.friday_utc.dropna().iloc[0]).tz_localize(None)
        if fri < SPLIT:
            continue
        if ev.weekend_kind == "opening":
            x = F[F.release_id == ev.bom_release_id]
            names, off = ["opening_model", "climatology_opening"], 0.0
        else:
            k = int(ev.weekend_kind.split("_")[1])
            x = P[(P.release_id == ev.bom_release_id) & (P.week_n == k)]
            names = ["drop_model", "drop_team_regression", "climatology_drop"]
            off = x.log_prev_gross.iloc[0] if len(x) else 0.0
        if x.empty:
            continue
        preds = {n: [v[0] for v in models[n].predict(x)] for n in names}
        n_br = len(con)
        for c in con.itertuples():
            r = {"event_id": ev.event_id, "film": ev.film, "weekend_kind": ev.weekend_kind,
                 "set": "opening" if ev.weekend_kind == "opening" else "later weekends",
                 "friday_utc": fri, "bracket": c.bracket, "outcome": int(c.resolved_yes),
                 "p_market_fair": c.p_snapshot, "p_market_old_snapshot": c.p_fri0000utc,
                 "p_equal_odds": 1 / n_br}
            for n, (mu, sig) in preds.items():
                r[f"p_{n}"] = bracket_prob(models[n], mu, sig, c.low_m, c.high_m, offset=off)
            rows.append(r)
    d = pd.DataFrame(rows)
    for col in ["p_market_fair", "p_market_old_snapshot"]:
        d[col + "_norm"] = d[col] / d.groupby("event_id")[col].transform("sum")
    return d


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def log_loss(p, y):
    p = np.clip(p, CLIP, 1 - CLIP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration(d, col, label):
    bins = [0, .05, .15, .3, .5, .7, .85, 1.0001]
    g = d.assign(b=pd.cut(d[col], bins, right=False)).groupby(["set", "b"], observed=True)
    return pd.DataFrame({"forecaster": label, "avg_forecast": g[col].mean(), "share_won": g.outcome.mean(),
                         "contracts": g.size(), "events": g.event_id.nunique()}).reset_index()


def continuous_check(F, models):
    """All 2026 wide openings (not just Polymarket ones): is the predicted spread right?"""
    te = F[~F.is_rerelease & F.log_open.notna() & (F.opening_theaters_chart >= OPENING_MIN_THEATERS)
           & (F.release_date >= SPLIT)]
    mu, sig = models["opening_model"].predict(te)
    z = (te.log_open.to_numpy() - mu) / sig
    return {"films": len(te), "bias_log10": float(np.mean(te.log_open - mu)),
            "rmse_log10": float(np.sqrt(np.mean((te.log_open - mu) ** 2))),
            "inside_50pct_interval": float(np.mean(np.abs(z) < norm.ppf(.75))),
            "inside_80pct_interval": float(np.mean(np.abs(z) < norm.ppf(.90))),
            "inside_95pct_interval": float(np.mean(np.abs(z) < norm.ppf(.975)))}


def betting(d, col, half_spread):
    """1 share YES when model prob > cost; cost = fair price + half spread + fee."""
    cost = d.p_market_fair + half_spread
    cost = cost + FEE_RATE * cost
    bet = (d[col] > cost) & (cost < 1)
    b = d[bet]
    pnl = b.outcome - cost[bet]
    ev_pnl = pnl.groupby(b.event_id).sum()
    rng = np.random.default_rng(0)
    boot = [rng.choice(ev_pnl.to_numpy(), len(ev_pnl)).sum() / max(len(b), 1) for _ in range(2000)] \
        if len(ev_pnl) else [np.nan]
    return {"forecaster": col[2:], "half_spread": half_spread, "bets": int(bet.sum()),
            "events_with_bets": int(b.event_id.nunique()), "won": int(b.outcome.sum()),
            "money_staked": float(cost[bet].sum()), "profit": float(pnl.sum()),
            "return_per_dollar": float(pnl.sum() / cost[bet].sum()) if bet.any() else np.nan,
            "profit_per_bet_ci_low": float(np.percentile(boot, 2.5)),
            "profit_per_bet_ci_high": float(np.percentile(boot, 97.5))}


def main():
    F_new, P_new = build_features(pre_audit=False)
    F_old, P_old = build_features(pre_audit=True)
    m_new, n_o, n_p = fit_models(F_new, P_new)
    m_old, _, _ = fit_models(F_old, P_old)
    print(f"training rows: {n_o} wide openings, {n_p} weekend pairs (results public before {SPLIT.date()})")

    new = test_contracts(F_new, P_new, m_new)
    old = test_contracts(F_old, P_old, m_old)
    keep = ["event_id", "bracket"]
    model_cols = [c for c in new.columns if c.startswith("p_") and "market" not in c and c != "p_equal_odds"]
    d = new.merge(old[keep + model_cols].rename(columns={c: c + "_pre_audit" for c in model_cols}),
                  on=keep, how="left")
    # same contracts for every forecaster: needs a price at BOTH snapshot times
    d = d[d.p_market_fair.notna() & d.p_market_old_snapshot.notna()]
    d = d[d.groupby("event_id").p_market_fair.transform("size") == d.groupby("event_id").bracket.transform("size")]
    d.to_csv(PROCESSED / "honest_eval_contracts.csv", index=False)

    rows = []
    for s, g in d.groupby("set"):
        clim = "p_climatology_opening" if s == "opening" else "p_climatology_drop"
        b_clim = brier(g[clim], g.outcome)
        cols = (["p_market_old_snapshot_norm", "p_market_fair_norm", "p_market_fair", "p_equal_odds"] +
                [c for c in g.columns if c.startswith("p_") and "market" not in c and c != "p_equal_odds"
                 and g[c].notna().all()])
        for c in cols:
            rows.append({"set": s, "forecaster": c[2:], "brier": brier(g[c], g.outcome),
                         "log_loss": log_loss(g[c], g.outcome),
                         "brier_skill_vs_climatology": 1 - brier(g[c], g.outcome) / b_clim,
                         "contracts": len(g), "events": g.event_id.nunique()})
    scores = pd.DataFrame(rows)
    scores.to_csv(PROCESSED / "honest_eval_scores.csv", index=False)

    cal = pd.concat([calibration(d, "p_market_fair_norm", "market (fair time, normalized)"),
                     calibration(d[d.set == "opening"], "p_opening_model", "opening_model"),
                     calibration(d[d.set != "opening"], "p_drop_model", "drop_model")])
    cal.to_csv(PROCESSED / "honest_eval_calibration.csv", index=False)

    cont = continuous_check(F_new, m_new)
    pd.DataFrame([cont]).to_csv(PROCESSED / "honest_eval_continuous.csv", index=False)

    bets = []
    for s, g in d.groupby("set"):
        col = "p_opening_model" if s == "opening" else "p_drop_model"
        for hs in [0.0, 0.01, 0.027]:
            bets.append({"set": s, **betting(g, col, hs)})
    bets = pd.DataFrame(bets)
    bets.to_csv(PROCESSED / "honest_eval_betting.csv", index=False)

    pd.set_option("display.width", 220)
    print(scores.round(4).to_string(index=False))
    print("\ncontinuous check, all 2026 wide openings:", {k: round(v, 3) for k, v in cont.items()})
    print(bets.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
