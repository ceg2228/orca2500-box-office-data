"""Backtest our models against Polymarket on resolved box-office bracket markets.

For every resolved 3-day weekend event that check_resolution.py matched to a
Box Office Mojo film, we:
  1. train the model ONLY on films / weekends that ended at least 7 days before
     this event's weekend (rolling origin: no look-ahead),
  2. turn the prediction into a probability for each bracket,
  3. compare with the market's YES price at Friday 00:00 UTC of the weekend
     (pm_snapshots.csv, column p_snapshot, from market_snapshot.py) and with the
     actual Polymarket resolution.

Since the leakage audit (Dec 2026), run() defaults to the corrected settings:
strict track-record features and the Friday 00:00 UTC market price. run(...,
pre_audit=True) reproduces the earlier numbers for the before/after table.

Score = Brier score per bracket contract (mean of (p - outcome)^2), the same
metric as exploratory section 6. Blend = w * model + (1 - w) * market, with w
chosen ONLY from events of earlier years (2024 events use w = 0.5, fixed in
advance, because there is no earlier year).

Output: data/processed/backtest_contracts.csv (one row per contract)
        data/processed/backtest_summary.csv
Usage : python src/backtest.py
"""
from datetime import timedelta

import numpy as np
import pandas as pd

from common import PROCESSED, ROOT
from features import CATEGORICAL, NUMERIC, features, load_history, weekend_pairs
from models import (SequelRatioModel, DROP_CATEGORICAL, DROP_NUMERIC, DROP_TARGET, OPENING_HALF_LIFE,
                    OPENING_MIN_THEATERS, OPENING_TARGET,
                    TEAM_DROP_NUMERIC, LogNormalModel, bracket_prob)

GAP = timedelta(days=7)


OPEN_NUM = [c for c in NUMERIC if c != "year_trend"] + ["log_theaters_sq"]


def opening_models():
    return {
        # final model (chosen in dev_eval.py on 2023 films)
        "opening_model": lambda: LogNormalModel(
            OPEN_NUM, CATEGORICAL, OPENING_TARGET, alpha=1.0, sigma_by="log_theaters",
            half_life_years=OPENING_HALF_LIFE, date_col="release_date"),
        # first version, all films, for reference
        "opening_v0_first_try": lambda: LogNormalModel(NUMERIC, CATEGORICAL, OPENING_TARGET),
    }


def drop_models():
    return {
        "drop_model": lambda: LogNormalModel(DROP_NUMERIC, DROP_CATEGORICAL, DROP_TARGET, alpha=1.0,
                                             sigma_by="log_prev_gross", half_life_years=3,
                                             date_col="end"),
        # teammate's two specifications from second_weekend_model.py
        "drop_team_regression": lambda: LogNormalModel(TEAM_DROP_NUMERIC, [], DROP_TARGET, alpha=1e-6),
        "drop_team_average": lambda: LogNormalModel([], [], DROP_TARGET, alpha=1e-6),
    }


def contracts_for(event_id, mk, price_col):
    c = mk[(mk.event_id == event_id) & mk[price_col].notna() & mk.resolved_yes.notna()]
    return c[~(c.low_m.isna() & c.high_m.isna())]


def run(pre_audit=False):
    """pre_audit=True: old track-record rule and old market snapshot (endDate - 2.5 days)."""
    if pre_audit:
        from build_dataset import build, load_inputs
        films = build(*load_inputs(), pre_audit=True)
    else:
        films = pd.read_csv(PROCESSED / "films.csv")
    F = features(films, load_history(ROOT), strict=not pre_audit)
    F["release_date"] = pd.to_datetime(F.release_date)
    daily_path = PROCESSED / "bom_daily.csv"
    daily = pd.read_csv(daily_path) if daily_path.exists() else None
    P = weekend_pairs(pd.read_csv(PROCESSED / "bom_weekends.csv"), F, daily)
    matched = pd.read_csv(PROCESSED / "pm_bom_matched.csv")
    mk = pd.read_csv(PROCESSED / "pm_markets.csv")
    snap = pd.read_csv(PROCESSED / "pm_snapshots.csv")[["market_id", "p_snapshot"]]
    mk = mk.merge(snap, on="market_id", how="left")
    price_col = "p_fri0000utc" if pre_audit else "p_snapshot"
    matched = matched[matched.status.isin(["agree", "DISAGREE"]) & (matched.weekend_days == 3)]

    train_open = F[~F.is_rerelease & F.log_open.notna()]
    train_pairs = P[(P.prev_theaters >= 1000) & ~P.is_rerelease.astype('boolean').fillna(False).astype(bool)]
    rows, skipped = [], []
    for ev in matched.itertuples():
        con = contracts_for(ev.event_id, mk, price_col)
        if con.empty:
            skipped.append((ev.film, ev.weekend_kind, "no market price at Friday 00:00 UTC"))
            continue
        if ev.weekend_kind == "opening":
            film = F[F.release_id == ev.bom_release_id]
            if film.empty:
                skipped.append((ev.film, ev.weekend_kind, "film not in films.csv"))
                continue
            cutoff = film.release_date.iloc[0] - GAP
            tr = train_open[train_open.release_date <= cutoff]
            preds = {}
            for name, make in opening_models().items():
                m = make()
                m = m.fit(tr if name == "opening_v0_first_try"
                          else tr[tr.opening_theaters_chart >= OPENING_MIN_THEATERS])
                mu, sig = m.predict(film)
                preds[name] = (m, mu[0], sig[0], 0.0)
            if film.franchise_prev_log_open.notna().iloc[0]:
                sm = SequelRatioModel().fit(tr[tr.opening_theaters_chart >= 2000])
                mu, sig = sm.predict(film)
                preds["sequel_ratio"] = (sm, mu[0], sig[0], 0.0)
            event_date = film.release_date.iloc[0]
        else:
            k = int(ev.weekend_kind.split("_")[1])
            pair = P[(P.release_id == ev.bom_release_id) & (P.week_n == k)]
            if pair.empty:
                skipped.append((ev.film, ev.weekend_kind, "previous weekend not on BOM"))
                continue
            cutoff = pair.end.iloc[0] - GAP
            tr = train_pairs[train_pairs.end <= cutoff]
            preds = {}
            for name, make in drop_models().items():
                m = make().fit(tr)
                mu, sig = m.predict(pair)
                preds[name] = (m, mu[0], sig[0], pair.log_prev_gross.iloc[0])
            event_date = pair.end.iloc[0]
        for c in con.itertuples():
            r = {"event_id": ev.event_id, "film": ev.film, "weekend_kind": ev.weekend_kind,
                 "event_date": event_date, "year": event_date.year, "bracket": c.bracket,
                 "low_m": c.low_m, "high_m": c.high_m, "outcome": int(c.resolved_yes),
                 "p_market": getattr(c, price_col), "n_train": len(tr)}
            for name, (m, mu, sig, off) in preds.items():
                r[f"p_{name}"] = bracket_prob(m, mu, sig, c.low_m, c.high_m, offset=off)
                r[f"mu_{name}_M"] = 10 ** (mu + off) / 1e6
            rows.append(r)
    out = pd.DataFrame(rows)
    out["p_market_norm"] = out.p_market / out.groupby("event_id").p_market.transform("sum")
    return out, pd.DataFrame(skipped, columns=["film", "weekend_kind", "reason"])


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def rolling_blend(df, col, grid=np.linspace(0, 1, 21), first_w=0.5):
    """Blend with the market; weight for year Y is fit on years < Y only."""
    p = pd.Series(np.nan, index=df.index)
    weights = {}
    for y in sorted(df.year.unique()):
        past = df[df.year < y]
        w = first_w if past.empty else min(grid, key=lambda w: brier(
            w * past[col] + (1 - w) * past.p_market, past.outcome))
        weights[y] = w
        cur = df.year == y
        p[cur] = w * df.loc[cur, col] + (1 - w) * df.loc[cur, "p_market"]
    return p, weights


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def rolling_stack(df, cols, min_events=20):
    """Logistic regression of the outcome on logit(market) [+ logit(model)].
    For each event, fit ONLY on events whose weekend ended at least 7 days
    earlier (rolling origin, no look-ahead); renormalize within the event.
    Until min_events earlier events exist, use the normalized market price."""
    from sklearn.linear_model import LogisticRegression
    d = df.copy()
    d["event_date"] = pd.to_datetime(d.event_date)
    p = d.p_market_norm.copy()
    X = lambda x: np.column_stack([_logit(x[c]) for c in cols])
    for ev, g in d.groupby("event_id"):
        past = d[d.event_date <= g.event_date.iloc[0] - GAP]
        if past.event_id.nunique() < min_events:
            continue
        lr = LogisticRegression(C=1.0).fit(X(past), past.outcome)
        p[g.index] = lr.predict_proba(X(g))[:, 1]
    return p / p.groupby(d.event_id).transform("sum")


def summarize(out):
    res = []
    seq = out[out.p_sequel_ratio.notna()] if "p_sequel_ratio" in out else out.iloc[0:0]
    for name, col in [("market (Fri 00:00 UTC price)", "p_market"),
                      ("market, normalized to sum 1", "p_market_norm"),
                      ("opening_model", "p_opening_model"), ("sequel_ratio", "p_sequel_ratio")]:
        if len(seq):
            res.append({"set": "opening, sequels only", "scorer": name,
                        "brier": brier(seq[col], seq.outcome), "contracts": len(seq),
                        "events": seq.event_id.nunique()})
    for kind, d in [("opening", out[out.weekend_kind == "opening"]),
                    ("later weekends", out[out.weekend_kind != "opening"])]:
        d = d.copy()
        model_cols = [c for c in d.columns if c.startswith("p_") and d[c].notna().all()
                      and c not in ("p_market", "p_market_norm")]
        res.append({"set": kind, "scorer": "market (Fri 00:00 UTC price)",
                    "brier": brier(d.p_market, d.outcome)})
        res.append({"set": kind, "scorer": "market, normalized to sum 1",
                    "brier": brier(d.p_market_norm, d.outcome)})
        res.append({"set": kind, "scorer": "market recalibrated (logistic, earlier events)",
                    "brier": brier(rolling_stack(d, ["p_market_norm"]), d.outcome)})
        for c in model_cols:
            res.append({"set": kind, "scorer": c[2:], "brier": brier(d[c], d.outcome)})
            res.append({"set": kind, "scorer": f"stack: market + {c[2:]} (logistic, earlier events)",
                        "brier": brier(rolling_stack(d, ["p_market_norm", c]), d.outcome)})
            pb, w = rolling_blend(d, c)
            res.append({"set": kind, "scorer": f"blend: {c[2:]} + market",
                        "brier": brier(pb, d.outcome),
                        "note": "weights by year " + ", ".join(f"{y}:{v:.2f}" for y, v in w.items())})
        for r in res[-(3 + 3 * len(model_cols)):]:
            r["contracts"], r["events"] = len(d), d.event_id.nunique()
    return pd.DataFrame(res)


if __name__ == "__main__":
    # pre-audit version, kept only for the before/after comparison (honest_eval.py)
    old, _ = run(pre_audit=True)
    old.to_csv(PROCESSED / "backtest_contracts_pre_audit.csv", index=False)
    out, skipped = run()
    out.to_csv(PROCESSED / "backtest_contracts.csv", index=False)
    s = summarize(out)
    s.to_csv(PROCESSED / "backtest_summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(s.to_string(index=False))
    print(f"\nskipped events: {len(skipped)}")
    print(skipped.reason.value_counts().to_string())
