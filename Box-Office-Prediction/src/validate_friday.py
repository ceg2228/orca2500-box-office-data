"""Stage 3: validate the Friday-multiplier method on past Polymarket events.

Comparison set: resolved 3-day weekend events whose stored "old snapshot"
price (pm_snapshots.csv, p_old_snapshot) was read exactly 24 hours after
Friday 00:00 UTC, i.e. Saturday 00:00 UTC = Friday 7pm US Eastern. That is the
moment a Friday-evening bettor faces: Friday estimates are coming in. (For the
pre-release model this snapshot was leakage; for this method it is the fair
comparison.)

For each event, using ONLY films whose weekend ended before this event's
Friday (no look-ahead):
  opening    : log multiplier ~ Normal(mean, sd) of all earlier wide Friday
               openers (>= 1,500 theaters, 2020-21 excluded)
  weekend k  : log multiplier = this film's own weekend k-1 multiplier
               + mean change (k-1 -> k) of earlier films whose weekend k fell
               in the same calendar month; sd from the same films
Friday input: the ACTUAL Friday gross (bom_daily.csv) times a random error
(log-sd FRI_ERR), standing in for the Friday estimate a bettor would have had.
This is the method's main simplification: real estimates can be biased.

Scores per bracket contract: Brier (lower is better) for model, market
(normalized to sum 1) and their average; paired bootstrap over events; and a
betting check (buy YES when model > ask, ask = price + HALF_SPREAD).
Usage : python src/validate_friday.py
Output: data/dec11/val_contracts.csv, val_scores.csv, val_betting.csv, val_favourites.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from check_resolution import bom_end_date
from common import PROCESSED, ROOT

OUT = ROOT / "data" / "dec11"
FRI_ERR = {"opening": 0.08, "later": 0.05}   # same assumed values as friday_multiplier.py
HALF_SPREAD = 0.027                          # half the median live spread (notebook 03)
RNG = np.random.default_rng(0)


def daily_table():
    d = pd.read_csv(PROCESSED / "bom_daily.csv", parse_dates=["date"])
    first = d[d.day_in_release == 1].set_index("release_id")
    d = d.join(first[["date", "dow", "theaters"]].rename(columns={
        "date": "open_date", "dow": "open_dow", "theaters": "open_theaters"}), on="release_id")
    return d


def weekend_x(d):
    """One row per film x weekend k (Friday openers): Friday, Fri-Sun gross, multiplier."""
    f = d[(d.open_dow == "Fri")].copy()
    f["k"] = (f.day_in_release - 1) // 7 + 1
    f["pos"] = (f.day_in_release - 1) % 7          # 0 Fri, 1 Sat, 2 Sun
    w = f[f.pos <= 2].pivot_table(index=["release_id", "k"], columns="pos",
                                  values="daily_gross").dropna()
    w.columns = ["fri", "sat", "sun"]
    w = w.reset_index()
    meta = f.drop_duplicates("release_id").set_index("release_id")[["open_date", "open_theaters"]]
    w = w.join(meta, on="release_id")
    w["friday"] = w.open_date + pd.to_timedelta((w.k - 1) * 7, unit="D")
    w["weekend"] = w.fri + w.sat + w.sun
    w["lx"] = np.log(w.weekend / w.fri)
    w = w[~w.friday.dt.year.isin([2020, 2021])]
    prev = w.set_index(["release_id", "k"]).lx
    w["lx_prev"] = [prev.get((r, k - 1), np.nan) for r, k in zip(w.release_id, w.k)]
    return w


def forecast(ev, w):
    """(mu, sd) of the log multiplier for this event's weekend, from earlier films."""
    fri_day = ev.friday
    past = w[w.friday + pd.Timedelta(days=3) <= fri_day]   # weekend over by Monday
    if ev.k == 1:
        g = past[(past.k == 1) & (past.open_theaters >= 1500)].lx
        return g.mean(), g.std(), len(g)
    g = past[(past.k == ev.k) & past.lx_prev.notna() & (past.friday.dt.month == fri_day.month)]
    chg = g.lx - g.lx_prev
    if len(chg) < 5 or np.isnan(ev.lx_prev):
        return np.nan, np.nan, len(chg)
    return ev.lx_prev + chg.mean(), chg.std(), len(chg)


def main():
    w = weekend_x(daily_table())
    m = pd.read_csv(PROCESSED / "pm_bom_matched.csv")
    m = m[m.status.isin(["agree", "DISAGREE"]) & (m.weekend_days == 3)]
    s = pd.read_csv(PROCESSED / "pm_snapshots.csv")
    s = s[s.old_snapshot_hours_after_friday.round() == 24]
    mk = pd.read_csv(PROCESSED / "pm_markets.csv")[["market_id", "event_id", "low_m", "high_m",
                                                     "resolved_yes"]]
    c = s.merge(mk, on=["market_id", "event_id"]).merge(
        m[["event_id", "film", "weekend_kind", "bom_release_id", "bom_page", "bom_dates"]], on="event_id")
    c = c[c.p_old_snapshot.notna() & c.resolved_yes.notna() & ~(c.low_m.isna() & c.high_m.isna())]

    rows, skipped = [], []
    for eid, g in c.groupby("event_id"):
        e0 = g.iloc[0]
        year = int(e0.bom_page.split("/weekend/")[1][:4])
        friday = pd.Timestamp(bom_end_date(year, e0.bom_dates)) - pd.Timedelta(days=2)
        hit = w[(w.release_id == e0.bom_release_id) & (w.friday == friday)]
        if hit.empty:
            skipped.append((e0.film, e0.weekend_kind, "no Friday-opener daily data for that weekend"))
            continue
        ev = hit.iloc[0]
        mu, sd, n = forecast(ev, w)
        if np.isnan(mu):
            skipped.append((e0.film, e0.weekend_kind, f"too few comparable films ({n})"))
            continue
        kind = "opening" if ev.k == 1 else "later"
        fri_est = ev.fri * np.exp(RNG.normal(0, FRI_ERR[kind]))
        # weekend ($M) is log-normal: log W = log F_est + log x, total sd combines both
        loc = np.log(fri_est / 1e6) + mu
        tot_sd = np.sqrt(sd ** 2 + FRI_ERR[kind] ** 2)
        mkt_sum = g.p_old_snapshot.sum()
        for r in g.itertuples():
            lo = 1e-9 if pd.isna(r.low_m) else r.low_m
            hi = np.inf if pd.isna(r.high_m) else r.high_m
            p = norm.cdf((np.log(hi) - loc) / tot_sd) - norm.cdf((np.log(lo) - loc) / tot_sd)
            rows.append({"event_id": eid, "film": r.film, "kind": kind, "k": ev.k,
                         "friday": friday.date(), "bracket": r.bracket, "low_m": r.low_m,
                         "high_m": r.high_m, "outcome": int(r.resolved_yes),
                         "p_market_raw": r.p_old_snapshot, "p_market": r.p_old_snapshot / mkt_sum,
                         "p_model": p, "model_median_M": float(np.exp(loc)),
                         "actual_M": ev.weekend / 1e6, "n_comps": n})
    b = pd.DataFrame(rows)
    b["p_avg"] = (b.p_model + b.p_market) / 2
    b.to_csv(OUT / "val_contracts.csv", index=False)
    print(f"events scored: {b.event_id.nunique()}  contracts: {len(b)}  skipped: {len(skipped)}")
    for sk in skipped:
        print("   skipped:", *sk)

    scores = []
    for kind, g in [("all", b), *b.groupby("kind")]:
        for col in ["p_market_raw", "p_market", "p_model", "p_avg"]:
            scores.append({"set": kind, "forecaster": col, "brier": ((g[col] - g.outcome) ** 2).mean(),
                           "contracts": len(g), "events": g.event_id.nunique()})
    S = pd.DataFrame(scores)
    # paired bootstrap over events: model vs market, average vs market
    for kind, g in [("all", b), *b.groupby("kind")]:
        e = g.assign(sm=(g.p_market - g.outcome) ** 2, sd=(g.p_model - g.outcome) ** 2,
                     sa=(g.p_avg - g.outcome) ** 2).groupby("event_id")[["sm", "sd", "sa"]].agg(["sum", "size"])
        k = e[("sm", "size")].to_numpy()
        idx = RNG.integers(0, len(e), (5000, len(e)))
        for col, lab in [("sd", "model minus market"), ("sa", "average minus market")]:
            diff = (e[(col, "sum")].to_numpy()[idx].sum(1) - e[("sm", "sum")].to_numpy()[idx].sum(1)) / k[idx].sum(1)
            S = pd.concat([S, pd.DataFrame([{"set": kind, "forecaster": f"bootstrap: {lab}",
                                             "brier": diff.mean(), "ci_low": np.percentile(diff, 2.5),
                                             "ci_high": np.percentile(diff, 97.5),
                                             "share_better": (diff < 0).mean(), "events": len(e)}])])
    S.to_csv(OUT / "val_scores.csv", index=False)
    print(S.round(4).to_string(index=False))

    # betting check: $1 stake on YES whenever model prob exceeds the ask
    bet = []
    for kind, g in [("all", b), *b.groupby("kind")]:
        for edge in [0.0, 0.05, 0.10]:
            ask = (g.p_market_raw + HALF_SPREAD).clip(upper=0.99)
            take = g[g.p_model > ask + edge]
            a = ask[take.index]
            pnl = take.outcome / a - 1
            bet.append({"set": kind, "min_edge": edge, "bets": len(take),
                        "events": take.event_id.nunique(), "won": int(take.outcome.sum()),
                        "profit_per_$1": pnl.mean() if len(take) else np.nan,
                        "total_profit_$": pnl.sum()})
    B = pd.DataFrame(bet)
    B.to_csv(OUT / "val_betting.csv", index=False)
    print(B.round(3).to_string(index=False))

    # calibration of the model and market (opening and later together)
    bins = [0, .05, .15, .3, .5, .7, .85, 1.0001]
    for col in ["p_model", "p_market"]:
        cal = b.assign(bin=pd.cut(b[col], bins, right=False)).groupby("bin", observed=True).agg(
            avg_p=(col, "mean"), won=("outcome", "mean"), n=("outcome", "size"))
        print(f"\ncalibration {col}\n{cal.round(3).to_string()}")

    favourites(b)


def favourites(b, seed=1):
    """Was the market's favourite bracket at Friday 7pm ET underpriced?
    Buy the highest-priced bracket of each event at price + half-spread."""
    rng = np.random.default_rng(seed)
    fav = b.loc[b.groupby("event_id").p_market_raw.idxmax()]
    rows = []
    for lab, g in [("all favourites", fav), ("favourite priced > 0.70", fav[fav.p_market_raw > .70]),
                   ("favourite priced 0.70-0.85", fav[(fav.p_market_raw > .70) & (fav.p_market_raw <= .85)])]:
        for hs in [0.0, HALF_SPREAD]:
            pnl = (g.outcome / (g.p_market_raw + hs).clip(upper=.99) - 1).to_numpy()
            bs = [pnl[rng.integers(0, len(pnl), len(pnl))].mean() for _ in range(5000)]
            rows.append({"group": lab, "half_spread": hs, "events": len(g),
                         "avg_price": g.p_market_raw.mean(), "won": g.outcome.mean(),
                         "profit_per_$1": pnl.mean(), "ci_low": np.percentile(bs, 2.5),
                         "ci_high": np.percentile(bs, 97.5)})
    F = pd.DataFrame(rows)
    F.to_csv(OUT / "val_favourites.csv", index=False)
    print("\nfavourite bracket at Friday 7pm ET\n" + F.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
