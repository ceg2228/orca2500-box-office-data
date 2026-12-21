"""Step 2.5: Deadline's Saturday projection vs the Polymarket price at Saturday 7 PM ET.

For every film in data/processed/deadline_saturday_errors.csv used in the step-1
statistics (in_stats: wide, chart line, BOM actual, not a holiday weekend) that also
has a resolved Polymarket opening-weekend ladder (data/processed/pm_bom_matched.csv,
matched on the Box Office Mojo release id; brackets from pm_markets.csv):
  - each bracket's YES price at Saturday 7 PM ET from data-api.polymarket.com/v2/
    prices-history (the endpoint fetch_dec11.py uses) with as_of = Sat 7 PM ET: the last
    price bucket at or before it (1-3 h buckets for older markets, so the price can be
    up to a few hours earlier; hours_before_sat7pm records it);
    raw responses cached in bets/dec18b/raw/
  - (i)   market: prices normalized to sum 1 within each event
  - (ii)  Deadline: log-normal, centre projection x 10^BIAS, sd SD (log10)
  - (iii) 50/50 average of (i) and (ii)
  - Brier score per bracket against the resolved outcome, averaged over all brackets;
    plus every blend weight w on Deadline in W_GRID; paired bootstrap over films.
  - film by film: market median at Sat 7 PM (from the bracket CDF) vs Deadline's
    projection, and which was closer to the actual 3-day.
CAVEAT: BIAS and SD come from step 1, which used the same films (in-sample), so (ii)
is flattered somewhat.
Usage : python src/deadline_vs_market.py
Output: bets/dec18b/dvm_contracts.csv, dvm_films.csv, dvm_scores.csv
"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import norm

import common

OUT = common.ROOT / "bets" / "dec18b"
common.RAW = OUT / "raw"
common.LOG = OUT / "fetch_log_dec18b.csv"
from common import PROCESSED, get_json  # noqa: E402

HIST_V2 = "https://data-api.polymarket.com/v2/prices-history"
BIAS, SD = 0.0169, 0.0268          # step 1, $50M+ projections (x1.040)
W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
ET = ZoneInfo("America/New_York")


def sat7pm(fri):
    d = pd.Timestamp(fri).date() + timedelta(days=1)
    return datetime(d.year, d.month, d.day, 19, 0, tzinfo=ET)


def price_at(token, t):
    """Price at t via as_of (the hourly start/end window is empty for older markets;
    as_of returns the last bucket at or before t, 1-3 h resolution). Returns
    (price, bucket timestamp, resolution seconds)."""
    end = int(t.timestamp())
    h = get_json(HIST_V2, "polymarket/prices_v2_asof", params={"token_id": token, "as_of": end})
    pts = [x for x in (h or {}).get("data", []) if x["timestamp"] <= end]
    if not pts:
        return np.nan, np.nan, np.nan
    x = max(pts, key=lambda x: x["timestamp"])
    return x["price"], x["timestamp"], x.get("resolution_seconds", np.nan)


def deadline_prob(proj, lo, hi):
    mu = np.log10(proj) + BIAS
    a = 0.0 if pd.isna(lo) else norm.cdf((np.log10(lo) - mu) / SD)
    b = 1.0 if pd.isna(hi) else norm.cdf((np.log10(hi) - mu) / SD)
    return b - a


def median_from_ladder(g, col):
    """Median of the bracket distribution, linear within closed brackets."""
    g = g.sort_values("low_m", na_position="first")
    cum = 0.0
    for r in g.itertuples():
        p = getattr(r, col)
        if cum + p >= 0.5:
            if pd.isna(r.low_m) or pd.isna(r.high_m):
                return (r.high_m if pd.isna(r.low_m) else r.low_m), "open bracket"
            return r.low_m + (0.5 - cum) / p * (r.high_m - r.low_m), ""
        cum += p
    return np.nan, ""


def boot(diff_by_film, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    v = diff_by_film.values
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def main():
    D = pd.read_csv(PROCESSED / "deadline_saturday_errors.csv")
    D = D[D.in_stats]
    M = pd.read_csv(PROCESSED / "pm_bom_matched.csv")
    M = M[(M.weekend_kind == "opening") & (M.status == "agree")]
    P = pd.read_csv(PROCESSED / "pm_markets.csv")
    J = D.merge(M[["event_id", "bom_release_id", "pm_url"]], on="bom_release_id")
    rows = []
    for r in J.itertuples():
        t = sat7pm(r.weekend_fri)
        for m in P[P.event_id == r.event_id].itertuples():
            p, ts, res = price_at(m.yes_token, t)
            rows.append({"film": r.bom_title, "weekend_fri": r.weekend_fri, "event_id": r.event_id,
                         "bracket": m.bracket, "low_m": m.low_m, "high_m": m.high_m,
                         "outcome": float(m.resolved_yes), "price_sat7pm": p,
                         "price_time_utc": pd.to_datetime(ts, unit="s", utc=True) if ts == ts else pd.NaT,
                         "hours_before_sat7pm": (t.timestamp() - ts) / 3600 if ts == ts else np.nan,
                         "resolution_h": res / 3600 if res == res else np.nan,
                         "deadline_proj": r.projection, "actual_m": r.actual_m})
    C = pd.DataFrame(rows)
    bad = C.groupby("event_id").price_sat7pm.apply(lambda s: s.isna().any())
    print(f"price age before Sat 7 PM ET (hours): median {C.hours_before_sat7pm.median():.1f}, "
          f"max {C.hours_before_sat7pm.max():.1f}; bucket size (h): {C.resolution_h.value_counts().to_dict()}")
    print(f"events: {C.event_id.nunique()} ({bad.sum()} dropped: a bracket had no price by Sat 7 PM); "
          f"films: {C.film.nunique()}")
    C = C[~C.event_id.isin(bad[bad].index)].copy()
    C["market"] = C.price_sat7pm / C.groupby("event_id").price_sat7pm.transform("sum")
    C["deadline"] = [deadline_prob(a, b, c) for a, b, c in zip(C.deadline_proj, C.low_m, C.high_m)]
    for w in W_GRID:
        C[f"w{w}"] = w * C.deadline + (1 - w) * C.market
        C[f"brier_w{w}"] = (C[f"w{w}"] - C.outcome) ** 2
    C.to_csv(OUT / "dvm_contracts.csv", index=False)

    S = []
    by_film = C.groupby("film")[[f"brier_w{w}" for w in W_GRID]].mean()
    for w in W_GRID:
        lo, hi = boot(by_film[f"brier_w{w}"] - by_film["brier_w0.0"])
        S.append({"w_deadline": w, "label": {0.0: "(i) market", 0.5: "(iii) 50/50 average",
                                             1.0: "(ii) Deadline x1.040, sd 0.0268"}.get(w, ""),
                  "brier_per_bracket": C[f"brier_w{w}"].mean(),
                  "brier_per_film_mean": by_film[f"brier_w{w}"].mean(),
                  "vs_market_ci95": f"[{lo:+.4f}, {hi:+.4f}]"})
    S = pd.DataFrame(S)
    S.to_csv(OUT / "dvm_scores.csv", index=False)
    print(f"\n=== Brier score (lower is better); {len(C)} brackets, {C.film.nunique()} films; "
          f"CI = paired bootstrap over films of (score - market score)")
    print(S.round(4).to_string(index=False))
    best = S.loc[S.brier_per_bracket.idxmin(), "w_deadline"]
    print(f"best weight on Deadline: {best}")

    F = []
    for (film, ev), g in C.groupby(["film", "event_id"]):
        med, note = median_from_ladder(g, "market")
        proj, act = g.deadline_proj.iloc[0], g.actual_m.iloc[0]
        F.append({"weekend_fri": g.weekend_fri.iloc[0], "film": film, "event_id": ev,
                  "n_brackets": len(g), "deadline_proj": proj, "deadline_x1.04": proj * 10 ** BIAS,
                  "market_median": med, "median_note": note, "actual": act,
                  "market_vs_deadline": "above" if med > proj else ("below" if med < proj else "equal"),
                  "closer": ("market" if abs(np.log(med / act)) < abs(np.log(proj / act)) else "Deadline")
                  if med == med else "",
                  "p_market_winning": g.loc[g.outcome == 1, "market"].sum(),
                  "p_deadline_winning": g.loc[g.outcome == 1, "deadline"].sum()})
    F = pd.DataFrame(F).sort_values("weekend_fri")
    F.to_csv(OUT / "dvm_films.csv", index=False)
    # one line per film: the event with the most brackets
    F1 = F.sort_values("n_brackets", ascending=False).drop_duplicates("film").sort_values("weekend_fri")
    print(f"\n=== film by film (one ladder per film, the one with most brackets); prices at Sat 7 PM ET")
    print(F1[["weekend_fri", "film", "deadline_proj", "market_median", "median_note", "actual",
              "market_vs_deadline", "closer", "p_market_winning", "p_deadline_winning"]]
          .round(2).to_string(index=False, max_colwidth=34))
    ok = F1[F1.median_note == ""]
    print(f"\nmarket median below Deadline: {(F1.market_vs_deadline == 'below').sum()} of {len(F1)} films; "
          f"closer to actual (closed-bracket medians, n={len(ok)}): market {(ok.closer == 'market').sum()}, "
          f"Deadline {(ok.closer == 'Deadline').sum()}")
    for side in ["below", "above"]:
        g = ok[ok.market_vs_deadline == side]
        if len(g):
            print(f"  when the market was {side} Deadline (n={len(g)}): market closer {(g.closer == 'market').sum()}, "
                  f"actual above Deadline's projection in {(g.actual > g.deadline_proj).sum()}")
    return best


if __name__ == "__main__":
    main()
