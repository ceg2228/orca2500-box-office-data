"""Market price for each resolved bracket at a FAIR time: Friday 00:00 UTC of
the weekend being forecast (Thursday 7-8pm US Eastern, before Thursday-preview
grosses are reported and before any Friday gross exists).

Why this script exists (leakage audit, Dec 2026)
------------------------------------------------
fetch_polymarket.py took the price at "event endDate - 2.5 days", assuming every
event ends Sunday 12:00 UTC. Many events end Monday 12:00 UTC, so for those the
price was read on SATURDAY 00:00 UTC, after Thursday previews and most of Friday
had been reported. That handed the market information our model never had.
Here the Friday is taken from the Box Office Mojo weekend the event resolved on,
not from the event's endDate.

Input : pm_bom_matched.csv, pm_markets.csv, cached CLOB price histories
        (data/raw/polymarket/prices, saved by fetch_polymarket.py; nothing new is
        downloaded unless a history is missing from the cache)
Output: data/processed/pm_snapshots.csv, one row per bracket contract
Usage : python src/market_snapshot.py
"""
import re
from datetime import datetime, timezone

import pandas as pd

from check_resolution import bom_end_date
from common import PROCESSED
from fetch_polymarket import price_history

MAX_PRICE_AGE_H = 48   # a price point older than this is treated as missing


def friday_utc(bom_page, bom_dates):
    """Friday 00:00 UTC of the 3-day weekend Box Office Mojo reports."""
    year = int(re.search(r"/weekend/(\d{4})W", bom_page).group(1))
    end = bom_end_date(year, bom_dates)          # Sunday
    return pd.Timestamp(end, tz="UTC") - pd.Timedelta(days=2)


def main():
    matched = pd.read_csv(PROCESSED / "pm_bom_matched.csv")
    matched = matched[matched.status.isin(["agree", "DISAGREE"]) & (matched.weekend_days == 3)]
    mk = pd.read_csv(PROCESSED / "pm_markets.csv")
    rows = []
    for ev in matched.itertuples():
        fri = friday_utc(ev.bom_page, ev.bom_dates)
        ts = int(fri.timestamp())
        for m in mk[mk.event_id == ev.event_id].itertuples():
            if not isinstance(m.yes_token, str) or not isinstance(m.end_date, str):
                continue
            end = datetime.fromisoformat(m.end_date.replace("Z", "+00:00"))
            hist = price_history(m.yes_token, end, refresh=False)
            before = [h for h in hist if h["t"] <= ts]
            p, t = (before[-1]["p"], before[-1]["t"]) if before else (None, None)
            age = (ts - t) / 3600 if t is not None else None
            old_snap = pd.Timestamp(end) - pd.Timedelta(days=2, hours=12)
            rows.append({
                "event_id": ev.event_id, "market_id": m.market_id, "bracket": m.bracket,
                "friday_utc": fri.isoformat(),
                "p_snapshot": p if (age is not None and age <= MAX_PRICE_AGE_H) else None,
                "price_point_utc": datetime.fromtimestamp(t, timezone.utc).isoformat() if t else None,
                "price_age_hours": age,
                "old_snapshot_utc": old_snap.isoformat(),
                "old_snapshot_hours_after_friday": (old_snap - fri).total_seconds() / 3600,
                "p_old_snapshot": m.p_fri0000utc,
            })
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "pm_snapshots.csv", index=False)
    ev = out.groupby("event_id").old_snapshot_hours_after_friday.first()
    print(f"contracts: {len(out)}  with a fair-time price: {out.p_snapshot.notna().sum()}")
    print("old snapshot, hours after Friday 00:00 UTC (events):")
    print(ev.round(1).value_counts().sort_index().to_string())
    ch = out.dropna(subset=["p_snapshot", "p_old_snapshot"])
    print(f"contracts whose price changed: {(ch.p_snapshot != ch.p_old_snapshot).sum()} of {len(ch)}")


if __name__ == "__main__":
    main()
