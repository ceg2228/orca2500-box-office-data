"""Data pull for the Dec 18-20 bets (Dune: Part Three and Avengers: Doomsday
openings, plus their combined-opening event). Copy of fetch_dec11.py with new
events and releases and without the Wikipedia step; reuses the existing helpers
unchanged, but writes everything under bets/dec18/:
  - raw downloads  -> bets/dec18/raw/ (cache, not committed) ; log -> bets/dec18/fetch_log_dec18.csv
  - pm_ladders_<stamp>.csv   live bracket ladders (Gamma API + CLOB order books, YES and NO)
  - pm_history_<stamp>.csv   hourly YES price history of every bracket (data-api v2)
  - bom_daily_dec18.csv      daily grosses of the two films (Box Office Mojo release pages)
  - bom_weekend_2026W51.csv  weekend chart Dec 18-20 (empty until BOM posts it)
Re-run right before betting: market data is always re-downloaded.
Usage: python src/fetch_dec18.py
"""
import json
from datetime import datetime, timezone

import pandas as pd

import common

OUT = common.ROOT / "bets" / "dec18"
common.RAW = OUT / "raw"                       # redirect cache (module global used by cached_get)
common.LOG = OUT / "fetch_log_dec18.csv"       # redirect log, existing fetch_log.csv untouched

from common import get_json  # noqa: E402
from fetch_boxoffice import daily_rows, soup, weekend_rows  # noqa: E402
from fetch_polymarket import GAMMA, parse_bracket  # noqa: E402

EVENTS = {  # slug -> label
    "dune-part-three-opening-weekend-box-office": "dune_opening",
    "dune-part-three-opening-weekend-box-office-tighter-brackets": "dune_opening_tight",
    "avengers-doomsday-opening-weekend-box-office": "avengers_opening",
    "avengers-doomsday-opening-weekend-box-office-tighter-brackets": "avengers_opening_tight",
    "avengers-doomsday-opening-weekend-box-office-higher-brackets": "avengers_opening_high",
    "dune-part-three-avengers-doomsday-combined-opening-weekend-box-office": "combined_opening",
}
RELEASES = {"rl3460727041": "Dune: Part Three",
            "rl2479981313": "Avengers: Doomsday"}
HIST_V2 = "https://data-api.polymarket.com/v2/prices-history"


def book(token):
    """Best bid / ask from the live CLOB order book (None if closed / empty)."""
    b = get_json("https://clob.polymarket.com/book", "polymarket/book",
                 params={"token_id": token}, refresh=True) or {}
    bids = [float(x["price"]) for x in b.get("bids", [])]
    asks = [float(x["price"]) for x in b.get("asks", [])]
    return (max(bids) if bids else None), (min(asks) if asks else None)


def markets(stamp):
    ladders, hist_rows = [], []
    for slug, label in EVENTS.items():
        ev = get_json(GAMMA, "polymarket/events", params={"slug": slug}, refresh=True)
        if not ev:
            print(f"  !! no event for {slug}")
            continue
        ev = ev[0]
        for m in ev["markets"]:
            token, no_token = json.loads(m["clobTokenIds"])[:2]   # YES, NO tokens
            lo, hi = parse_bracket(m.get("groupItemTitle") or "")
            bid, ask = (None, None) if m.get("closed") else book(token)
            no_bid, no_ask = (None, None) if m.get("closed") else book(no_token)
            ladders.append({
                "event": label, "slug": slug, "end_date": ev.get("endDate"),
                "bracket": m.get("groupItemTitle"), "low_m": lo, "high_m": hi,
                "closed": m.get("closed"),
                "resolved_yes": json.loads(m["outcomePrices"])[0] if m.get("closed") else None,
                "last_trade": m.get("lastTradePrice"), "gamma_bid": m.get("bestBid"),
                "gamma_ask": m.get("bestAsk"), "book_bid": bid, "book_ask": ask,
                "no_bid": no_bid, "no_ask": no_ask,
                "volume_usd": m.get("volumeNum"), "yes_token": token, "quoted_utc": stamp})
            # Polymarket retired the CLOB price history (Dec 2026); the replacement
            # is data-api.polymarket.com/v2/prices-history (token_id, start, end,
            # bucket_seconds). Hourly points for the 14 days before (API maximum) min(end, now).
            end = int(min(datetime.fromisoformat(ev["endDate"].replace("Z", "+00:00")),
                          datetime.now(timezone.utc)).timestamp())
            h = get_json(HIST_V2, "polymarket/prices_v2", refresh=True, params={
                "token_id": token, "start": end - 14 * 86400, "end": end, "bucket_seconds": 3600})
            pts = {x["timestamp"]: {"t": x["timestamp"], "p": x["price"]} for x in (h or {}).get("data", [])}
            for p in sorted(pts.values(), key=lambda x: x["t"]):
                hist_rows.append({"event": label, "bracket": m.get("groupItemTitle"),
                                  "t_utc": datetime.fromtimestamp(p["t"], timezone.utc).isoformat(),
                                  "p": p["p"]})
        print(f"  {label}: {len(ev['markets'])} brackets")
    return pd.DataFrame(ladders), pd.DataFrame(hist_rows)


def boxoffice():
    d = []
    for rid, title in RELEASES.items():
        soup(f"/release/{rid}/", "bom/releases", refresh=True)      # refresh the cache
        rows = daily_rows(rid)
        print(f"  {title}: {len(rows)} daily rows")
        d += [{**r, "title": title} for r in rows]
    wk = {"year": 2026, "week_code": "2026W51", "occasion": None,
          "page": "/weekend/2026W51/", "dates": "Dec 18-20", "long_weekend": False}
    return pd.DataFrame(d), pd.DataFrame(weekend_rows(wk, refresh=True))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%MZ")
    lad, hist = markets(stamp)
    lad.to_csv(OUT / f"pm_ladders_{stamp}.csv", index=False)
    hist.to_csv(OUT / f"pm_history_{stamp}.csv", index=False)
    daily, wk = boxoffice()
    daily.to_csv(OUT / "bom_daily_dec18.csv", index=False)
    wk.to_csv(OUT / "bom_weekend_2026W51.csv", index=False)
    print("saved to", OUT, "stamp", stamp)
