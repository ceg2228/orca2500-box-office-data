"""Stage 1 data pull for the Dec 11-13 bets (Zero A.D. opening, Hunger Games:
Sunrise on the Reaping 4th weekend). New file; reuses the existing helpers
unchanged, but writes everything under data/dec11/ so no existing file changes:
  - raw downloads  -> data/dec11/raw/ (cache) ; log -> data/dec11/fetch_log_dec11.csv
  - pm_ladders_<stamp>.csv   live + past bracket ladders (Gamma API + CLOB order books, YES and NO)
  - pm_history_<stamp>.csv   hourly YES price history of every bracket (data-api v2)
  - bom_daily_dec11.csv      daily grosses of the two films (Box Office Mojo release pages)
  - bom_weekend_2026W49.csv  weekend chart Dec 4-6 (Hunger Games weekend 3)
  - wiki_dec11.csv           daily Wikipedia user pageviews
Re-run right before betting: market data is always re-downloaded.
Usage: python src/fetch_dec11.py
"""
import json
from datetime import datetime, timezone
from urllib.parse import quote

import pandas as pd

import common

OUT = common.ROOT / "data" / "dec11"
common.RAW = OUT / "raw"                       # redirect cache (module global used by cached_get)
common.LOG = OUT / "fetch_log_dec11.csv"       # redirect log, existing fetch_log.csv untouched

from common import SESSION, get_json  # noqa: E402
from fetch_boxoffice import daily_rows, soup, weekend_rows  # noqa: E402
from fetch_polymarket import GAMMA, parse_bracket  # noqa: E402

EVENTS = {  # slug -> label
    "zero-ad-opening-weekend-box-office": "zero_ad_opening",
    "the-hunger-games-sunrise-on-the-reaping-4th-weekend-box-office": "hg_weekend_4",
    "the-hunger-games-sunrise-on-the-reaping-3rd-weekend-box-office": "hg_weekend_3",
    "the-hunger-games-sunrise-on-the-reaping-2nd-weekend-box-office": "hg_weekend_2",
}
RELEASES = {"rl3135209473": "Zero A.D.: The Birth of Christ",
            "rl2490269697": "The Hunger Games: Sunrise on the Reaping"}
WIKI = {"Zero_A._D.:_The_Birth_of_Christ": ("20260901", None),
        "The_Hunger_Games:_Sunrise_on_the_Reaping": ("20260901", None)}
HIST_V2 = "https://data-api.polymarket.com/v2/prices-history"
PV = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
      "all-access/user/{a}/daily/{s}/{e}")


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
    return pd.DataFrame(ladders), pd.DataFrame(hist_rows)


def boxoffice():
    d = []
    for rid, title in RELEASES.items():
        soup(f"/release/{rid}/", "bom/releases", refresh=True)      # refresh the cache
        rows = daily_rows(rid)
        print(f"  {title}: {len(rows)} daily rows")
        d += [{**r, "title": title} for r in rows]
    wk = {"year": 2026, "week_code": "2026W49", "occasion": None,
          "page": "/weekend/2026W49/", "dates": "Dec 4-6", "long_weekend": False}
    return pd.DataFrame(d), pd.DataFrame(weekend_rows(wk, refresh=True))


def wiki():
    # Wikimedia asks automated clients for a descriptive User-Agent (generic ones get 429)
    SESSION.headers["User-Agent"] = "ORCA2500-course-project/1.0 (student data-science project; python-requests)"
    end = datetime.now(timezone.utc).strftime("%Y%m%d")
    rows = []
    for art, (s, e) in WIKI.items():
        data = get_json(PV.format(a=quote(art, safe=""), s=s, e=e or end), "wiki", refresh=True)
        items = (data or {}).get("items", [])
        print(f"  wiki {art}: {len(items)} days")
        rows += [{"article": art, "date": i["timestamp"][:8], "views": i["views"]} for i in items]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%MZ")
    lad, hist = markets(stamp)
    lad.to_csv(OUT / f"pm_ladders_{stamp}.csv", index=False)
    hist.to_csv(OUT / f"pm_history_{stamp}.csv", index=False)
    daily, wk = boxoffice()
    daily.to_csv(OUT / "bom_daily_dec11.csv", index=False)
    wk.to_csv(OUT / "bom_weekend_2026W49.csv", index=False)
    wiki().to_csv(OUT / "wiki_dec11.csv", index=False)
    print("saved to", OUT, "stamp", stamp)
