"""Data pull for the Dec 18-20 bets, version b (copy of fetch_dec18.py): only the
two opening-weekend events, plus The Numbers' /domestic data for the comparable
films used by the preview-adjusted forecast. Writes everything under bets/dec18b/:
  - raw downloads  -> bets/dec18b/raw/ ; log -> bets/dec18b/fetch_log_dec18b.csv
  - pm_ladders_<stamp>.csv   live bracket ladders (Gamma API + CLOB order books, YES and NO)
  - pm_history_<stamp>.csv   hourly YES price history of every bracket (data-api v2)
  - bom_daily_dec18b.csv     daily grosses of the two films (Box Office Mojo release pages)
  - thenumbers/<path>_domestic.json   The Numbers /domestic for each comparable film
    (GET https://api.the-numbers.com/movie/<path>/domestic, key from .env, never
    printed; cached: a film already saved is not fetched again; stops before
    spending more than CREDIT_BUDGET credits)
Re-run right before betting: market data is always re-downloaded.
Usage: python src/fetch_dec18b.py
"""
import json
import sys
from datetime import datetime, timezone

import pandas as pd

import common

OUT = common.ROOT / "bets" / "dec18b"
common.RAW = OUT / "raw"                       # redirect cache (module global used by cached_get)
common.LOG = OUT / "fetch_log_dec18b.csv"      # redirect log, existing fetch_log.csv untouched

from common import get_json  # noqa: E402
from fetch_boxoffice import daily_rows, soup  # noqa: E402
from fetch_polymarket import GAMMA, parse_bracket  # noqa: E402

EVENTS = {  # slug -> label
    "dune-part-three-opening-weekend-box-office": "dune_opening",
    "avengers-doomsday-opening-weekend-box-office": "avengers_opening",
}
RELEASES = {"rl3460727041": "Dune: Part Three",
            "rl2479981313": "Avengers: Doomsday"}
# The Numbers paths of the comparable films (title -> path); pre-2018 films have no year
TN_COMPS = {
    "Avengers: Endgame": "Avengers-Endgame-(2019)",
    # Avengers: Infinity War and The Batman: no working path found (tried, all 404)
    "Avengers: Age of Ultron": "Avengers-Age-of-Ultron",
    "Spider-Man: No Way Home": "Spider-Man-No-Way-Home-(2021)",
    "Star Wars: The Force Awakens": "Star-Wars-Ep-VII-The-Force-Awakens",
    "Star Wars: The Last Jedi": "Star-Wars-Ep-VIII-The-Last-Jedi",
    "Star Wars: The Rise of Skywalker": "Star-Wars-The-Rise-of-Skywalker-(2019)",
    "Rogue One": "Rogue-One-A-Star-Wars-Story",
    "Deadpool & Wolverine": "Deadpool-and-Wolverine-(2024)",
    "Doctor Strange in the Multiverse of Madness": "Doctor-Strange-in-the-Multiverse-of-Madness-(2022)",
    "Black Panther: Wakanda Forever": "Black-Panther-Wakanda-Forever-(2022)",
    "Thor: Love and Thunder": "Thor-Love-and-Thunder-(2022)",
    "Dune: Part Two": "Dune-Part-Two-(2024)",
    "Oppenheimer": "Oppenheimer-(2023)",
    "Barbie": "Barbie-(2023)",
    "Wicked": "Wicked-(2024)",
    "Guardians of the Galaxy Vol. 3": "Guardians-of-the-Galaxy-Vol-3-(2023)",
}
TN_BASE = "https://api.the-numbers.com/movie/{path}/domestic"
CREDIT_BUDGET = 300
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
    return pd.DataFrame(d), None


def tn_key():
    """THE_NUMBERS_API_KEY from the repo's .env (never printed)."""
    for line in (common.ROOT / ".env").read_text().splitlines():
        if "=" in line and line.split("=", 1)[0].strip() == "THE_NUMBERS_API_KEY":
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("THE_NUMBERS_API_KEY not found in .env")


def thenumbers_comps():
    import requests
    d = OUT / "thenumbers"
    d.mkdir(parents=True, exist_ok=True)
    key, spent, start = None, 0, None
    for title, path in TN_COMPS.items():
        f = d / f"{path}_domestic.json"
        if f.exists():
            continue
        if spent + 15 > CREDIT_BUDGET:
            print(f"  credit budget reached ({spent} spent): {title} not fetched")
            continue
        key = key or tn_key()
        r = requests.get(TN_BASE.format(path=path), headers={"Authorization": f"Bearer {key}"},
                         timeout=30)
        left = r.headers.get("X-Credits-Remaining")
        if left is not None:
            start = start if start is not None else int(left) + int(
                (r.json().get("meta", {}) if r.ok else {}).get("credit_cost", 0))
            spent = start - int(left)
        print(f"  {title}: HTTP {r.status_code}, credits remaining {left}, spent this run {spent}")
        if r.ok:
            f.write_bytes(r.content)
        else:
            (d / f"{path}_domestic_HTTP{r.status_code}.json").write_bytes(r.content)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%MZ")
    lad, hist = markets(stamp)
    lad.to_csv(OUT / f"pm_ladders_{stamp}.csv", index=False)
    hist.to_csv(OUT / f"pm_history_{stamp}.csv", index=False)
    daily, wk = boxoffice()
    daily.to_csv(OUT / "bom_daily_dec18b.csv", index=False)
    if "--no-thenumbers" not in sys.argv:
        thenumbers_comps()
    print("saved to", OUT, "stamp", stamp)
