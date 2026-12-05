"""Fetch Polymarket box-office events (resolved + active), their bracket markets,
and the daily/hourly YES price history of each bracket.

Outputs (data/processed/):
  pm_events.csv   one row per event (film, weekend type, resolution text, volume)
  pm_markets.csv  one row per bracket market (bounds in $M, resolved YES?, prices
                  at fixed times before the weekend)
  pm_active.csv   same as pm_markets but for events still open (live quotes)

Nothing is estimated here: every value is read from the API response.
Bracket bounds are parsed from Polymarket's own bracket label; labels the
parser does not understand are left blank and listed in pm_unparsed_labels.txt.

Usage:  python src/fetch_polymarket.py [--no-history] [--refresh-active]
"""
import argparse
import json
import re
from datetime import datetime, timedelta, timezone

import pandas as pd

from common import PROCESSED, get_json

GAMMA = "https://gamma-api.polymarket.com/events"
CLOB_HIST = "https://clob.polymarket.com/prices-history"
BOX_OFFICE_TAG = 51  # Polymarket tag "Box Office" (GET /tags/slug/box-office)


def fetch_events(closed, refresh):
    events, offset = [], 0
    while True:
        page = get_json(GAMMA, "polymarket/events", refresh=refresh, params={
            "tag_id": BOX_OFFICE_TAG, "closed": str(closed).lower(),
            "limit": 100, "offset": offset})
        if not page:
            break
        events += page
        offset += 100
    return events


ORDINALS = {"opening": 1, "first": 1, "second": 2, "third": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8}


def weekend_kind(title):
    """'opening', 'weekend_2', ... from the event title; None if not a
    single-film weekend-gross event (e.g. 'Highest grossing movie this weekend')."""
    t = title.lower()
    if "weekend" not in t or "box office" not in t or "highest grossing" in t or " vs" in t:
        return None
    m = re.search(r"(\d+)(?:st|nd|rd|th)\s+(?:\d-day\s+)?weekend", t)
    if m:
        n = int(m.group(1))
    else:
        m = re.search(r"\b(" + "|".join(ORDINALS) + r")\b\s+(?:\d-day\s+)?weekend", t)
        if not m:
            return "other_weekend"
        n = ORDINALS[m.group(1)]
    return "opening" if n == 1 else f"weekend_{n}"


def weekend_days(text):
    m = re.search(r"(\d)-day", text.lower())
    return int(m.group(1)) if m else None


def film_from_title(title):
    m = re.search(r"[\"'“‘](.+?)[\"'”’]\s", title)
    return m.group(1) if m else None


NUM = r"(\d+(?:\.\d+)?)\s*([mbk]?)"


def _to_m(x, unit):
    v = float(x)
    return v * 1000 if unit == "b" else v / 1000 if unit == "k" else v


def parse_bracket(label):
    """Return (low_$M, high_$M) from labels like '<65m', '65-75m', '>105m',
    '75m-85m', '$1.2b+'. None means open-ended. Unknown -> (nan, nan)."""
    s = label.strip().lower().replace("$", "").replace(",", "").replace(" ", "")
    s = s.replace("–", "-").replace("—", "-").replace("million", "m")
    m = re.fullmatch(r"(?:<|under|lessthan|below)" + NUM, s)
    if m:
        return None, _to_m(*m.groups())
    m = re.fullmatch(r"(?:>|over|morethan)" + NUM, s) or re.fullmatch(NUM + r"\+", s)
    if m:
        return _to_m(*m.groups()), None
    m = re.fullmatch(NUM + r"(?:-|to)" + NUM, s)
    if m:
        a, ua, b, ub = m.groups()
        ua = ua or ub
        return _to_m(a, ua), _to_m(b, ub)
    return float("nan"), float("nan")


def price_history(token_id, end, refresh):
    """Hourly YES prices for the 14 days before `end` (+1 day).
    The CLOB returns nothing for resolved markets with interval=max at hourly
    fidelity, so an explicit startTs/endTs window is used; if that is empty
    we fall back to daily points over the market's whole life."""
    e = int(end.timestamp()) + 86400
    data = get_json(CLOB_HIST, "polymarket/prices", refresh=refresh, params={
        "market": token_id, "startTs": e - 15 * 86400, "endTs": e, "fidelity": 60})
    hist = (data or {}).get("history", [])
    if not hist:
        data = get_json(CLOB_HIST, "polymarket/prices", refresh=refresh, params={
            "market": token_id, "interval": "max", "fidelity": 1440})
        hist = (data or {}).get("history", [])
    return hist


def price_at(hist, ts):
    """Last traded/mid price at or before unix time ts (None if none yet)."""
    before = [h for h in hist if h["t"] <= ts]
    return before[-1]["p"] if before else None


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="minutes")


def flatten(events, with_history, refresh):
    ev_rows, mk_rows, unparsed = [], [], set()
    for e in events:
        kind = weekend_kind(e["title"])
        desc = e.get("description", "")
        # Resolution source = whichever site the rules name first (older markets
        # used Box Office Mojo, newer ones The Numbers with BOM as fallback).
        m_src = re.search(r"the-numbers\.com|boxofficemojo\.com", desc, re.I)
        src = m_src.group(0).lower() if m_src else None
        imdb = re.search(r"boxofficemojo\.com/title/(tt\d+)", desc)
        ev_rows.append({
            "event_id": e["id"], "slug": e["slug"], "title": e["title"],
            "film": film_from_title(e["title"]), "weekend_kind": kind,
            "created": e.get("creationDate") or e.get("createdAt"),
            "end_date": e.get("endDate"), "closed": e.get("closed"),
            "volume_usd": e.get("volume"), "n_markets": len(e.get("markets", [])),
            "primary_resolution_source": src,
            "weekend_days": weekend_days(e["title"]) or weekend_days(desc),
            "imdb_id_in_rules": imdb.group(1) if imdb else None,
            "url": f"https://polymarket.com/event/{e['slug']}",
            "description": desc,
        })
        end = datetime.fromisoformat(e["endDate"].replace("Z", "+00:00")) if e.get("endDate") else None
        for m in e.get("markets", []):
            label = m.get("groupItemTitle") or ""
            lo, hi = parse_bracket(label) if label else (float("nan"), float("nan"))
            if label and lo != lo and hi != hi:  # both NaN
                unparsed.add(f"{e['slug']}\t{label}")
            prices = json.loads(m.get("outcomePrices") or "[]")
            tokens = json.loads(m.get("clobTokenIds") or "[]")
            yes_final = float(prices[0]) if prices else None
            row = {
                "event_id": e["id"], "slug": e["slug"], "film": film_from_title(e["title"]),
                "weekend_kind": kind, "market_id": m["id"], "question": m.get("question"),
                "bracket": label, "low_m": lo, "high_m": hi,
                "yes_token": tokens[0] if tokens else None,
                "volume_usd": m.get("volumeNum"), "closed": m.get("closed"),
                "uma_status": m.get("umaResolutionStatus"),
                # for resolved markets: 1 = this bracket won, 0 = lost
                "resolved_yes": (1 if yes_final == 1 else 0 if yes_final == 0 else None)
                if m.get("closed") else None,
                "last_trade_price": m.get("lastTradePrice"),
                "best_bid": m.get("bestBid"), "best_ask": m.get("bestAsk"),
                "end_date": e.get("endDate"),
            }
            if with_history and tokens and end is not None:
                hist = price_history(tokens[0], end, refresh and not m.get("closed"))
                row["n_price_points"] = len(hist)
                row["first_price_time"] = iso(hist[0]["t"]) if hist else None
                # endDate is Sunday 12:00 UTC for 3-day weekends -> Friday 00:00 UTC
                # (Thu ~8pm ET, around when previews start) is end - 2.5 days.
                for name, delta in [("p_fri0000utc", timedelta(days=2, hours=12)),
                                    ("p_minus3d", timedelta(days=3)),
                                    ("p_minus7d", timedelta(days=7))]:
                    row[name] = price_at(hist, int((end - delta).timestamp()))
            mk_rows.append(row)
    return pd.DataFrame(ev_rows), pd.DataFrame(mk_rows), sorted(unparsed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-history", action="store_true")
    ap.add_argument("--refresh-active", action="store_true", default=True)
    a = ap.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    fetched = datetime.now(timezone.utc).isoformat(timespec="seconds")

    closed = fetch_events(True, refresh=False)
    active = fetch_events(False, refresh=a.refresh_active)
    print(f"closed events: {len(closed)}   active events: {len(active)}")

    ev_c, mk_c, un_c = flatten(closed, not a.no_history, refresh=False)
    ev_a, mk_a, un_a = flatten(active, not a.no_history, refresh=a.refresh_active)
    ev = pd.concat([ev_c, ev_a]).drop_duplicates("event_id")
    ev["fetched_utc"] = fetched
    mk_a["quoted_utc"] = fetched
    ev.to_csv(PROCESSED / "pm_events.csv", index=False)
    mk_c.to_csv(PROCESSED / "pm_markets.csv", index=False)
    mk_a.to_csv(PROCESSED / "pm_active.csv", index=False)
    (PROCESSED / "pm_unparsed_labels.txt").write_text("\n".join(un_c + un_a))

    wk = ev_c[ev_c.weekend_kind.notna()]
    print(f"resolved weekend events: {len(wk)} ({wk.weekend_kind.value_counts().to_dict()})")
    print(f"resolved bracket markets: {len(mk_c)}; unparsed labels: {len(un_c)}")
    ok = mk_c.groupby("event_id").resolved_yes.sum()
    print(f"events with exactly one winning bracket: {(ok == 1).sum()} / {len(ok)}")


if __name__ == "__main__":
    main()
