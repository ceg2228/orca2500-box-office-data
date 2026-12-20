"""How accurate are Deadline's Saturday-morning 3-day projections for wide openers?

1. Page through https://deadline.com/v/box-office/page/N/ back to January 2023
   and keep box-office articles whose listing timestamp is Friday-Monday
   (by last-update time: Deadline only shows the last update, and many
   weekend reports get a final Monday update.)
2. Fetch each article. Deadline keeps earlier updates in the article, so find
   the "SATURDAY AM" section (or the first Saturday update) and extract each
   film's 3-day projection ("$370M+" -> 370, "$80M-$85M" -> 82.5).
3. Match films to data/processed/bom_releases.csv / bom_weekends.csv (opening
   weekend actuals) and compute log10(actual / projection).
Polite fetching: at most one request every 3 seconds, normal browser user
agent, raw HTML cached in data/raw/deadline/ (git-ignored), never re-fetched
except listing page 1-3 (newest posts) when --refresh is given.

Usage : python src/deadline_projections.py crawl     (listing pages + articles; slow)
        python src/deadline_projections.py parse     (no network: parse the cache)
Output: data/processed/deadline_listing.csv, data/processed/deadline_saturday_errors.csv
"""
import hashlib
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from common import PROCESSED, ROOT

CACHE = ROOT / "data" / "raw" / "deadline"
LISTING = "https://deadline.com/v/box-office/page/{n}/"
START = pd.Timestamp("2023-01-01")
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
GAP = 3.0
_last = [0.0]


def get(url, refresh=False):
    """Cached GET, at most one network request every GAP seconds."""
    CACHE.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", url.split("deadline.com/")[-1]).strip("_")[:120]
    f = CACHE / f"{slug}_{hashlib.md5(url.encode()).hexdigest()[:8]}.html"
    if f.exists() and not refresh:
        return f.read_text(errors="replace")
    wait = GAP - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()
    r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
    if r.status_code != 200:
        print(f"  HTTP {r.status_code} {url}", flush=True)
        return None
    f.write_text(r.text)
    return r.text


def listing_cards(html):
    s = BeautifulSoup(html, "lxml")
    rows = []
    for t in s.find_all("time", class_="c-timestamp"):
        card = t
        for _ in range(8):
            card = card.parent
            a = card.find("a", class_="c-title__link") if card else None
            if a:
                break
        if not a:
            continue
        rows.append({"url": a["href"], "title": a.get_text(" ", strip=True),
                     "updated": t["datetime"]})
    return rows


def crawl_listing(refresh=False, stop_at=None):
    """Newest first; each page's weekend articles are fetched right away, so a
    crawl cut short (stop_at 'HH:MM' local time) still leaves a contiguous sample."""
    rows, n = [], 1
    while True:
        if stop_at and datetime.now().strftime("%H:%M") >= stop_at:
            print(f"  time limit {stop_at} reached at page {n}", flush=True)
            break
        url = "https://deadline.com/v/box-office/" if n == 1 else LISTING.format(n=n)
        html = get(url, refresh=refresh and n <= 3)
        if html is None:
            break
        cards = listing_cards(html)
        if not cards:
            print(f"  page {n}: no cards, stop", flush=True)
            break
        rows += cards
        for r in weekend_articles(pd.DataFrame(cards)).itertuples():
            get(r.url.split("#")[0])
        oldest = min(pd.Timestamp(c["updated"][:10]) for c in cards)
        if n % 10 == 0:
            print(f"  page {n}: oldest {oldest.date()}", flush=True)
        if oldest < START:
            break
        n += 1
    L = pd.DataFrame(rows).drop_duplicates("url")
    L["updated_local"] = L.updated.str[:19]
    L.to_csv(PROCESSED / "deadline_listing.csv", index=False)
    print(f"listing: {n} pages, {len(L)} posts", flush=True)
    return L


def weekend_articles(L):
    t = pd.to_datetime(L.updated.str[:19])
    keep = (L.url.str.contains("box-office", regex=False)
            # non-domestic / specialty reports; recap posts need no rule (no Saturday section)
            & ~L.url.str.contains(r"indie|specialty|broadway|international|global|china|saudi|"
                                  r"/uk-|#comments", regex=True)
            # the listing shows the LAST update (Deadline also rewrites published_time),
            # and many weekend reports get a final Monday update, so Fri-Mon is kept
            & t.dt.dayofweek.isin([4, 5, 6, 0]) & (t >= START))
    return L[keep].assign(updated_t=t[keep]).sort_values("updated_t", ascending=False)


# ---------------------------------------------------------------- parsing
HEADER = re.compile(r"^\s*([^:$]{3,100}?)\s*:")       # short label, no '$', ending in ':'
DAYWORD = re.compile(r"\b(thursday|friday|saturday|sunday|monday)\b", re.I)
MONEY = r"\$?\s*([\d]+(?:[.,]\d+)*)\s*([MKB])?"
THREE_DAY = re.compile(r"3[- ]?day:?\s*" + MONEY + r"(?:\s*[-–]\s*" + MONEY + r")?\s*(\+)?", re.I)


# unlabeled 3-day right after the Friday figure: 'Fri $1.4M, $3.5M/Wk 1'
BARE_3DAY = re.compile(r"Fri\.?\s*\$[\d.,]+\s*[MK]?\s*,?\s*\$([\d.,]+)\s*([MK])?\s*(?=[/,]\s*W(?:ee)?k)")


def to_millions(num, unit):
    """'3.575','M' -> 3.575 ; '538,8','K' -> 0.5388 ; '1,050','K' -> 1.05."""
    if num is None:
        return np.nan
    if "," in num:
        whole, frac = num.rsplit(",", 1)
        num = num.replace(",", "") if len(frac) == 3 else whole.replace(",", "") + "." + frac
    v = float(num)
    return {"K": v / 1e3, "B": v * 1e3}.get((unit or "M").upper()[:1], v)


def parse_chart_line(t):
    """'Dune: Part Three (WB) 3,602 theaters, Fri $40M, 3-day $80M-$85M/Wk 1'"""
    wk = re.search(r"[/,]\s*W(?:ee)?k\.?\s*(\d+)", t)          # '/Wk 1' or ', Wk 1'
    if not wk:
        return None
    t = t[:wk.end()]                               # one film per line: cut at its first 'Wk N'
    m3 = THREE_DAY.search(t)
    mb = None if m3 else BARE_3DAY.search(t)
    if not (m3 or mb) or not re.search(r"\([^)]*\)", t):
        return None
    if "(re)" in t.lower():                       # re-releases are not openers
        return None
    if re.search(r"3[- ]?day[^/]*\([+-]\d+%\)", t):   # holdover mislabelled 'Wk 1' (has a % change)
        return None
    head = re.split(r"\s*[.…]*\s*\(", t, maxsplit=1)[0]    # 'SpongeBob Movie..(Par)' -> 'SpongeBob Movie'
    title = re.sub(r"^\s*\d+\s*[.)]+\s*\)?\s*", "", head).strip(" ‘’'\".…")
    dist = re.search(r"\(([^)]*)\)", t).group(1)
    th = re.search(r"\)\s*([\d,]{3,})", t)       # first count after the distributor
    if mb:                                         # unlabeled 3-day
        lo, hi, plus, raw = to_millions(mb.group(1), mb.group(2)), np.nan, False, mb.group(0)
    else:
        lo = to_millions(m3.group(1), m3.group(2) or m3.group(4))
        hi = to_millions(m3.group(3), m3.group(4)) if m3.group(3) else np.nan
        plus, raw = bool(m3.group(5)), m3.group(0)
    return {"title": title, "distributor": dist, "week": int(wk.group(1)),
            "theaters": int(th.group(1).replace(",", "")) if th else np.nan,
            "proj_low": lo, "proj_high": hi, "plus": plus,
            "projection": lo if np.isnan(hi) else (lo + hi) / 2,
            "raw_3day": raw.strip()}


def sections(html):
    """[(header, [chart lines])] in document order (newest update first)."""
    body = BeautifulSoup(html, "lxml").find("div", class_="a-content")
    if body is None:
        return []
    out = [("(top)", [], [])]
    for el in body.find_all(["p", "li", "h2", "h3", "h4"]):
        t = el.get_text(" ", strip=True)
        t = re.sub(r"\s+", " ", t.replace(" ,", ",")).replace(" /", "/")
        h = HEADER.match(t)
        day = DAYWORD.search(h.group(1)) if h else None     # first day word = the section's day
        if el.name != "li" and day:
            out.append((day.group(1).upper() + " | " + h.group(1).strip(), [], [t]))
            continue
        if el.name == "p":
            out[-1][2].append(t)
        if re.search(r"[/,]\s*W(?:ee)?k\.?\s*\d", t) and "$" in t:
            out[-1][1].append(t)
    return out


def saturday_section(secs):
    """All sections whose header's first day word is SATURDAY, merged; 'SATURDAY AM'
    sections first, otherwise document order reversed (earliest Saturday update
    first, since newer updates sit higher in the article). None if there are none.
    Later duplicates of a film are dropped, so the earliest/AM projection wins."""
    sat = [s for s in secs if s[0].startswith("SATURDAY |")]
    if not sat:
        return None
    am = [s for s in sat if re.search(r"SATURDAY\s+(?:\d+\s*)?AM\b", s[0].split(" | ", 1)[1], re.I)]
    rest = [s for s in reversed(sat) if s not in am]
    order = am + rest
    return (order[0][0].split(" | ", 1)[1], [l for s in order for l in s[1]],
            [p for s in order for p in s[2]])


def bom_openers():
    w = pd.read_csv(PROCESSED / "bom_weekends.csv")
    # holiday weekend = BOM has a separate holiday page for that week (Easter is a normal 3-day)
    hol = set(w[w.occasion.notna() & (w.occasion != "easter_weekend")].week_code)
    w = w[w.occasion.isna() & (w.weeks_in_release == 1)].copy()
    w["long_weekend"] = w.week_code.isin(hol)
    start = w.dates.str.extract(r"^([A-Za-z]{3}) (\d+)")
    yr = w.year - ((start[0] == "Dec") & (w.week_code.str[-2:].astype(int) <= 2)).astype(int)
    w["fri"] = pd.to_datetime(start[0] + " " + start[1] + " " + yr.astype(str), format="%b %d %Y")
    return w


REISSUE = re.compile(r"anniversary|re-?release|re-?issue|remaster", re.I)


def norm(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower().replace("&", "and"))
    return re.sub(r"^the ", "", re.sub(r"\s+", " ", s)).strip()


def match(title, fri, W):
    """Best BOM opener within 3 days of the weekend. Score 1 if every word of the
    shorter title is in the longer one ('Demon Slayer...Infinity Castle'), else the
    string similarity, which must be >= 0.85. Anniversary / re-release titles are
    never matched (e.g. 'Cars 20th Anniversary' vs 'Faust 100th Anniversary')."""
    from difflib import SequenceMatcher
    if REISSUE.search(title):
        return None, 0.0
    c = W[((W.fri - fri).abs() <= pd.Timedelta(days=3)) & ~W.release.str.contains(REISSUE)]
    best, score = None, 0.0
    a = norm(title)
    for r in c.itertuples():
        b = norm(r.release)
        ta, tb = set(a.split()), set(b.split())
        short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
        s = 1.0 if (short and short <= long_) else SequenceMatcher(None, a, b).ratio()
        if s > score:
            best, score = r, s
    return (best, score) if score >= 0.85 else (None, score)


PROSE = re.compile(
    r"(?:open(?:s|ing)?\s+(?:to|at|with)\s+(?:around\s+|about\s+|an?\s+)?" + MONEY + r"(?:\+)?"
    r"|" + MONEY + r"(?:\s*[-–]\s*" + MONEY + r")?\s*(\+)?\s*"
    r"(?:opening|weekend|3-day|three-day|debut|start)\b)", re.I)


def prose_projection(title, paragraphs):
    """Saturday-section prose such as 'looking at a $20M opening for ... Ebenezer'.
    Only used when the paragraph names the opener; the money phrase nearest the
    title wins. Returns None if nothing found."""
    words = re.findall(r"[A-Za-z0-9]+", title.split(":")[0] if len(title.split(":")[0]) >= 6 else title)
    if not words:
        return None
    tpat = re.compile(r"\W+".join(map(re.escape, words)), re.I)
    best = None
    for para in paragraphs:
        if "/Wk" in para or re.search(r"\bSun\.?\s*\$", para):   # chart rows / Sunday figures
            continue
        tm = tpat.search(para)
        if not tm:
            continue
        for m in PROSE.finditer(para):
            if m.group(1):                         # 'open to $X'
                lo, hi, plus = to_millions(m.group(1), m.group(2)), np.nan, False
            else:
                lo = to_millions(m.group(3), m.group(4) or m.group(6))
                hi = to_millions(m.group(5), m.group(6)) if m.group(5) else np.nan
                plus = bool(m.group(7))
            dist = abs(m.start() - tm.start())
            if best is None or dist < best[0]:
                best = (dist, {"proj_low": lo, "proj_high": hi, "plus": plus,
                               "projection": lo if np.isnan(hi) else (lo + hi) / 2,
                               "raw_3day": m.group(0).strip(),
                               "chart_line": para[max(0, min(m.start(), tm.start()) - 20):
                                                  max(m.end(), tm.end()) + 20]})
    return best[1] if best else None


def parse():
    cards = []   # rebuilt from the cached listing pages (works on a partial crawl)
    for f in CACHE.glob("v_box_office*.html"):
        cards += listing_cards(f.read_text(errors="replace"))
    L = pd.DataFrame(cards).drop_duplicates("url")
    A = weekend_articles(L)
    W = bom_openers()
    rows, skipped = [], {"not cached": 0, "no Saturday section": 0}
    for r in A.itertuples():
        url = r.url.split("#")[0]
        slug = re.sub(r"[^A-Za-z0-9]+", "_", url.split("deadline.com/")[-1]).strip("_")[:120]
        f = CACHE / f"{slug}_{hashlib.md5(url.encode()).hexdigest()[:8]}.html"
        if not f.exists():
            skipped["not cached"] += 1
            continue
        sat = saturday_section(sections(f.read_text(errors="replace")))
        if sat is None:
            skipped["no Saturday section"] += 1
            continue
        fri = (r.updated_t - pd.Timedelta(days=(int(r.updated_t.dayofweek) - 4) % 7)).normalize()
        for line in sat[1]:
            p = parse_chart_line(line)
            if not p or p["week"] != 1 or re.search(r"\bSun\.?\s*\$", line):   # Sunday figures = not a Saturday projection
                continue
            b, score = match(p["title"], fri, W)
            rows.append({"weekend_fri": fri.date(), "section": sat[0], **p,
                         "bom_title": b.release if b is not None else None,
                         "bom_release_id": b.release_id if b is not None else None,
                         "match_score": round(score, 2),
                         "bom_theaters": b.theaters if b is not None else np.nan,
                         "actual_m": b.weekend_gross / 1e6 if b is not None else np.nan,
                         "long_weekend": bool(b.long_weekend) if b is not None else np.nan,
                         "url": url, "chart_line": line, "method": "chart"})
        # prose fallback: BOM openers of this weekend that the Saturday chart did not list
        got = {x["bom_title"] for x in rows if x["url"] == url}
        for o in W[(W.fri - fri).abs() <= pd.Timedelta(days=3)].itertuples():
            if o.release in got:
                continue
            hit = prose_projection(o.release, sat[2])
            if hit:
                rows.append({"weekend_fri": fri.date(), "section": sat[0], "title": o.release,
                             "distributor": o.distributor, "week": 1, "theaters": np.nan,
                             **hit, "bom_title": o.release, "bom_release_id": o.release_id,
                             "match_score": 1.0,
                             "bom_theaters": o.theaters, "actual_m": o.weekend_gross / 1e6,
                             "long_weekend": bool(o.long_weekend),
                             "url": url, "method": "prose"})
    D = pd.DataFrame(rows).drop_duplicates(["weekend_fri", "title"])
    D["wide"] = D.theaters.fillna(D.bom_theaters) >= 1500
    D["log10_err"] = np.log10(D.actual_m / D.projection)
    # stats use chart lines only: prose attribution can pick another film's number
    # (e.g. 'the former ... $21M-$24M opening' in a paragraph about two films)
    # holiday (long) weekends excluded: Deadline's '3-day' there can be the 4-day
    # (Mission: Impossible - Final Reckoning, Memorial Day 2025: '3-day $77M' = its 4-day)
    D["in_stats"] = (D.wide & D.log10_err.notna() & (D.method == "chart")
                     & (D.long_weekend != True))  # noqa: E712
    D.to_csv(PROCESSED / "deadline_saturday_errors.csv", index=False)
    print(f"articles: {len(A)} weekend articles in listing; skipped {skipped}")
    print(f"methods: {D.method.value_counts().to_dict()}")
    print(f"Saturday Wk-1 rows: {len(D)}; wide (1,500+ theaters): {D.wide.sum()}; "
          f"wide with BOM actual: {(D.wide & D.actual_m.notna()).sum()}")
    print(f"in stats (wide, chart line, BOM actual, not a holiday weekend): {D.in_stats.sum()}; "
          f"excluded: prose {((D.method == 'prose') & D.wide).sum()}, holiday weekend "
          f"{(D.wide & (D.method == 'chart') & (D.long_weekend == True)).sum()}")  # noqa: E712
    E = D[D.in_stats]
    for label, g in [("all wide openers", E), ("projection >= $50M", E[E.projection >= 50])]:
        print(f"  {label:20s} n={len(g):3d}  mean log10(actual/proj) {g.log10_err.mean():+.4f} "
              f"(x{10 ** g.log10_err.mean():.3f})  sd {g.log10_err.std():.4f}  "
              f"[{g.weekend_fri.min()} .. {g.weekend_fri.max()}]")
    cols = ["weekend_fri", "method", "title", "raw_3day", "projection", "bom_title", "match_score",
            "actual_m", "log10_err"]
    print("\n10 worst misses (|log10 error|):")
    print(E.reindex(E.log10_err.abs().sort_values(ascending=False).index)[cols].head(10)
          .round(3).to_string(index=False))
    print("\n10 sample parsed rows (random, seed 1):")
    print(D.sample(min(10, len(D)), random_state=1)[["weekend_fri", "method", "chart_line",
                                                     "projection", "bom_title", "actual_m"]]
          .to_string(index=False, max_colwidth=90))
    return D


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "parse") == "parse":
        parse()
    mode = sys.argv[1] if len(sys.argv) > 1 else "parse"
    if mode == "crawl":
        crawl_listing(refresh="--refresh" in sys.argv,
                      stop_at=sys.argv[2] if len(sys.argv) > 2 and ":" in sys.argv[2] else None)
        print("crawl done", flush=True)
