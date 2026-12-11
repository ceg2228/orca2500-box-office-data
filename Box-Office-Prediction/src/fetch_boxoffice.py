"""Scrape domestic weekend box office from Box Office Mojo (boxofficemojo.com).

Step 1: every weekend chart 2015..current year  -> bom_weekends.csv
        (one row per film per weekend: gross, theaters, weeks in release, ...)
Step 2: release page of every film that ever played in >= MIN_THEATERS
        -> bom_releases.csv (distributor, budget, MPA, runtime, genres,
           release date, widest release, IMDb id)

Values are copied from the HTML tables as shown; '-' becomes blank (NaN).
Raw HTML is cached under data/raw/bom/ so the numbers can be re-checked.
The most recent weekend charts are re-downloaded (refresh) because BOM
replaces Sunday estimates with Monday actuals ('Estimated' column).

Usage: python src/fetch_boxoffice.py [--start 2015] [--end 2026]
"""
import argparse
import re
from datetime import datetime, timezone

import pandas as pd
from bs4 import BeautifulSoup

from common import PROCESSED, cached_get

BOM = "https://www.boxofficemojo.com"
MIN_THEATERS = 600


def money(x):
    x = x.strip()
    if x in ("", "-", "–"):
        return None
    return float(re.sub(r"[^\d.]", "", x)) if re.search(r"\d", x) else None


def integer(x):
    x = x.strip().replace(",", "")
    return int(x) if x.isdigit() else None


def soup(path, subdir, refresh=False):
    html = cached_get(BOM + path, subdir, ext="html", refresh=refresh, sleep=0.8)
    return BeautifulSoup(html, "lxml") if html else None


def year_weekends(year, refresh):
    s = soup(f"/weekend/by-year/{year}/", "bom/years", refresh=refresh)
    out = []
    if not s:
        return out
    for tr in s.find("table").find_all("tr")[1:]:
        tds = tr.find_all("td")
        a = tr.find("a", href=re.compile(r"^/weekend/\d{4}W\d+"))
        if not a or not tds:
            continue
        cells = [c.get_text(strip=True) for c in tds]
        path = a["href"].split("?")[0]
        occ = re.search(r"/occasion/([^/]+)/", path)
        # Holiday rows (e.g. 4-/5-day Thanksgiving) link to an 'occasion' page
        out.append({"year": year, "week_code": re.search(r"\d{4}W\d+", path).group(0),
                    "occasion": occ.group(1) if occ else None, "page": path,
                    "dates": cells[0], "long_weekend": cells[-1] == "true"})
    return out


def weekend_rows(wk, refresh):
    s = soup(wk["page"], "bom/weekends", refresh=refresh)
    if not s:
        return []
    table = s.find("table")
    if table is None:  # e.g. a weekend that has not happened yet
        print(f"  no table on {wk['page']} (skipped)")
        return []
    head = [c.get_text(strip=True) for c in table.find("tr").find_all("th")]
    rows = []
    for tr in table.find_all("tr")[1:]:
        tds = tr.find_all("td")
        if len(tds) != len(head):
            continue
        c = dict(zip(head, [td.get_text(strip=True) for td in tds]))
        rel = tr.find("a", href=re.compile(r"^/release/rl\d+"))
        rows.append({
            **wk,
            "rank": integer(c["Rank"]),
            "release": c["Release"],
            "release_id": re.search(r"rl\d+", rel["href"]).group(0) if rel else None,
            "weekend_gross": money(c["Gross"]),
            "theaters": integer(c["Theaters"]),
            "avg_per_theater": money(c["Average"]),
            "total_gross_to_date": money(c["Total Gross"]),
            "weeks_in_release": integer(c["Weeks"]),
            "distributor": c["Distributor"],
            "new_this_week": c.get("New This Week") == "true",
            "estimated": c.get("Estimated") == "true",
        })
    return rows


def release_info(rid):
    s = soup(f"/release/{rid}/", "bom/releases")
    if not s:
        return {"release_id": rid}
    info = {"release_id": rid, "title": s.find("h1").get_text(strip=True)}
    for d in s.select("div.mojo-summary-values > div"):
        spans = d.find_all("span", recursive=False)
        if len(spans) < 2:
            continue
        k = spans[0].get_text(" ", strip=True)
        v = spans[1].get_text(" ", strip=True)
        if k == "Distributor":
            info["distributor"] = v.replace("See full company information", "").strip()
        elif k == "Opening":
            info["opening_gross"] = money(v.split()[0])
            m = re.search(r"([\d,]+)\s*theaters", d.get_text(" ", strip=True))
            info["opening_theaters"] = integer(m.group(1)) if m else None
        elif k == "Budget":
            info["budget"] = money(v)
        elif k.startswith("Release Date"):
            info["release_date_text"] = re.sub(r"\s+", " ", v)
            info["release_scope"] = re.search(r"\((\w+)\)", k).group(1) if "(" in k else None
        elif k == "MPA":
            info["mpa"] = v
        elif k == "Running Time":
            h = re.search(r"(\d+)\s*hr", v)
            m = re.search(r"(\d+)\s*min", v)
            info["runtime_min"] = (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0) if (h or m) else None
        elif k == "Genres":
            info["genres"] = "|".join(g.strip() for g in re.split(r"\s*·\s*", v) if g.strip())
        elif k == "Widest Release":
            info["widest_release"] = integer(v.split()[0])
    # The film's own IMDb link is the "Title Summary" link (ref_=bo_rl_ti) and the
    # IMDbPro buttons. The first /title/ link on sequel pages points to the
    # PREVIOUS film in the franchise (ref_=bo_rl_rl), so it must not be used.
    tt = s.find("a", href=re.compile(r"/title/tt\d+/\?ref_=bo_rl_ti")) or \
        s.find("a", href=re.compile(r"pro\.imdb\.com/title/tt\d+"))
    info["imdb_id"] = re.search(r"tt\d+", tt["href"]).group(0) if tt else None
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2015)
    ap.add_argument("--end", type=int, default=datetime.now().year)
    a = ap.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    this_year = datetime.now().year

    weekends = []
    for y in range(a.start, a.end + 1):
        weekends += year_weekends(y, refresh=(y == this_year))
    print(f"weekends listed: {len(weekends)}")

    rows = []
    codes = sorted({w["week_code"] for w in weekends}, key=lambda c: (int(c[:4]), int(c[5:])))
    recent = set(codes[-6:])
    for i, wk in enumerate(weekends):
        rows += weekend_rows(wk, refresh=wk["week_code"] in recent)
        if i % 50 == 0:
            print(f"  weekend {i}/{len(weekends)} {wk['week_code']}", flush=True)
    wdf = pd.DataFrame(rows)
    wdf["fetched_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    wdf.to_csv(PROCESSED / "bom_weekends.csv", index=False)
    print(f"weekend rows: {len(wdf)}  estimated rows: {wdf.estimated.sum()}")

    wide = sorted(wdf.loc[wdf.theaters >= MIN_THEATERS, "release_id"].dropna().unique())
    print(f"release pages to fetch (ever >= {MIN_THEATERS} theaters): {len(wide)}")
    rel = []
    for i, rid in enumerate(wide):
        rel.append(release_info(rid))
        if i % 100 == 0:
            print(f"  release {i}/{len(wide)}", flush=True)
    pd.DataFrame(rel).to_csv(PROCESSED / "bom_releases.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()


def daily_rows(rid):
    """Daily domestic grosses from a (cached) release page.
    Calendar date = first date in the release-date text + (Day - 1), where Day
    is BOM's 'days in release' counter."""
    from io import StringIO
    s = soup(f"/release/{rid}/", "bom/releases")
    if not s or not s.find("table"):
        return []
    t = pd.read_html(StringIO(str(s.find("table"))))[0]
    # BOM renamed "Day" to "Day #" and dropped the "Estimated" column on
    # Dec 11, 2026; accept both layouts (the numbers are identical).
    t = t.rename(columns={"Day #": "Day"})
    if "Day" not in t or "Daily" not in t:
        return []
    has_est = "Estimated" in t
    rd = s.select("div.mojo-summary-values > div")
    txt = next((d.get_text(" ", strip=True) for d in rd if d.get_text().strip().startswith("Release Date")), "")
    m = re.search(r"(\w{3} \d{1,2}, \d{4})", txt)
    if not m:   # new BOM layout (Dec 2026) has no summary boxes: read the page text
        m = re.search(r"Release Date\s+\w{3}\s+(\w{3} \d{1,2}, \d{4})", s.get_text(" ", strip=True))
    if not m:
        return []
    start = datetime.strptime(m.group(1), "%b %d, %Y")
    out = []
    for r in t.itertuples():
        day = integer(str(r.Day))
        if day is None:
            continue
        out.append({"release_id": rid, "date": (start + pd.Timedelta(days=day - 1)).date(),
                    "dow": str(r.Date)[:3], "day_in_release": day, "daily_gross": money(str(r.Daily)),
                    "theaters": integer(str(r.Theaters)),
                    # None = the page no longer says whether the day is an estimate
                    "estimated": (str(r.Estimated) == "True") if has_est else None})
    return out


def build_daily():
    rel = pd.read_csv(PROCESSED / "bom_releases.csv")
    rows = [x for rid in rel.release_id for x in daily_rows(rid)]
    d = pd.DataFrame(rows)
    d.to_csv(PROCESSED / "bom_daily.csv", index=False)
    return d
