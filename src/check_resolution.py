"""Cross-check: does Box Office Mojo's weekend gross fall inside the bracket
that Polymarket actually resolved YES?

This validates our target variable. Most Polymarket markets resolve on The
Numbers (which blocks automated download), so small BOM-vs-Numbers gaps can
put a film near a bracket edge into the neighbouring bracket; those are listed,
never 'fixed'.

Inputs : pm_events.csv, pm_markets.csv, bom_weekends.csv
Outputs: data/processed/pm_bom_matched.csv   one row per resolved weekend event
         data/processed/pm_bom_mismatches.csv  rows where the check fails
"""
import re
from datetime import date, datetime, timedelta

import pandas as pd

from common import PROCESSED

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def norm(t):
    t = str(t).lower().replace("&", "and")
    t = re.sub(r"\(\d{4}\)", "", t)
    return re.sub(r"[^a-z0-9]+", "", t)


def bom_end_date(year, dates):
    """'Nov 21-23' -> 2025-11-23 ; 'Dec 31-Jan 2' -> next year Jan 2."""
    m = re.match(r"(\w{3}) (\d+)-(?:(\w{3}) )?(\d+)", dates)
    if not m:
        return None
    m1, _, m2, d2 = m.groups()
    mon2 = MONTHS[m2] if m2 else MONTHS[m1]
    y = year + 1 if mon2 < MONTHS[m1] else year
    return date(y, mon2, int(d2))


def bom_n_days(year, dates):
    """Length of a BOM weekend row, e.g. 'Apr 3-6Easter wknd' -> 4."""
    m = re.match(r"(\w{3}) (\d+)-", dates)
    end = bom_end_date(year, dates)
    if not m or end is None:
        return None
    start = date(year, MONTHS[m.group(1)], int(m.group(2)))
    return (end - start).days + 1


def event_end_date(row):
    """Last day of the weekend from the rules text, e.g. '(November 20 - 22)'."""
    d = row.description if isinstance(row.description, str) else ""
    m = re.search(r"\((\w+) (\d+)\s*-\s*(?:(\w+) )?(\d+)\)", d)
    ref = row.end_date if isinstance(row.end_date, str) else row.created
    if not isinstance(ref, str):
        return None
    y = int(ref[:4])
    if m:
        try:
            mon = m.group(3) or m.group(1)
            dt = datetime.strptime(f"{mon[:3]} {m.group(4)} {y}", "%b %d %Y").date()
            if dt > datetime.fromisoformat(ref[:10]).date() + timedelta(days=7):
                dt = dt.replace(year=y - 1)
            return dt
        except ValueError:
            pass
    return None


def main():
    ev = pd.read_csv(PROCESSED / "pm_events.csv")
    mk = pd.read_csv(PROCESSED / "pm_markets.csv")
    bom = pd.read_csv(PROCESSED / "bom_weekends.csv")
    bom["end"] = [bom_end_date(y, d) for y, d in zip(bom.year, bom.dates)]
    bom["key"] = bom.release.map(norm)
    bom["n_days"] = [bom_n_days(y, d) for y, d in zip(bom.year, bom.dates)]

    ev = ev[ev.closed & ev.weekend_kind.notna() & (ev.weekend_kind != "other_weekend")].copy()
    out = []
    for r in ev.itertuples():
        n = 1 if r.weekend_kind == "opening" else int(r.weekend_kind.split("_")[1])
        end = event_end_date(r)
        days = r.weekend_days if r.weekend_days == r.weekend_days else 3
        cand = bom[(bom.key == norm(r.film)) & (bom.weeks_in_release == n)]
        # Same weekend length (3/4/5 days). Wed-Sun 5-day openings are not on
        # BOM weekend charts at all (they need daily figures) -> no match.
        cand = cand[cand.n_days == days]
        if end is not None:
            cand = cand[cand.end.map(lambda e: e is not None and abs((e - end).days) <= (2 if days == 3 else 0))]
        wins = mk[(mk.event_id == r.event_id) & (mk.resolved_yes == 1)]
        row = {"event_id": r.event_id, "film": r.film, "weekend_kind": r.weekend_kind,
               "weekend_days": days, "rules_end_date": end, "pm_url": r.url,
               "pm_resolution_source": r.primary_resolution_source,
               "pm_winning_bracket": wins.bracket.iloc[0] if len(wins) == 1 else None,
               "win_low_m": wins.low_m.iloc[0] if len(wins) == 1 else None,
               "win_high_m": wins.high_m.iloc[0] if len(wins) == 1 else None,
               "n_bom_candidates": len(cand)}
        if len(cand) == 1:
            c = cand.iloc[0]
            row.update(bom_release_id=c.release_id, bom_page=c.page, bom_dates=c.dates,
                       bom_weekend_gross=c.weekend_gross, bom_estimated=c.estimated)
            g = c.weekend_gross / 1e6
            lo, hi = row["win_low_m"], row["win_high_m"]
            if row["pm_winning_bracket"] is None:
                row["status"] = "no_single_winner_on_pm"
            elif lo != lo and hi != hi:
                row["status"] = "bracket_label_unparsed"
            else:
                ok = (lo != lo or lo is None or g >= lo) and (hi != hi or hi is None or g < hi)
                row["status"] = "agree" if ok else "DISAGREE"
        else:
            row["status"] = ("needs_daily_data" if len(cand) == 0 and days > 3 else
                             "no_bom_match" if len(cand) == 0 else "ambiguous_bom_match")
        out.append(row)

    df = pd.DataFrame(out)
    df.to_csv(PROCESSED / "pm_bom_matched.csv", index=False)
    df[df.status != "agree"].to_csv(PROCESSED / "pm_bom_mismatches.csv", index=False)
    print(df.status.value_counts().to_string())


if __name__ == "__main__":
    main()
