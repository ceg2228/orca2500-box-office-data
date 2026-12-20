"""Fetch The Numbers' domestic box-office data for the Dec 18 openers.

Calls ONLY  GET https://api.the-numbers.com/movie/<path>/domestic  for the
paths in PATHS, with header  Authorization: Bearer <THE_NUMBERS_API_KEY>.
The key is read from the repo's .env file (git-ignored); it is never printed,
logged, or saved.

Each raw response is saved exactly as received to
bets/dec18/thenumbers/<path>_domestic_<UTC stamp>.json, and the
X-Credits-Remaining response header is printed after each call.

Usage : python src/fetch_thenumbers.py            (calls the API: 1 call per film)
        python src/fetch_thenumbers.py --offline  (no API calls: re-reads the newest
                                                   saved JSON for each film)
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bets" / "dec18" / "thenumbers"
BASE = "https://api.the-numbers.com/movie/{path}/domestic"
PATHS = {
    "Avengers: Doomsday": "Avengers-Doomsday-(2026)",
    "Dune: Part Three": "Dune-Part-Three-(2026)",
}
DAYS = ["2026-12-17", "2026-12-18", "2026-12-19", "2026-12-20"]   # Thu previews .. Sun
# Box Office Mojo Friday Dec 18 figures, entered by hand (read off BOM on Dec 19, 2026)
BOM_FRIDAY = {"Avengers: Doomsday": 180e6, "Dune: Part Three": 40e6}


def api_key():
    """Read THE_NUMBERS_API_KEY from ROOT/.env (simple KEY=value lines)."""
    env = ROOT / ".env"
    if not env.exists():
        sys.exit(f"missing {env}: add a line THE_NUMBERS_API_KEY=<your key>")
    for line in env.read_text().splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == "THE_NUMBERS_API_KEY":
            value = value.strip().strip('"').strip("'")
            if value:
                return value
    sys.exit("THE_NUMBERS_API_KEY not found (or empty) in .env")


def fetch(path, key, stamp):
    url = BASE.format(path=path)
    r = requests.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=30)
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if r.status_code == 200 else f"_HTTP{r.status_code}"
    f = OUT / f"{path}_domestic_{stamp}{suffix}.json"
    f.write_bytes(r.content)                      # raw, exactly as received
    print(f"GET {url} -> HTTP {r.status_code}, saved {f.relative_to(ROOT)}")
    print(f"  X-Credits-Remaining: {r.headers.get('X-Credits-Remaining', '(header not present)')}")
    return f if r.status_code == 200 else None


def newest_saved(path):
    files = sorted(OUT.glob(f"{path}_domestic_*Z.json"))
    return files[-1] if files else None


def main():
    offline = "--offline" in sys.argv
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%MZ")
    key = None if offline else api_key()
    files = {}
    for title, path in PATHS.items():
        files[title] = newest_saved(path) if offline else fetch(path, key, stamp)
    rows = []
    for title, f in files.items():
        if f is None:
            print(f"{title}: no usable response")
            continue
        entries = {(e["chart_date"], e["chart_type"]): e
                   for e in json.loads(f.read_text())["data"]["chart_entries"]}
        for day in DAYS:
            hits = [e for (d, _), e in entries.items() if d == day] or [None]
            for e in hits:
                rows.append({
                    "film": title, "date": day,
                    "chart_type": e["chart_type"] if e else "(not posted)",
                    "tn_revenue": e["revenue"] if e else None,
                    "tn_total": e["total_revenue"] if e else None,
                    "tn_theaters": e["theater_count"] if e else None,
                    "tn_estimated": e["revenue_estimated"] if e else None,
                    "bom_revenue": BOM_FRIDAY[title] if day == "2026-12-18" else None,
                    "source_file": f.name,
                })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "thenumbers_dec17_20.csv", index=False)

    def m(x):
        return "" if pd.isna(x) else f"${x / 1e6:,.1f}M"
    show = table.assign(
        date=pd.to_datetime(table["date"]).dt.strftime("%a %b %d"),
        tn_revenue=table["tn_revenue"].map(m), tn_total=table["tn_total"].map(m),
        bom_revenue=table["bom_revenue"].map(m),
        tn_theaters=table["tn_theaters"].map(lambda x: "" if pd.isna(x) else f"{int(x):,}"),
        tn_estimated=table["tn_estimated"].map(lambda x: "" if pd.isna(x) else str(bool(x))),
    ).drop(columns="source_file")
    print("\nThe Numbers (tn_) vs Box Office Mojo Friday (bom_, entered by hand from BOM):")
    print(show.to_string(index=False))
    print(f"\nsaved {(OUT / 'thenumbers_dec17_20.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
