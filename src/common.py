"""Shared helpers: polite HTTP with on-disk caching of raw responses.

Raw responses are written exactly as received to data/raw/ and never edited.
Every fetch is appended to data/raw/fetch_log.csv (url, time, status, file).
"""
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TEAM = RAW / "team"          # team-supplied input files (tmdb_movies.csv, box_office_mojo_clean.csv, movies_merged.csv)
LOG = RAW / "fetch_log.csv"

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (student data-science course project)",
    "Accept-Encoding": "gzip",
})


def _log(url, status, path):
    import re
    url = re.sub(r"(api_key=)[^&]+", r"\1REDACTED", url)  # never log secrets
    new = not LOG.exists()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["fetched_utc", "status", "url", "file"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    status, url, str(path.relative_to(ROOT)) if path else ""])


def cached_get(url, subdir, params=None, ext="json", refresh=False, sleep=0.25):
    """GET url, saving the raw body under data/raw/<subdir>/. Returns body text.

    Cached files are reused unless refresh=True (use refresh for live markets).
    Returns None on a non-200 response (logged, nothing saved).
    """
    req = requests.Request("GET", url, params=params).prepare()
    full = req.url
    key = hashlib.sha1(full.encode()).hexdigest()[:16]
    out = RAW / subdir / f"{key}.{ext}"
    if out.exists() and not refresh:
        return out.read_text()
    r = None
    for attempt in range(6):
        try:
            r = SESSION.get(full, timeout=60)
        except requests.exceptions.RequestException:
            time.sleep(2 ** attempt * 2)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            ra = r.headers.get("Retry-After", "")
            time.sleep(int(ra) if ra.isdigit() else 2 ** attempt * 5)
            continue
        break
    time.sleep(sleep)
    if r is None or r.status_code != 200:
        _log(full, r.status_code if r is not None else "network_error", None)
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(r.text)
    _log(full, r.status_code, out)
    return r.text


def get_json(url, subdir, params=None, refresh=False):
    body = cached_get(url, subdir, params=params, refresh=refresh)
    return json.loads(body) if body is not None else None
