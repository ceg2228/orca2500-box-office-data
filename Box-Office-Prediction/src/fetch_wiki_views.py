"""Daily English-Wikipedia pageviews around each film's release (buzz signal).

1. Map IMDb id -> English Wikipedia article via Wikidata (property P345).
   Films with no Wikidata match are listed, not guessed.
2. Download daily pageviews (user agent only, all access) for a window of
   DAYS_BEFORE days before to DAYS_AFTER days after the BOM release date.

Inputs : data/processed/bom_releases.csv  (needs imdb_id, release_date_text)
Outputs: data/processed/wiki_articles.csv  (imdb_id, qid, article)
         data/processed/wiki_pageviews.csv (imdb_id, article, date, views)
API docs: https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/
Pageview data begins 2015-07-01; earlier days are simply absent.
"""
import json
import re
from datetime import datetime, timedelta
from urllib.parse import quote

import pandas as pd

from common import PROCESSED, cached_get

SPARQL = "https://query.wikidata.org/sparql"
PV = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
      "en.wikipedia/all-access/user/{article}/daily/{start}/{end}")
DAYS_BEFORE, DAYS_AFTER = 60, 21


def release_date(text):
    """Wide-release date from BOM text like 'Mon Nov 17, 2025 ( Fri Nov 21, 2025 ) - ...'.
    BOM puts the wide date in parentheses when the film opened earlier in limited."""
    if not isinstance(text, str):
        return None
    m = re.search(r"\(\s*\w{3} (\w{3} \d{1,2}, \d{4})\s*\)", text) or \
        re.search(r"\w{3} (\w{3} \d{1,2}, \d{4})", text)
    return datetime.strptime(m.group(1), "%b %d, %Y").date() if m else None


def imdb_to_article(ids):
    rows = []
    for i in range(0, len(ids), 200):
        chunk = " ".join(f'"{x}"' for x in ids[i:i + 200])
        q = f"""SELECT ?imdb ?item ?article WHERE {{
          VALUES ?imdb {{ {chunk} }}
          ?item wdt:P345 ?imdb .
          ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> .
        }}"""
        body = cached_get(SPARQL, "wikidata", params={"query": q, "format": "json"}, sleep=1)
        if body is None:
            continue
        for b in json.loads(body)["results"]["bindings"]:
            rows.append({"imdb_id": b["imdb"]["value"],
                         "qid": b["item"]["value"].rsplit("/", 1)[1],
                         "article": b["article"]["value"].split("/wiki/", 1)[1]})
    return pd.DataFrame(rows).drop_duplicates("imdb_id") if rows else pd.DataFrame(
        columns=["imdb_id", "qid", "article"])


def main():
    rel = pd.read_csv(PROCESSED / "bom_releases.csv")
    rel["release_date"] = rel.release_date_text.map(release_date)
    rel = rel.dropna(subset=["imdb_id", "release_date"]).drop_duplicates("imdb_id")
    arts = imdb_to_article(sorted(rel.imdb_id.unique()))
    arts.to_csv(PROCESSED / "wiki_articles.csv", index=False)
    missing = sorted(set(rel.imdb_id) - set(arts.imdb_id))
    print(f"films: {len(rel)}  with Wikipedia article: {len(arts)}  unmatched: {len(missing)}")

    rel = rel.merge(arts, on="imdb_id")
    out = []
    for i, r in enumerate(rel.itertuples()):
        start = max(r.release_date - timedelta(days=DAYS_BEFORE), datetime(2015, 7, 1).date())
        end = min(r.release_date + timedelta(days=DAYS_AFTER), datetime.now().date() - timedelta(days=1))
        if end < start:
            continue
        # article is already URL-encoded in the Wikidata sitelink
        url = PV.format(article=quote(r.article.replace(" ", "_"), safe="%"),
                        start=start.strftime("%Y%m%d"), end=end.strftime("%Y%m%d"))
        body = cached_get(url, "wiki_pageviews", sleep=1.0,
                          refresh=end >= datetime.now().date() - timedelta(days=3))
        if body:
            for it in json.loads(body).get("items", []):
                out.append({"imdb_id": r.imdb_id, "article": r.article,
                            "date": datetime.strptime(it["timestamp"][:8], "%Y%m%d").date(),
                            "views": it["views"]})
        if i % 200 == 0:
            print(f"  {i}/{len(rel)}", flush=True)
    pd.DataFrame(out).to_csv(PROCESSED / "wiki_pageviews.csv", index=False)
    print(f"pageview rows: {len(out)}")


if __name__ == "__main__":
    main()
