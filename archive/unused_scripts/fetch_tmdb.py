"""Film metadata from TMDB (themoviedb.org): genres, collection (franchise),
director, top-billed cast, keywords, US certification.

Needs a free TMDB API key: create one at https://www.themoviedb.org/settings/api
and put this line in a file named .env in the project folder (never commit it):
    TMDB_API_KEY=your_key_here
(The v4 "Read Access Token" also works: TMDB_READ_TOKEN=...)

Input : data/processed/bom_releases.csv (imdb_id)
Output: data/processed/tmdb_movies.csv   one row per film
        data/processed/tmdb_credits.csv  director + top 5 cast per film (long)
Attribution required by TMDB terms: "This product uses the TMDB API but is not
endorsed or certified by TMDB."
"""
import json
import os
import sys

import pandas as pd

from common import PROCESSED, ROOT, SESSION, cached_get

API = "https://api.themoviedb.org/3"


def load_key():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    return os.environ.get("TMDB_API_KEY"), os.environ.get("TMDB_READ_TOKEN")


def main():
    key, token = load_key()
    if not key and not token:
        sys.exit("No TMDB key found. See the docstring at the top of src/fetch_tmdb.py.")
    params = {"api_key": key} if key else {}
    if token:
        SESSION.headers["Authorization"] = f"Bearer {token}"

    rel = pd.read_csv(PROCESSED / "bom_releases.csv").dropna(subset=["imdb_id"])
    movies, credits, unmatched = [], [], []
    for i, imdb in enumerate(sorted(rel.imdb_id.unique())):
        # api_key is redacted in data/raw/fetch_log.csv (see common._log)
        body = cached_get(f"{API}/find/{imdb}", "tmdb/find",
                          params={**params, "external_source": "imdb_id"})
        res = json.loads(body).get("movie_results", []) if body else []
        if not res:
            unmatched.append(imdb)
            continue
        tid = res[0]["id"]
        body = cached_get(f"{API}/movie/{tid}", "tmdb/movie", params={
            **params, "append_to_response": "credits,keywords,release_dates"})
        if not body:
            unmatched.append(imdb)
            continue
        m = json.loads(body)
        us_cert = next((d["certification"] for c in m.get("release_dates", {}).get("results", [])
                        if c["iso_3166_1"] == "US" for d in c["release_dates"] if d["certification"]), None)
        movies.append({
            "imdb_id": imdb, "tmdb_id": tid, "title": m.get("title"),
            "release_date_tmdb": m.get("release_date"),
            "genres": "|".join(g["name"] for g in m.get("genres", [])),
            "collection_id": (m.get("belongs_to_collection") or {}).get("id"),
            "collection_name": (m.get("belongs_to_collection") or {}).get("name"),
            "original_language": m.get("original_language"),
            "runtime": m.get("runtime"), "budget_tmdb": m.get("budget") or None,
            "us_certification": us_cert,
            "production_companies": "|".join(c["name"] for c in m.get("production_companies", [])),
            "keywords": "|".join(k["name"] for k in m.get("keywords", {}).get("keywords", [])),
        })
        cr = m.get("credits", {})
        for p in cr.get("crew", []):
            if p.get("job") == "Director":
                credits.append({"imdb_id": imdb, "role": "director", "person_id": p["id"],
                                "name": p["name"], "order": None})
        for p in cr.get("cast", [])[:5]:
            credits.append({"imdb_id": imdb, "role": "cast", "person_id": p["id"],
                            "name": p["name"], "order": p.get("order")})
        if i % 200 == 0:
            print(f"  {i}", flush=True)
    pd.DataFrame(movies).to_csv(PROCESSED / "tmdb_movies.csv", index=False)
    pd.DataFrame(credits).to_csv(PROCESSED / "tmdb_credits.csv", index=False)
    print(f"matched {len(movies)}, unmatched {len(unmatched)}")
    (PROCESSED / "tmdb_unmatched.txt").write_text("\n".join(unmatched))


if __name__ == "__main__":
    main()
