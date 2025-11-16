import time, pandas as pd, requests
from pathlib import Path

IN = Path("processed_movies.csv")
OUT = Path("processed_movies_with_overview.csv")
CACHE = Path("cache_tmdb_overviews.parquet")

LANG = "en-US"
SLEEP = 0.05

TMDB_TOKEN='eyJhbGciOiJIUzI1NiJ9.eyJhdWQiOiI1NDg4ZmM1ZTgzMTA1NmQzZTc1ZGUyZjc4MTExMzFiMiIsIm5iZiI6MTc2MjA1NTUzNS42OTkwMDAxLCJzdWIiOiI2OTA2ZDU2ZmZmNzdkZTJmZTcwODEzODAiLCJzY29wZXMiOlsiYXBpX3JlYWQiXSwidmVyc2lvbiI6MX0.usqt0txzAy0Nf_MbpG3W0X6sZ26WxYONpmBmHFrrnCg'

headers = {"Authorization": f"Bearer {TMDB_TOKEN}", "Accept": "application/json"}

def get_overview(tmdb_id: int, lang=LANG):
    url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"  # <-- fixed
    try:
        r = requests.get(url, headers=headers, params={"language": lang}, timeout=20)
        if r.status_code == 200:
            j = r.json()
            return {
                "tmdbId": int(tmdb_id),
                "tmdb_title": j.get("title"),
                "tmdb_release_date": j.get("release_date"),
                "overview": (j.get("overview") or "").strip(),
                "lang": lang,
                "status": "OK",
            }
        return {"tmdbId": int(tmdb_id), "overview": "", "lang": lang, "status": f"HTTP_{r.status_code}"}
    except requests.RequestException as e:
        return {"tmdbId": int(tmdb_id), "overview": "", "lang": lang, "status": f"EXC:{e}"}

def main():
    if not TMDB_TOKEN.startswith("eyJ"):
        raise SystemExit("TMDB_TOKEN not set (v4). Export TMDB_TOKEN or paste it above.")

    df = pd.read_csv(IN)
    if "tmdbId" not in df.columns:
        raise SystemExit("No tmdbId in input. Make sure preprocess.py keeps tmdbId.")

    # normalize tmdbId dtype to avoid 123.0 vs 123 mismatches
    df["tmdbId"] = pd.to_numeric(df["tmdbId"], errors="coerce").astype("Int64")
    tmdb_ids = [int(x) for x in df["tmdbId"].dropna().unique().tolist()]
    print(f"[info] rows={len(df)} | tmdbId non-null={len(tmdb_ids)}")

    # If you previously hit the wrong endpoint, wipe the bad cache once:
    # if CACHE.exists(): CACHE.unlink()

    cache = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame(
        columns=["tmdbId","tmdb_title","tmdb_release_date","overview","lang","status"]
    )
    if "tmdbId" in cache.columns:
        cache["tmdbId"] = pd.to_numeric(cache["tmdbId"], errors="coerce").astype("Int64")
    else:
        cache["tmdbId"] = pd.Series([], dtype="Int64")

    # Only trust OK rows; refetch anything else
    done_ok = set(cache.loc[cache["status"] == "OK", "tmdbId"].dropna().astype("Int64").tolist())
    todo = [i for i in tmdb_ids if i not in done_ok]
    print(f"[info] from cache OK={len(done_ok)} | to fetch now={len(todo)}")

    rows = []
    for k, tid in enumerate(todo, 1):
        rows.append(get_overview(tid))
        if k % 50 == 0:
            chunk = pd.DataFrame(rows)
            chunk["tmdbId"] = pd.to_numeric(chunk["tmdbId"], errors="coerce").astype("Int64")
            cache = pd.concat([cache, chunk], ignore_index=True)
            cache.drop_duplicates(subset=["tmdbId"], keep="last", inplace=True)
            cache.to_parquet(CACHE, index=False)
            rows.clear()
            print(f"[info] fetched {k}/{len(todo)}")
        time.sleep(SLEEP)
    if rows:
        chunk = pd.DataFrame(rows)
        chunk["tmdbId"] = pd.to_numeric(chunk["tmdbId"], errors="coerce").astype("Int64")
        cache = pd.concat([cache, chunk], ignore_index=True)
        cache.drop_duplicates(subset=["tmdbId"], keep="last", inplace=True)
        cache.to_parquet(CACHE, index=False)

    out = df.merge(cache[["tmdbId","overview","status"]], on="tmdbId", how="left")
    out["overview_text"] = out["overview"].fillna("")
    out["overview_source"] = out["status"].apply(lambda s: "tmdb" if s == "OK" else ("none" if pd.isna(s) else s))

    out.to_csv(OUT, index=False)
    print(f"[done] Saved → {OUT.resolve()}")
    print(out[["movieId","title","tmdbId","overview_source"]].head())

if __name__ == "__main__":
    main()
