import pandas as pd
from pathlib import Path

pd.set_option('display.width', 140)
pd.set_option('display.max_columns', 200)

DATA_ML = Path('data/movielens')
DATA_IMDB = Path('data/imdb')
OUT_CSV = Path('processed_movies.csv')

TOP_N_ACTORS = 5

def build_tconst(imdb_id):
    """Return 'tt#######' or <NA> if imdb_id is missing."""
    if pd.isna(imdb_id):
        return pd.NA
    try:
        return f'tt{int(imdb_id):07d}'
    except Exception:
        return pd.NA

def main():
    # -----------------------------
    # A) Load MovieLens core tables
    # -----------------------------
    ml_movies  = pd.read_csv(DATA_ML / 'movies.csv')   # movieId,title,genres
    ml_links = pd.read_csv(   # movieId,imdbId,tmdbId
        DATA_ML / 'links.csv',
        dtype={'movieId': 'Int64', 'imdbId': 'Int64', 'tmdbId': 'Int64'}
    )
    ml_ratings = pd.read_csv(DATA_ML / 'ratings.csv')  # userId,movieId,rating,timestamp

    print(f'A0. MovieLens movies: {ml_movies['movieId'].nunique():,}')
    print(f'A1. MovieLens links:  {ml_links['movieId'].nunique():,}')

    ml_links['imdbId'] = ml_links['imdbId'].astype('Int64')
    ml_links['tconst'] = ml_links['imdbId'].apply(build_tconst)

    # -------------------------------------------------
    # B) Load IMDb tables
    # -------------------------------------------------
    imdb_basics = pd.read_csv(
        DATA_IMDB / 'title.basics.tsv',
        sep='\t', na_values='\\N',
        dtype={'tconst':'string','titleType':'string','primaryTitle':'string',
               'startYear':'string','runtimeMinutes':'string','genres':'string'}
    )
    imdb_ratings = pd.read_csv(
        DATA_IMDB / 'title.ratings.tsv',
        sep='\t', na_values='\\N',
        dtype={'tconst':'string'}
    )
    imdb_crew = pd.read_csv(
        DATA_IMDB / 'title.crew.tsv',
        sep='\t', na_values='\\N',
        dtype={'tconst':'string','directors':'string','writers':'string'}
    )
    imdb_names = pd.read_csv(
        DATA_IMDB / 'name.basics.tsv',
        sep='\t', na_values='\\N',
        dtype={'nconst':'string','primaryName':'string'}
    )[['nconst','primaryName']]

    # principals (actors)
    imdb_principals = pd.read_csv(
        DATA_IMDB / 'title.principals.tsv',
        sep='\t', na_values='\\N',
        dtype={'tconst':'string','nconst':'string','category':'string','ordering':'Int64'}
    )

    print(f'B0. IMDb basics rows:      {len(imdb_basics):,}')
    print(f'B1. IMDb ratings rows:     {len(imdb_ratings):,}')
    print(f'B2. IMDb crew rows:        {len(imdb_crew):,}')
    print(f'B3. IMDb names rows:       {len(imdb_names):,}')
    print(f'B4. IMDb principals rows:  {len(imdb_principals):,}')

    # Filter basics to movies (LEFT-merge later keeps all ML titles)
    basics_movies = imdb_basics[imdb_basics['titleType'] == 'movie'].copy()
    basics_movies['runtimeMinutes'] = pd.to_numeric(basics_movies['runtimeMinutes'], errors='coerce')
    basics_movies = basics_movies[['tconst','primaryTitle','startYear','runtimeMinutes','genres']]

    # --------------------------------------------------------
    # C) Start from MovieLens; LEFT-join everything
    # --------------------------------------------------------
    base = ml_movies.merge(ml_links[['movieId','imdbId','tmdbId','tconst']], on='movieId', how='left')
    print(f'C0. After links (LEFT): unique movieId = {base['movieId'].nunique():,} '
          f'| missing tconst: {base['tconst'].isna().sum():,}')

    df = base.merge(basics_movies, on='tconst', how='left', suffixes=('', '_imdb'))
    print(f'C1. After basics (LEFT): unique movieId = {df['movieId'].nunique():,} '
          f'| basics unmatched: {df['primaryTitle'].isna().sum():,}')

    # -----------------------------
    # D) Genres clean + one-hot
    # -----------------------------
    df['genres_ml'] = df['genres']
    df['genres_imdb'] = df['genres_imdb'] if 'genres_imdb' in df.columns else pd.Series([pd.NA]*len(df))
    df['genres'] = df['genres_ml'].fillna(df['genres_imdb'])
    df['genres'] = df['genres'].replace('(no genres listed)', 'Unknown')
    df['genres'] = df['genres'].fillna('Unknown')
    df['genres'] = df['genres'].str.replace('|', ',', regex=False)

    def _clean_genres(s):
        toks = [t.strip() for t in str(s).split(',') if t.strip()]
        return ','.join(sorted(set(toks))) if toks else 'Unknown'

    df['genres'] = df['genres'].apply(_clean_genres)

    genres_ohe = df['genres'].str.get_dummies(sep=',')
    print(f'D0. One-hot genres columns: {list(genres_ohe.columns)}')
    df = pd.concat([df, genres_ohe], axis=1)

    # runtime fill
    if 'runtimeMinutes' in df.columns:
        med_runtime = df['runtimeMinutes'].median(skipna=True)
        df['runtimeMinutes'] = df['runtimeMinutes'].fillna(med_runtime)

    # ---------------------------------------------------
    # E) IMDb ratings (LEFT) + MovieLens rating summary
    # ---------------------------------------------------
    df = df.merge(imdb_ratings, on='tconst', how='left')  # averageRating, numVotes

    ml_summary = (ml_ratings.groupby('movieId')
                  .agg(avg_rating_ml=('rating','mean'),
                       rating_count=('rating','count'))
                  .reset_index())
    df = df.merge(ml_summary, on='movieId', how='left')

    # ---------------------------------------
    # F) Directors: explode → map → aggregate
    # ---------------------------------------
    crew_dir = imdb_crew[['tconst','directors']].copy()
    crew_dir['directors'] = crew_dir['directors'].fillna('')
    crew_dir = (crew_dir
                .assign(nconst_list=crew_dir['directors'].str.split(','))
                .explode('nconst_list')
                .rename(columns={'nconst_list':'nconst'})
                .drop(columns=['directors']))
    crew_dir = crew_dir.merge(imdb_names, on='nconst', how='left')

    directors_names = (crew_dir.groupby('tconst', as_index=False)
                       .agg(directors=('primaryName',
                                       lambda s: ', '.join(sorted(x for x in s.dropna().unique())))))
    df = df.merge(directors_names, on='tconst', how='left')
    df['directors'] = df['directors'].fillna('Unknown')

    # ------------------------------------------------
    # G) Actors (from title.principals): top-N billed
    # ------------------------------------------------
    principals = imdb_principals[
        imdb_principals['category'].isin(['actor','actress'])
    ][['tconst','nconst','ordering']].copy()

    # Keep top-N per title by ordering (lower is higher billing)
    principals = principals.sort_values(['tconst','ordering']).groupby('tconst').head(TOP_N_ACTORS)

    # Map nconst → primaryName
    principals = principals.merge(imdb_names, on='nconst', how='left')

    # Aggregate names back to a single string per tconst
    actors_names = (principals.groupby('tconst', as_index=False)
                    .agg(actors=('primaryName',
                                 lambda s: ', '.join([x for x in s.dropna().tolist()]))))

    df = df.merge(actors_names, on='tconst', how='left')
    df['actors'] = df['actors'].fillna('')

    # --------------------------------
    # H) Final tidy columns & checks
    # --------------------------------
    out_cols = [
        'movieId', 'title', 'primaryTitle', 'startYear',
        'runtimeMinutes', 'genres',
        'imdbId', 'tconst', 'tmdbId',
        'averageRating', 'numVotes',
        'avg_rating_ml', 'rating_count',
        'directors', 'actors',
    ]
    genre_cols = [c for c in df.columns
                  if (c not in out_cols) and (c not in ml_movies.columns)
                  and (c not in ['genres','genres_ml','genres_imdb']) and (df[c].dtype in ('int64','uint8','bool'))]
    out_cols += genre_cols
    df['startYear'] = pd.to_numeric(df['startYear'], errors='coerce').astype('Int64')

    df_out = df[out_cols].drop_duplicates().reset_index(drop=True)

    print('\nH0. Missing values summary:')
    print(df_out.isna().sum().sort_values(ascending=False).head(20))
    print(f'H1. Final shape: {df_out.shape[0]:,} rows, {df_out.shape[1]:,} cols')
    print(df_out.head(5))

    # ----------------
    # I) Save
    # ----------------
    df_out.to_csv(OUT_CSV, index=False)
    print(f'\nSaved → {OUT_CSV.resolve()}')

if __name__ == '__main__':
    main()