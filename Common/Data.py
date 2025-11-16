# Common/Data.py
from typing import Tuple
import pandas as pd
import numpy as np


# Step 1: Load and clean rating data
def load_movielens(ratings_csv: str = "data/movielens/ratings.csv",
                   movies_csv: str = "processed_movies_with_overview.csv",) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and clean the MovieLens ratings and movies data."""
    ratings = pd.read_csv(ratings_csv)
    movies = pd.read_csv(movies_csv)

    assert {"userId", "movieId", "rating", "timestamp"}.issubset(ratings.columns)
    assert "movieId" in movies.columns

    ratings = ratings.dropna(subset=["userId", "movieId", "rating", "timestamp"]).copy()
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["timestamp"] = ratings["timestamp"].astype(int)
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings = ratings.dropna(subset=["rating"]).copy()
    ratings["rating"] = ratings["rating"].astype(np.float32)

    valid_ids = set(movies["movieId"].unique())
    ratings = ratings[ratings["movieId"].isin(valid_ids)].copy()
    return ratings, movies


# Step 2 - Use last rated movie of each user as test
def train_test_split(ratings: pd.DataFrame, movies: pd.DataFrame,) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings into train/test (last rating per user → test)."""
    ratings = ratings.sort_values(["userId", "timestamp"])
    test_idx = ratings.groupby("userId").tail(1).index
    test = ratings.loc[test_idx].copy()
    train = ratings.drop(test_idx).copy()

    train = (
        train.sort_values(["userId", "movieId", "timestamp"])
        .drop_duplicates(["userId", "movieId"], keep="last")
        .copy()
    )

    test = test[
        test["userId"].isin(train["userId"]) & test["movieId"].isin(train["movieId"])
    ].copy()

    return train, test


def split_movies_train_val(
    movies: pd.DataFrame,
    val_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Randomly split movies into train/val sets for content models.
    Assumes movies already filtered to those with ml_rating_norm.
    """
    n = len(movies)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    n_val = int(n * val_frac)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    movies_train = movies.iloc[train_idx].reset_index(drop=True)
    movies_val   = movies.iloc[val_idx].reset_index(drop=True)
    return movies_train, movies_val

