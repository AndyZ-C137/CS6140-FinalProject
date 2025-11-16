# CB/Features.py

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline

class FeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Transform processed_movies_with_overview into a numeric feature matrix
    for content-based similarity / models.

    Genres are one-hot encoded as separate columns (Action, Adventure, ..., Western).

    Text overview is in 'overview_text'.
    """

    GENRE_COLS: Sequence[str] = (
        "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
        "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "Unknown",
        "War", "Western"
    )

    DEFAULT_NUMERIC_COLS: Sequence[str] = (
        "startYear",
        "runtimeMinutes",
        "averageRating",
        "numVotes",
        "rating_count",
    )

    def __init__(
            self,
            # which blocks to include
            include_genres: bool = True,
            include_numeric: bool = True,
            include_overview: bool = True,
            include_directors: bool = True,
            include_actors: bool = True,

            # specific columns
            genre_cols: Optional[List[str]] = None,
            numeric_cols: Optional[List[str]] = None,
            overview_col: str = "overview_text",
            directors_col: str = "directors",
            actors_col: str = "actors",

            # ids to ignore as features
            id_cols: Optional[List[str]] = None,

            # numeric scaling
            standardize_numeric: bool = True,

            # text vectorizer hyperparams (good for later grid search)
            overview_max_features: int = 5000,
            overview_min_df: int = 5,
            overview_ngram_range: tuple = (1, 1),

            # directors / actors vectorizer hyperparams
            directors_max_features: int = 2000,
            directors_min_df: int = 1,
            actors_max_features: int = 5000,
            actors_min_df: int = 1,
    ):
        self.include_genres = include_genres
        self.include_numeric = include_numeric
        self.include_overview = include_overview
        self.include_directors = include_directors
        self.include_actors = include_actors

        self.genre_cols = genre_cols
        self.numeric_cols = numeric_cols
        self.overview_col = overview_col
        self.directors_col = directors_col
        self.actors_col = actors_col

        self.id_cols = id_cols if id_cols is not None else ["movieId", "imdbId", "tmdbId"]
        self.target_like_cols = {"ml_rating_norm", "avg_rating_ml"}

        self.standardize_numeric = standardize_numeric

        self.overview_max_features = overview_max_features
        self.overview_min_df = overview_min_df
        self.overview_ngram_range = overview_ngram_range

        self.directors_max_features = directors_max_features
        self.directors_min_df = directors_min_df
        self.actors_max_features = actors_max_features
        self.actors_min_df = actors_min_df


        self._ct: Optional[ColumnTransformer] = None
        self.feature_names_: Optional[List[str]] = None

    # ---------------- sklearn API ---------------- #

    def fit(self, X: pd.DataFrame, y=None):
        X = X.copy()

        if self.include_overview and self.overview_col in X.columns:
            X[self.overview_col] = X[self.overview_col].fillna("")

        if self.include_directors and self.directors_col in X.columns:
            X[self.directors_col] = X[self.directors_col].fillna("")

        if self.include_actors and self.actors_col in X.columns:
            X[self.actors_col] = X[self.actors_col].fillna("")

        # Infer genre cols if not provided
        if self.genre_cols is None:
            self.genre_cols = [c for c in self.GENRE_COLS if c in X.columns]

        # Infer numeric cols if not provided
        if self.numeric_cols is None:
            # start with a sensible default list, then filter by existence
            candidates = [c for c in self.DEFAULT_NUMERIC_COLS if c in X.columns]

            numeric_all = [
                c for c in X.columns
                if np.issubdtype(X[c].dtype, np.number)
            ]

            exclude = (
                    set(self.id_cols)
                    | set(self.genre_cols)
                    | set(self.target_like_cols)
            )

            extra = [c for c in numeric_all if c not in exclude and c not in candidates]

            self.numeric_cols = list(candidates) + extra

        transformers = []

        # 1) Genres
        if self.include_genres and self.genre_cols:
            transformers.append(
                ("genres", "passthrough", self.genre_cols)
            )

        # 2) Numeric features
        if self.include_numeric and self.numeric_cols:
            if self.standardize_numeric:
                num_transformer = SkPipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ])
            else:
                num_transformer = SimpleImputer(strategy="median")

            transformers.append(
                ("numeric", num_transformer, self.numeric_cols)
            )

        # 3) Overview text (TF–IDF)
        if self.include_overview and self.overview_col in X.columns:
            tfidf = TfidfVectorizer(
                max_features=self.overview_max_features,
                min_df=self.overview_min_df,
                ngram_range=self.overview_ngram_range,
            )
            transformers.append(
                ("overview", tfidf, self.overview_col)
            )

        # 4) Directors (TF–IDF on names)
        if self.include_directors and self.directors_col in X.columns:
            tfidf_directors = TfidfVectorizer(
                max_features=self.directors_max_features,
                min_df=self.directors_min_df,
                # names are short; unigrams are enough
                ngram_range=(1, 1),
            )
            transformers.append(
                ("directors", tfidf_directors, self.directors_col)
            )

        # 5) Actors (TF–IDF on names)
        if self.include_actors and self.actors_col in X.columns:
            tfidf_actors = TfidfVectorizer(
                max_features=self.actors_max_features,
                min_df=self.actors_min_df,
                ngram_range=(1, 1),
            )
            transformers.append(
                ("actors", tfidf_actors, self.actors_col)
            )

        self._ct = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.3,
        )

        self._ct.fit(X)
        self.feature_names_ = self._build_feature_names()
        return self


    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self._ct is None:
            raise RuntimeError("MovieFeatureExtractor must be fit before transform().")

        X = X.copy()

        if getattr(self, "include_overview", False) and self.overview_col in X.columns:
            X[self.overview_col] = X[self.overview_col].fillna("").astype(str)

        if getattr(self, "include_directors", False) and hasattr(self, "directors_col"):
            if self.directors_col in X.columns:
                X[self.directors_col] = X[self.directors_col].fillna("").astype(str)

        if getattr(self, "include_actors", False) and hasattr(self, "actors_col"):
            if self.actors_col in X.columns:
                X[self.actors_col] = X[self.actors_col].fillna("").astype(str)

        feats = self._ct.transform(X)

        if hasattr(feats, "toarray"):  # if sparse
            feats = feats.toarray()

        return feats.astype(np.float32, copy=False)

    def _build_feature_names(self) -> List[str]:
        names: List[str] = []
        if self._ct is None:
            return names

        for name, transformer, cols in self._ct.transformers_:
            if name == "remainder":
                continue

            if transformer == "passthrough":
                if isinstance(cols, str):
                    sub = [cols]
                else:
                    sub = list(cols)
            elif hasattr(transformer, "get_feature_names_out"):
                # TfidfVectorizer, etc.
                sub = list(transformer.get_feature_names_out())
            else:
                if isinstance(cols, str):
                    sub = [cols]
                else:
                    sub = list(cols)

            names.extend([f"{name}__{c}" for c in sub])

        return names
