# CB/recommender.py

from __future__ import annotations

from typing import Optional, List, Dict, Union

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .Features import FeatureExtractor


class ContentBasedRecommender:
    """
    Content-based recommender using movie metadata features.

    Workflow:
      1. call fit(movies_df)
      2. call similar_movies(movie_id, k) to get similar items
    """

    def __init__(
        self,
        feature_extractor: Optional[FeatureExtractor] = None,
    ):
        # Allow passing a custom extractor; otherwise use defaults
        self.feature_extractor = feature_extractor or FeatureExtractor()

        # Fitted state
        self._movies_df: Optional[pd.DataFrame] = None
        self._X: Optional[np.ndarray] = None          # feature matrix
        self._movieid_to_idx: Dict[int, int] = {}
        self._idx_to_movieid: List[int] = []

    # ---------------------------------------------------- #
    # API
    # ---------------------------------------------------- #

    def fit(self, movies: pd.DataFrame) -> "ContentBasedRecommender":
        """
        Fit the recommender on a processed movies DataFrame.

        Expected columns include at least:
          - 'movieId'
          - the feature columns required by FeatureExtractor
        """
        if "movieId" not in movies.columns:
            raise ValueError("movies DataFrame must contain a 'movieId' column.")

        # Keep our own copy and reset index to be safe
        self._movies_df = movies.reset_index(drop=True)

        # Build mappings between row index and movieId
        self._idx_to_movieid = list(self._movies_df["movieId"].astype(int).values)
        self._movieid_to_idx = {
            mid: idx for idx, mid in enumerate(self._idx_to_movieid)
        }

        # Compute feature matrix
        self._X = self.feature_extractor.fit_transform(self._movies_df)

        return self

    def similar_movies(
        self,
        movie_id: Union[int, np.integer],
        k: int = 10,
        include_query: bool = False,
    ) -> pd.DataFrame:
        """
        Return top-k movies most similar to the given movie_id
        based on content features (cosine similarity).

        Parameters
        ----------
        movie_id : int
            Movie ID whose neighbors we want.
        k : int
            Number of similar movies to return.
        include_query : bool, default False
            If False, the query movie itself will be excluded
            from the result list.

        Returns
        -------
        DataFrame with columns:
          - movieId
          - similarity
          - plus any metadata columns from the original movies_df
        """
        if self._X is None or self._movies_df is None:
            raise RuntimeError("Recommender must be fit() before calling similar_movies().")

        movie_id = int(movie_id)

        if movie_id not in self._movieid_to_idx:
            raise KeyError(f"movieId {movie_id} not found in fitted movies DataFrame.")

        query_idx = self._movieid_to_idx[movie_id]

        # query vector (1, d)
        query_vec = self._X[query_idx : query_idx + 1]

        # cosine similarity to all items
        sims = cosine_similarity(query_vec, self._X)[0]  # shape (n_movies,)

        # build a DataFrame of results
        result_df = self._movies_df.copy()
        result_df["similarity"] = sims
        result_df["movieId"] = result_df["movieId"].astype(int)

        if not include_query:
            result_df = result_df[result_df["movieId"] != movie_id]

        # sort by similarity descending and keep top-k
        result_df = result_df.sort_values("similarity", ascending=False).head(k)

        return result_df.reset_index(drop=True)


    def get_feature_matrix(self, dense: bool = True):
        """
        Return the movie feature matrix and corresponding movieIds.

        Parameters
        ----------
        dense : bool
            If True and the internal matrix is sparse, convert to a dense
            numpy array. Set to False if you want to keep a sparse matrix.

        Returns
        -------
        X : np.ndarray or scipy.sparse matrix
            Feature matrix of shape (n_movies, n_features).
        movie_ids : np.ndarray
            Array of movieId values aligned with rows of X.
        """
        if self._X is None or self._movies_df is None:
            raise RuntimeError("You must call fit() before get_feature_matrix().")

        X = self._X
        movie_ids = self._movies_df["movieId"].to_numpy()

        if dense:
            # works whether X is sparse or already dense
            try:
                import scipy.sparse as sp

                if sp.issparse(X):
                    X = X.toarray()
            except ImportError:
                # if scipy is not available, just assume X is dense
                X = np.asarray(X)

        return X, movie_ids

