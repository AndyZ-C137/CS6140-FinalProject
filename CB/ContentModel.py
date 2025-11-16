# CB/ContentModel.py
from __future__ import annotations

from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from CB.Features import FeatureExtractor

class ContentRatingModel:
    """
    Content-based rating predictor that:
      r_hat(u, i) = f(content_features(i))
    (ignores the user for now, but matches the predict(u, i) API).
    """
    def __init__(self, feature_extractor: FeatureExtractor | None = None):
        self.fx = feature_extractor or FeatureExtractor()
        self.model = Ridge(alpha=1.0)
        self._movies = None
        self._movieid_to_idx: Dict[int, int] = {}
        self._X = None

        self.idx2uid: Dict[int, int] | None = None
        self.idx2iid: Dict[int, int] | None = None


    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame):
        """
        ratings: DataFrame with columns [userId, movieId, rating]
        movies : processed movies DF (same as used in CF)
        """
        # 1) fit feature extractor on all movies and cache features
        self._movies = movies.reset_index(drop=True)
        self._movies["movieId"] = self._movies["movieId"].astype(int)
        self._movieid_to_idx = {
            int(mid): idx for idx, mid in enumerate(self._movies["movieId"].values)
        }

        X_all = self.fx.fit_transform(self._movies)   # (n_movies, d)
        self._X = X_all

        # 2) build training matrix by looking up movie features per rating
        movie_idx = ratings["movieId"].map(self._movieid_to_idx).to_numpy()
        mask = ~np.isnan(movie_idx)  # drop ratings whose movie isn't in movies DF
        movie_idx = movie_idx[mask].astype(int)

        X_train = X_all[movie_idx]
        y_train = (ratings.loc[mask, "rating"] / 5.0).to_numpy()

        # 3) train regressor
        self.model.fit(X_train, y_train)

        return self


    def predict_single(self, user_id: int, movie_id: int) -> float:
        """
        Predict normalized rating (0–1) for (user, movie).
        Currently ignores user_id.
        """
        mid = int(movie_id)
        if mid not in self._movieid_to_idx:
            # could return global mean instead; for now just 0.5
            return 0.5

        idx = self._movieid_to_idx[mid]
        x = self._X[idx : idx + 1]         # shape (1, d)
        y_hat = self.model.predict(x)[0]
        return float(y_hat)


    # wrapper to match evaluateModel’s expected signature (u_idx, i_idx)
    def predict(self, u_idx: int, i_idx: int) -> float:
        """
        u_idx, i_idx are INTERNAL indices from CF (Eval.py, Display.py).
        We map them back to userId/movieId and reuse predict_single.
        """
        assert self.idx2iid is not None, "idx2iid must be set on ContentRatingModel"
        # userId is not actually used, but we can still map it for clarity
        user_id = self.idx2uid[u_idx] if self.idx2uid is not None else -1
        movie_id = self.idx2iid[i_idx]

        y_norm = self.predict_single(user_id, movie_id)  # 0–1
        # scale back to 1–5 for evaluation
        return float(np.clip(y_norm * 5.0, 0.5, 5.0))



    def recommend_top_k(self, user_id: int, candidate_movie_ids, k: int = 10):
        """
        Simple helper: score candidate movies and return top-k (movieId, score).
        """
        scores = []
        for mid in candidate_movie_ids:
            s = self.predict_single(user_id, mid)
            scores.append((mid, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]
