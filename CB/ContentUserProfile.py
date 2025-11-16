# CB/ContentUserProfile.py

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

class ContentUserProfile:
    """
    Content-based CF using movie embeddings and user profiles.
    Provides predict(user_id, movie_id) for evaluateModel.
    """
    def __init__(self, embeddings, movie_ids, global_mean=None):
        """
        embeddings: np.ndarray (n_movies, d)
        movie_ids: 1D array/list of ML movieIds aligned with embeddings rows
        """
        self.embeddings = embeddings.astype(np.float32)
        self.movie_ids = np.array(movie_ids)
        self.movieid_to_idx = {mid: idx for idx, mid in enumerate(self.movie_ids)}

        self.user_profiles = {}      # userId -> np.ndarray (d,)
        self.a = 1.0                 # slope for rating = a * score + b
        self.b = 0.0                 # intercept
        self.global_mean = global_mean if global_mean is not None else 3.5

        self.idx2uid = None
        self.idx2iid = None

    def fit(self, ratings_train: pd.DataFrame, like_threshold: float = 4.0):
        """
        ratings_train: DataFrame with columns ['userId','movieId','rating']
        """
        # Build user profiles
        grouped = ratings_train.groupby('userId')
        d = self.embeddings.shape[1]

        for uid, g in grouped:
            # Movies rated by this user that we know embeddings for
            mask_known = g['movieId'].isin(self.movieid_to_idx)
            g_known = g[mask_known]
            if g_known.empty:
                continue

            # Use liked movies to form profile
            liked = g_known[g_known['rating'] >= like_threshold]
            if liked.empty:
                # fallback: use all movies rated by user
                liked = g_known

            idxs = [self.movieid_to_idx[m] for m in liked['movieId']]
            E_u = self.embeddings[idxs]
            prof = E_u.mean(axis=0)
            self.user_profiles[uid] = prof

        # fit a linear mapping from content score -> rating
        # using TRAIN ratings
        scores = []
        ratings = []

        for _, row in ratings_train.iterrows():
            uid = row['userId']
            mid = row['movieId']
            r = row['rating']

            if uid not in self.user_profiles:
                continue
            if mid not in self.movieid_to_idx:
                continue

            u_prof = self.user_profiles[uid]
            i_emb = self.embeddings[self.movieid_to_idx[mid]]
            s = float(np.dot(u_prof, i_emb))

            scores.append(s)
            ratings.append(r)

        if scores:
            X = np.array(scores).reshape(-1, 1)
            y = np.array(ratings)
            reg = LinearRegression().fit(X, y)
            self.a = float(reg.coef_[0])
            self.b = float(reg.intercept_)
        else:
            # Nothing to fit; keep defaults
            pass

        # Set global mean if not provided
        if self.global_mean is None:
            self.global_mean = float(ratings_train['rating'].mean())


    def _raw_score(self, user_id, movie_id):
        if user_id not in self.user_profiles:
            return None
        if movie_id not in self.movieid_to_idx:
            return None
        u_prof = self.user_profiles[user_id]
        i_emb  = self.embeddings[self.movieid_to_idx[movie_id]]
        return float(np.dot(u_prof, i_emb))


    def predict(self, user_id, movie_id):
        """
        Predict rating for (user_id, movie_id).
        """
        s = self._raw_score(user_id, movie_id)
        if s is None:
            return self.global_mean

        r_hat = self.a * s + self.b
        # Optional: clip to [0.5, 5.0]
        return float(np.clip(r_hat, 0.5, 5.0))


    def predict_idx(self, u_idx: int, i_idx: int) -> float:
        """
        Adapter for CF pipeline: takes (u_idx, i_idx) and maps
        to (userId, movieId) before calling predict(...).
        """
        assert self.idx2iid is not None and self.idx2uid is not None, \
            "idx2uid/idx2iid must be set on ContentUserProfileCF"

        user_id = self.idx2uid[u_idx]
        movie_id = self.idx2iid[i_idx]
        return self.predict(user_id, movie_id)

