# CF/UserBasedCF.py
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import Common.Config as C

# User-based Collaborative Filtering: Nearest Neighbors with Significance and Shrinkage
class UserBasedCF:
    """
    User-based Collaborative Filtering with cosine similarity, significance weighting, and shrinkage.

    Expects:
        - R: csr_matrix (users x items), ratings
        - Rc: csr_matrix (users x items), mean-centered by user rows
        - mu: global mean rating (float)
        - user_bias: np.ndarray shape [n_users]
        - item_bias: np.ndarray shape [n_items]

    Usage:
        model = UserBasedCF().fit(R, R_centered, mu, user_bias, item_bias)
        pred = model.predict(u_idx, i_idx)
        topk = model.recommend_top_k(u_idx, idx2iid=idx2iid, movies=movies)
    """

    def __init__(
        self,
        K: Optional[int] = None,
        min_overlap: Optional[int] = None,
        shrink: Optional[float] = None,
        tau: Optional[float] = None,
        metric: Optional[str] = None,
        algorithm: Optional[str] = None,
        topK: Optional[int] = None,
    ) -> None:
        self.rating_max = None
        self.rating_min = None
        self.knn = None
        self.users_items_sets = None
        self.item_bias = None
        self.user_bias = None
        self.mu = None
        self.Rc = None
        self.R = None
        self._fitted: bool = False

        # Hyperparams (fall back to config defaults)
        self.K = C.K_USER if K is None else int(K)
        self.min_overlap = C.MIN_OVERLAP_USER if min_overlap is None else int(min_overlap)
        self.shrink = C.SHRINK_USER if shrink is None else float(shrink)
        self.tau = C.TAU_USER if tau is None else float(tau)
        self.metric = C.METRIC if metric is None else metric
        self.algorithm = C.ALGO if algorithm is None else algorithm
        self.topK = C.TOP_K if topK is None else int(topK)

        # Cached neighbors per user
        self.user_neighbors: list[np.ndarray] | None = None
        self.user_sims: list[np.ndarray] | None = None


    # ------------------------------------------------------------------
    def fit(self, R, Rc, mu, user_bias, item_bias):
        self.R = R.tocsr()
        self.Rc = Rc.tocsr()
        self.mu = float(mu)
        self.user_bias = np.asarray(user_bias, dtype=np.float32)
        self.item_bias = np.asarray(item_bias, dtype=np.float32)

        n_users = self.R.shape[0]

        # Fit KNN on mean-centered user vectors
        self.knn = NearestNeighbors(
            metric=self.metric,
            algorithm=self.algorithm,
            n_neighbors=min(self.K + 1, max(1, n_users)),
            n_jobs=-1,
        ).fit(self.Rc)

        # rating range for clipping
        if self.R.nnz:
            self.rating_min = float(self.R.data.min())
            self.rating_max = float(self.R.data.max())
        else:
            self.rating_min, self.rating_max = C.RATING_MIN, C.RATING_MAX

        # ===========================================================
        # 🔥 PRECOMPUTE NEIGHBORS FOR ALL USERS (CACHING)
        # ===========================================================
        # dist_all, idx_all: shape (n_users, K+1)
        dist_all, idx_all = self.knn.kneighbors(
            self.Rc,
            n_neighbors=min(self.K + 1, n_users),
            return_distance=True,
        )

        user_neighbors = []
        user_sims = []

        for u_idx in range(n_users):
            dist = dist_all[u_idx]
            nbrs = idx_all[u_idx]

            # Drop self from neighbor list
            mask = nbrs != u_idx
            dist = dist[mask]
            nbrs = nbrs[mask]

            # Convert distances to similarities (for cosine, sim = 1 - dist)
            sims = 1.0 - dist

            user_neighbors.append(nbrs.astype(np.int32))
            user_sims.append(sims.astype(np.float32))

        self.user_neighbors = user_neighbors
        self.user_sims = user_sims
        # ===========================================================

        self._fitted = True
        return self


    # ------------------------------------------------------------------
    def _get_neighbors_for_user(self, u_idx):
        """
        Return (neighbor_indices, similarities) for a single user u_idx.

        If neighbor cache is available (normal case), just read from it.
        Otherwise fall back to an on-demand kneighbors() call.
        """
        # Use cached neighbors if available
        if self.user_neighbors is not None and self.user_sims is not None:
            return self.user_neighbors[u_idx], self.user_sims[u_idx]

        # Fallback (shouldn't normally happen once fit() has run)
        dist, nbrs = self.knn.kneighbors(
            self.Rc[u_idx],
            n_neighbors=min(self.K + 1, self.Rc.shape[0]),
            return_distance=True,
        )
        dist = dist[0]
        nbrs = nbrs[0]

        # Drop self from neighbor list
        mask = nbrs != u_idx
        dist = dist[mask]
        nbrs = nbrs[mask]

        sims = 1.0 - dist
        return nbrs, sims



    # ------------------------------------------------------------------
    def _base(self, u_idx: int, i_idx: int) -> float:
        """Baseline prediction: global + user + item bias."""
        return float(self.mu + self.user_bias[u_idx] + self.item_bias[i_idx])


    # ------------------------------------------------------------------
    def predict(self, u_idx: int, i_idx: int) -> float:
        if not self._fitted:
            raise RuntimeError("Call .fit(...) before .predict(...)")

        base = self._base(u_idx, i_idx)

        # if user has no ratings, just baseline
        s_u, e_u = self.R.indptr[u_idx], self.R.indptr[u_idx + 1]
        if e_u <= s_u:
            return float(np.clip(base, self.rating_min, self.rating_max))

        # ALWAYS get neighbors on demand
        nbrs, sims = self._get_neighbors_for_user(u_idx)

        num: float = 0.0
        den: float = 0.0

        for v_idx, sim in zip(nbrs, sims):
            s_v, e_v = self.R.indptr[v_idx], self.R.indptr[v_idx + 1]
            items_v = self.R.indices[s_v:e_v]
            vals_v = self.R.data[s_v:e_v]

            pos = np.searchsorted(items_v, i_idx)
            if pos >= len(items_v) or items_v[pos] != i_idx:
                continue

            r_vi = float(vals_v[pos])
            baseline_vi = self.mu + self.user_bias[v_idx] + self.item_bias[i_idx]
            residual_vi = r_vi - baseline_vi

            num += sim * residual_vi
            den += abs(sim)

        if den == 0.0 or not np.isfinite(num) or not np.isfinite(den):
            return float(np.clip(base, self.rating_min, self.rating_max))

        pred = base + num / (den + self.tau)
        return float(np.clip(pred, self.rating_min, self.rating_max))


    # ------------------------------------------------------------------
    def recommend_top_k(
            self,
            u_idx: int,
            exclude_seen: bool = True,
            K: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Return top-K recommended *item indices* for user u_idx.

        Pure numeric: only (item_idx, predicted_rating).
        """
        if not self._fitted:
            raise RuntimeError("Call .fit(...) first.")

        if K is None:
            K = self.topK

        # Items already rated by user
        s_u, e_u = self.R.indptr[u_idx], self.R.indptr[u_idx + 1]
        seen = set(self.R.indices[s_u:e_u]) if exclude_seen else set()

        # Score all unseen items
        candidates = [i for i in range(self.R.shape[1]) if i not in seen]
        scored = [(i_idx, self.predict(u_idx, i_idx)) for i_idx in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:K]

        return pd.DataFrame(
            {
                "item_idx": [i for i, _ in top],
                "predicted_rating": [float(s) for _, s in top],
            }
        )

