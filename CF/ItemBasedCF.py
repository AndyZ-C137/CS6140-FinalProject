# CF/ItemBasedCF.py
from typing import Optional
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
import Common.Config as C

# Item-based Collaborative Filtering: Nearest Neighbors with Significance and Shrinkage
class ItemBasedCF:
    """
    Item-based Collaborative Filtering with cosine similarity, significance weighting, and shrinkage.

    Expects:
        - R: csr_matrix (users x items), ratings
        - R_center: csr_matrix (users x items), mean-centered by user rows
        - mu: global mean rating (float)
        - user_bias: np.ndarray shape [n_users]
        - item_bias: np.ndarray shape [n_items]

    Usage:
        model = ItemBasedCF().fit(R, R_centered, mu, user_bias, item_bias)
        pred = model.predict(u_idx, i_idx)
        topk = model.recommendTopK(u_idx, k=10, idx2iid=idx2iid, movies=movies)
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
        self.R = None
        self.Rc = None
        self.Rc_T = None
        self.mu = None
        self.user_bias = None
        self.item_bias = None
        self.items_users = None
        self.knn = None
        self.rating_min = None
        self.rating_max = None

        # Hyperparams (fall back to config defaults)
        self._fitted: bool = False
        self.K = C.K_ITEM if K is None else K
        self.min_overlap = C.MIN_OVERLAP_ITEM if min_overlap is None else min_overlap
        self.shrink = C.SHRINK_ITEM if shrink is None else shrink
        self.tau = C.TAU_ITEM if tau is None else tau
        self.metric = C.METRIC if metric is None else metric
        self.algorithm = C.ALGO if algorithm is None else algorithm
        self.topK = C.TOP_K if topK is None else topK

        # Cached neighbors (per item)
        self.item_neighbors: list[np.ndarray] | None = None
        self.item_sims: list[np.ndarray] | None = None

    # ------------------------------------------------------------------
    def fit(
        self,
        R: csr_matrix,
        Rc: csr_matrix,
        mu: float,
        user_bias: np.ndarray,
        item_bias: np.ndarray,
    ) -> "ItemBasedCF":
        """Fit the kNN model for item-based collaborative filtering."""
        self.R = R.tocsr()
        self.Rc = Rc.tocsr()
        self.mu = float(mu)
        self.user_bias = np.asarray(user_bias, dtype=np.float32)
        self.item_bias = np.asarray(item_bias, dtype=np.float32)

        # Transpose for item-centric views
        RT = self.R.T.tocsr()
        # Users who rated each item
        self.items_users: list[set[int]] = [
            set(RT.indices[RT.indptr[i] : RT.indptr[i + 1]])
            for i in range(self.R.shape[1])
        ]

        # Mean-centered transpose (items x users) for kNN
        self.Rc_T = self.Rc.T.tocsr()
        n_items = self.R.shape[1]

        # kNN model over items
        self.knn = NearestNeighbors(
            metric=self.metric,
            algorithm=self.algorithm,
            n_neighbors=min(self.K + 1, max(1, n_items)),
            n_jobs=-1,
        ).fit(self.Rc_T)

        # --------- NEW: precompute neighbors for every item ----------
        # distances and neighbor indices for all items at once
        dist_all, nbrs_all = self.knn.kneighbors(
            self.Rc_T,
            n_neighbors=min(self.K + 1, n_items),
            return_distance=True,
        )

        self.item_neighbors = []
        self.item_sims = []

        for i in range(n_items):
            nbrs = nbrs_all[i].tolist()
            dists = dist_all[i].tolist()

            # remove self if present
            if i in nbrs:
                j = nbrs.index(i)
                nbrs.pop(j)
                dists.pop(j)

            neighbors_i = []
            sims_i = []

            users_i = self.items_users[i]

            for j_idx, d in zip(nbrs, dists):
                # co-raters between i and j
                overlap = len(users_i.intersection(self.items_users[j_idx]))
                if overlap < self.min_overlap:
                    continue

                # similarity = 1 - distance
                sim = 1.0 - float(d)
                # shrinkage
                sim *= overlap / (overlap + self.shrink)

                if sim <= 0.0 or not np.isfinite(sim):
                    continue

                neighbors_i.append(j_idx)
                sims_i.append(sim)

            self.item_neighbors.append(np.array(neighbors_i, dtype=int))
            self.item_sims.append(np.array(sims_i, dtype=np.float32))
        # -------------------------------------------------------------

        # rating range for clipping
        if self.R.nnz:
            self.rating_min = float(self.R.data.min())
            self.rating_max = float(self.R.data.max())
        else:
            self.rating_min, self.rating_max = C.RATING_MIN, C.RATING_MAX

        self._fitted = True
        return self


    # ------------------------------------------------------------------
    def _base(self, u_idx: int, i_idx: int) -> float:
        res = float(self.mu + self.user_bias[u_idx] + self.item_bias[i_idx])
        return res


    # ------------------------------------------------------------------
    def predict(self, u_idx: int, i_idx: int) -> float:
        """Predict rating for user u_idx on item i_idx."""
        if not self._fitted:
            raise RuntimeError("Call .fit(...) before .predict(...)")

        base = self._base(u_idx, i_idx)

        # If no cached neighbors, fall back to baseline
        if self.item_neighbors is None or self.item_sims is None:
            return float(np.clip(base, self.rating_min, self.rating_max))

        # neighbors and precomputed similarities for this item
        nbrs = self.item_neighbors[i_idx]
        sims = self.item_sims[i_idx]

        # user u's rated items (sorted indices)
        s_u, e_u = self.R.indptr[u_idx], self.R.indptr[u_idx + 1]
        rated_items = self.R.indices[s_u:e_u]
        rated_vals = self.R.data[s_u:e_u]

        num: float = 0.0
        denominator: float = 0.0

        for j_idx, sim in zip(nbrs, sims):
            # find rating r_{u, j} if exists
            pos = np.searchsorted(rated_items, j_idx)
            if pos >= len(rated_items) or rated_items[pos] != j_idx:
                continue

            r_uj = float(rated_vals[pos])
            # baseline for user u on item j
            baseline_uj = self.mu + self.user_bias[u_idx] + self.item_bias[j_idx]
            residual = r_uj - baseline_uj

            num += sim * residual
            denominator += abs(sim)

        if denominator <= 0.0 or not np.isfinite(num) or not np.isfinite(denominator):
            return float(np.clip(base, self.rating_min, self.rating_max))

        pred = base + num / (denominator + self.tau)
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

        This is a pure numeric helper:
        - no mapping to movieId
        - no merging with movies
        - no genre formatting

        For user-facing tables, use CF.Display.topKRecommend instead.
        """
        if not self._fitted:
            raise RuntimeError("Call .fit(...) first.")

        if K is None:
            K = self.topK

        # items already rated by user
        s_u, e_u = self.R.indptr[u_idx], self.R.indptr[u_idx + 1]
        seen = set(self.R.indices[s_u:e_u]) if exclude_seen else set()

        # candidates: all unseen items
        candidates = [i for i in range(self.R.shape[1]) if i not in seen]

        # score and sort
        scored = [(i_idx, self.predict(u_idx, i_idx)) for i_idx in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:K]

        return pd.DataFrame(
            {
                "item_idx": [i for i, _ in top],
                "predicted_rating": [float(s) for _, s in top],
            }
        )