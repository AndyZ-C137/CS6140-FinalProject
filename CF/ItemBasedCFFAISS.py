# CF/ItemBasedCFFAISS.py
from typing import Optional
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import faiss
import Common.Config as C


class ItemBasedCFFAISS:
    """
    Item-based CF using FAISS over dense item embeddings (e.g., MF item factors).

    Expects:
        - R: csr_matrix (users x items), ratings
        - mu, user_bias, item_bias: same as your other models
        - item_emb: np.ndarray shape (n_items, d) dense item embeddings (float32)
    """

    def __init__(
        self,
        K: Optional[int] = None,
        tau: Optional[float] = None,
        topK: Optional[int] = None,
    ) -> None:
        self.R: csr_matrix | None = None
        self.mu: float | None = None
        self.user_bias: np.ndarray | None = None
        self.item_bias: np.ndarray | None = None
        self.item_emb: np.ndarray | None = None

        self.K = C.K_ITEM if K is None else int(K)
        self.tau = C.TAU_ITEM if tau is None else float(tau)
        self.topK = C.TOP_K if topK is None else int(topK)

        self.item_neighbors: list[np.ndarray] | None = None
        self.item_sims: list[np.ndarray] | None = None
        self.rating_min: float | None = None
        self.rating_max: float | None = None
        self._fitted: bool = False

    # ------------------------------------------------------------------
    def fit(
        self,
        R: csr_matrix,
        mu: float,
        user_bias: np.ndarray,
        item_bias: np.ndarray,
        item_emb: np.ndarray,
    ) -> "ItemBasedCFFAISS":
        """
        Build FAISS index on dense item embeddings and precompute neighbors.
        """
        self.R = R.tocsr()
        self.mu = float(mu)
        self.user_bias = np.asarray(user_bias, dtype=np.float32)
        self.item_bias = np.asarray(item_bias, dtype=np.float32)

        # item_emb: (n_items, d) float32
        emb = np.asarray(item_emb, dtype=np.float32)
        n_items, d = emb.shape

        # Normalize embeddings to use inner product as cosine similarity
        faiss.normalize_L2(emb)
        self.item_emb = emb

        # Build FAISS index (exact, inner product)
        index = faiss.IndexFlatIP(d)   # can swap to IVF/HNSW later

        # Add all item vectors
        index.add(emb)  # size = n_items

        # Find K+1 neighbors for all items at once
        K_eff = min(self.K + 1, n_items)
        sims_all, nbrs_all = index.search(emb, K_eff)
        # sims_all: (n_items, K_eff), nbrs_all: (n_items, K_eff)

        self.item_neighbors = []
        self.item_sims = []

        for i in range(n_items):
            nbrs = nbrs_all[i].tolist()
            sims = sims_all[i].tolist()

            # drop self if present
            if i in nbrs:
                j = nbrs.index(i)
                nbrs.pop(j)
                sims.pop(j)

            self.item_neighbors.append(np.array(nbrs, dtype=int))
            self.item_sims.append(np.array(sims, dtype=np.float32))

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
        return float(self.mu + self.user_bias[u_idx] + self.item_bias[i_idx])


    # ------------------------------------------------------------------
    def predict(self, u_idx: int, i_idx: int) -> float:
        """
        Predict rating for user u_idx on item i_idx using FAISS neighbors in latent space.
        """
        if not self._fitted:
            raise RuntimeError("Call .fit(...) first.")

        base = self._base(u_idx, i_idx)

        # If no neighbor cache, fall back to baseline
        if self.item_neighbors is None or self.item_sims is None:
            return float(np.clip(base, self.rating_min, self.rating_max))

        nbrs = self.item_neighbors[i_idx]
        sims = self.item_sims[i_idx]

        # user u's ratings
        s_u, e_u = self.R.indptr[u_idx], self.R.indptr[u_idx + 1]
        rated_items = self.R.indices[s_u:e_u]
        rated_vals = self.R.data[s_u:e_u]

        num: float = 0.0
        den: float = 0.0

        for j_idx, sim in zip(nbrs, sims):
            # did user u rate item j_idx?
            pos = np.searchsorted(rated_items, j_idx)
            if pos >= len(rated_items) or rated_items[pos] != j_idx:
                continue

            r_uj = float(rated_vals[pos])
            baseline_uj = self.mu + self.user_bias[u_idx] + self.item_bias[j_idx]
            residual = r_uj - baseline_uj

            num += sim * residual
            den += abs(sim)

        if den <= 0.0 or not np.isfinite(num) or not np.isfinite(den):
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
        Uses predict_all_for_user for speed.
        """
        if not self._fitted:
            raise RuntimeError("Call .fit(...) first.")

        if K is None:
            K = self.topK

        # vectorized predictions for all items
        preds = self.predict_all_for_user(u_idx)  # shape (n_items,)

        # remove seen items
        if exclude_seen:
            s, e = self.R.indptr[u_idx], self.R.indptr[u_idx + 1]
            seen = set(self.R.indices[s:e])
            if seen:
                preds[list(seen)] = -9999.0  # push to bottom

        n_items = len(preds)
        if K >= n_items:
            top_idx = np.argsort(-preds)
        else:
            # faster than full sort for large n_items
            top_idx = np.argpartition(-preds, K)[:K]
            top_idx = top_idx[np.argsort(-preds[top_idx])]

        return pd.DataFrame(
            {
                "item_idx": top_idx,
                "predicted_rating": preds[top_idx].astype(float),
            }
        )



    def predict_all_for_user(self, u_idx: int) -> np.ndarray:
        """
        Vectorized prediction for ALL items for user u_idx.
        Returns np.ndarray shape (n_items,)
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first.")

        n_items = self.R.shape[1]

        # Base prediction = mu + user_bias + item_bias[i]
        base = self.mu + self.user_bias[u_idx] + self.item_bias

        # User ratings as dense row (only once!)
        row = self.R.getrow(u_idx).toarray().ravel()

        # For each item i:
        #   we want residuals for neighbors the user has rated
        preds = np.array(base, dtype=np.float32)

        for i in range(n_items):
            nbrs = self.item_neighbors[i]
            sims = self.item_sims[i]

            r = row[nbrs]
            mask = r != 0
            if not np.any(mask):
                continue

            r = r[mask]
            sims = sims[mask]

            # baseline residual for neighbors
            baseline = (
                    self.mu
                    + self.user_bias[u_idx]
                    + self.item_bias[nbrs[mask]]
            )
            residuals = r - baseline

            preds[i] += (sims @ residuals) / (np.abs(sims).sum() + self.tau)

        # clip to rating range
        return np.clip(preds, self.rating_min, self.rating_max)
