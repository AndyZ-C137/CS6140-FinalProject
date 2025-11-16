# CF/Hybrid.py
from __future__ import annotations
import numpy as np


class HybridCFContent:
    """
    Hybrid recommender:

        r_hat(u, i) = alpha * r_cf(u, i) + (1 - alpha) * r_content(i)

    - cf_model: anything with .predict(u_idx, i_idx)
                and ideally .predict_all_for_user(u_idx)
                (e.g., MatrixFactorization, ItemBasedCFFAISS, etc.)
    - content_scores: np.array shape (n_items,), per-item content rating
    """

    def __init__(self, cf_model, content_scores: np.ndarray, alpha: float = 0.7):
        self.cf_model = cf_model
        self.content_scores = np.asarray(content_scores, dtype=np.float32)
        self.alpha = float(alpha)

        # Try to infer #items from the CF model if possible, for sanity checks
        n_items_cf = None

        # Case 1: models with Q (MF-style latent factors)
        if hasattr(cf_model, "Q") and cf_model.Q is not None:
            n_items_cf = cf_model.Q.shape[0]

        # Case 2: models with R (item-based CF storing rating matrix)
        elif hasattr(cf_model, "R") and cf_model.R is not None:
            n_items_cf = cf_model.R.shape[1]

        # Fallback: just trust content_scores length
        if n_items_cf is None:
            n_items_cf = self.content_scores.shape[0]

        if self.content_scores.shape[0] != n_items_cf:
            raise ValueError(
                f"content_scores length {self.content_scores.shape[0]} "
                f"!= #items in CF model {n_items_cf}"
            )

        self.n_items = n_items_cf

    # ----- scalar prediction (for evaluateModel) -----------------
    def predict(self, u_idx: int, i_idx: int) -> float:
        r_cf = float(self.cf_model.predict(u_idx, i_idx))
        r_ct = float(self.content_scores[i_idx])
        return float(self.alpha * r_cf + (1.0 - self.alpha) * r_ct)

    # ----- vectorized prediction for all items -------------------
    def predict_all_for_user(self, u_idx: int) -> np.ndarray:
        """
        Vectorized hybrid predictions for ALL items for a user.

        Uses cf_model.predict_all_for_user(u_idx) if available,
        otherwise falls back to looping over items.
        """
        if hasattr(self.cf_model, "predict_all_for_user"):
            cf_vec = self.cf_model.predict_all_for_user(u_idx)  # (n_items,)
        else:
            cf_vec = np.array(
                [self.cf_model.predict(u_idx, i) for i in range(self.n_items)],
                dtype=np.float32,
            )

        return self.alpha * cf_vec + (1.0 - self.alpha) * self.content_scores
