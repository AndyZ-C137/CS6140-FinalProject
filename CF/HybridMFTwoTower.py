# CF/HybridMFTwoTower.py  (or inside CF/Hybrid.py)

from dataclasses import dataclass
from typing import Optional

import numpy as np

import Common.Config as C
from CF.MatrixFactorization import MatrixFactorization
from CF.TwoTower import TwoTowerCF


@dataclass
class HybridMFTwoTower:
    """
    Hybrid of:
      - MatrixFactorization (rating regression, MSE)
      - TwoTowerCF         (ranking / BPR or in-batch)

    API matches your other CF models:
      - fit(train_df, uid2idx, iid2idx)
      - predict(u_idx, i_idx)
      - predict_all_for_user(u_idx)
    """

    n_users: int
    n_items: int

    # Hybrid mixing: final = alpha * MF + (1-alpha) * TwoTower
    alpha: float = 0.5

    # MF hyperparams
    mf_factors: int = 80
    mf_lr: float = 0.002
    mf_reg: float = 0.02
    mf_epochs: int = 15
    mf_batch_size: int = 4096
    mf_loss_type: str = "mse"   # "mse" or "bpr"

    # TwoTower hyperparams
    tt_dim: int = 64
    tt_lr: float = 5e-3
    tt_reg: float = 0.0
    tt_epochs: int = 5
    tt_batch_size: int = 16384
    tt_model_type: str = "mlp"       # "dot" or "mlp"
    tt_loss_type: str = "bpr"        # "mse", "bpr", "inbatch"
    tt_min_pos_rating: float = 4.0

    device: str = "cpu"

    def __post_init__(self):
        # --- build inner models with your preferred defaults ---
        self.mf = MatrixFactorization(
            n_users=self.n_users,
            n_items=self.n_items,
            n_factors=self.mf_factors,
            lr=self.mf_lr,
            reg=self.mf_reg,
            n_epochs=self.mf_epochs,
            batch_size=self.mf_batch_size,
            loss_type=self.mf_loss_type,
            device=self.device,
        )

        self.two_tower = TwoTowerCF(
            n_users=self.n_users,
            n_items=self.n_items,
            dim=self.tt_dim,
            lr=self.tt_lr,
            reg=self.tt_reg,
            n_epochs=self.tt_epochs,
            batch_size=self.tt_batch_size,
            device=self.device,
            model_type=self.tt_model_type,
            loss_type=self.tt_loss_type,
            min_pos_rating=self.tt_min_pos_rating,
        )

        self._trained = False

    # ---------------------------------------------------------
    # Training: just train both on the same train_df
    # ---------------------------------------------------------
    def fit(self, train_df, uid2idx, iid2idx):
        print("\n=== [Hybrid] Training MF component ===")
        self.mf.fit(train_df, uid2idx, iid2idx)

        print("\n=== [Hybrid] Training TwoTower component ===")
        self.two_tower.fit(train_df, uid2idx, iid2idx)

        self._trained = True

    # ---------------------------------------------------------
    # Scalar prediction for a single (user, item)
    # ---------------------------------------------------------
    def predict(self, u_idx: int, i_idx: int) -> float:
        """
        Clipped into [RATING_MIN, RATING_MAX] so it behaves like other CF models.
        Uses the *clipped* MF and TwoTower predictions.
        """
        if not self._trained:
            raise RuntimeError("Call fit(...) before predict(...)")

        mf_score = self.mf.predict(u_idx, i_idx)            # clipped 0.5–5
        print("\n=== [Hybrid] MF score ===")
        print(f'MF Prediction: {mf_score}')
        tt_score = self.two_tower.predict(u_idx, i_idx)     # clipped 0.5–5
        print("\n=== [Hybrid] Two tower score ===")
        print(f'Two tower Prediction: {tt_score}\n')

        hybrid = self.alpha * mf_score + (1.0 - self.alpha) * tt_score
        return float(np.clip(hybrid, C.RATING_MIN, C.RATING_MAX))

    # ---------------------------------------------------------
    # Vectorized prediction: all items for one user
    # ---------------------------------------------------------
    def predict_all_for_user(self, u_idx: int) -> np.ndarray:
        """
        Returns scores for ALL items for a given user index.

        MF: uses its vectorized prediction in rating-ish scale.
        TwoTower: we min-max normalize to rating range per user so
                  extremely large raw scores (e.g. 21.35) don’t dominate.
        """
        if not self._trained:
            raise RuntimeError("Call fit(...) before predict_all_for_user(...)")

        # (n_items,) from MF
        mf_scores = self.mf.predict_all_for_user(u_idx).astype(np.float32)

        # (n_items,) from TwoTower (unclipped, can be big)
        tt_raw = self.two_tower.predict_all_for_user(u_idx).astype(np.float32)

        # normalize TwoTower to rating range per user using min-max
        tt_min = float(tt_raw.min())
        tt_max = float(tt_raw.max())
        if tt_max > tt_min:
            tt_norm = (tt_raw - tt_min) / (tt_max - tt_min)
        else:
            tt_norm = np.zeros_like(tt_raw, dtype=np.float32)

        tt_scores = C.RATING_MIN + tt_norm * (C.RATING_MAX - C.RATING_MIN)

        hybrid = self.alpha * mf_scores + (1.0 - self.alpha) * tt_scores
        hybrid = np.clip(hybrid, C.RATING_MIN, C.RATING_MAX).astype(np.float32)
        return hybrid
