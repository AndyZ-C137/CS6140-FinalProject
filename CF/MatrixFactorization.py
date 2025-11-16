# CF/hMatrixFactorization.py

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MatrixFactorization(nn.Module):
    """
    Matrix factorization trained with PyTorch mini-batch SGD.

    - Same external API as your existing MatrixFactorization:
        - __init__(n_users, n_items, n_factors, lr, reg, n_epochs, ...)
        - fit(train_df, uid2idx, iid2idx)
        - predict(u_idx, i_idx)
    - Supports two training objectives:
        - loss_type="mse": classic rating regression (RMSE-optimized)
        - loss_type="bpr": Bayesian Personalized Ranking (ranking-optimized)
    - After training, exposes:
        - self.P (user factors, numpy)
        - self.Q (item factors, numpy)
        - self.bu, self.bi, self.mu
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 40,
        lr: float = 0.005,
        reg: float = 0.05,
        n_epochs: int = 10,
        batch_size: int = 8192,
        loss_type: str = "mse",  # "mse" or "bpr"
        min_pos_rating: float = 4.0,
        device: str | None = None,
        random_state: int = 42,
    ):
        super().__init__()

        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.batch_size = batch_size

        self.loss_type = loss_type
        self.min_pos_rating = min_pos_rating

        torch.manual_seed(random_state)
        np.random.seed(random_state)

        # Choose device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Embeddings for users / items and their biases
        self.user_factors = nn.Embedding(n_users, n_factors)
        self.item_factors = nn.Embedding(n_items, n_factors)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)

        # Small random init
        nn.init.normal_(self.user_factors.weight, std=0.01)
        nn.init.normal_(self.item_factors.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

        # Global mean (set in fit)
        self.mu: float = 0.0

        # After training, we’ll fill these numpy copies for fast predict()
        self.P: np.ndarray | None = None
        self.Q: np.ndarray | None = None
        self.bu_np: np.ndarray | None = None
        self.bi_np: np.ndarray | None = None

    # -------------------------------------------------------------
    def fit(self, train_df, uid2idx, iid2idx):
        """
        train_df: DataFrame with columns: userId, movieId, rating
        uid2idx / iid2idx: mappings to [0..n_users-1], [0..n_items-1]
        """
        self.to(self.device)

        # Map raw IDs to indices (numpy arrays first)
        user_idx_np = train_df["userId"].map(uid2idx).to_numpy()
        item_idx_np = train_df["movieId"].map(iid2idx).to_numpy()
        ratings_np = train_df["rating"].to_numpy(dtype=float)

        # Global mean rating (used by both modes; for BPR it's just a constant shift)
        self.mu = float(ratings_np.mean())

        if self.loss_type == "mse":
            # Use all ratings as regression targets
            self._fit_mse(user_idx_np, item_idx_np, ratings_np)

        elif self.loss_type == "bpr":
            # Use only "positive" interactions as defined by min_pos_rating
            mask = ratings_np >= self.min_pos_rating
            u_pos = user_idx_np[mask]
            i_pos = item_idx_np[mask]

            print(
                f"[MF-BPR] Using {len(u_pos)} positive interactions "
                f"(min_pos_rating={self.min_pos_rating})"
            )
            self._fit_bpr(u_pos, i_pos)

        else:
            raise ValueError(f"Unknown loss_type={self.loss_type!r}")

        # After training, copy weights to numpy for fast CPU prediction
        self._sync_to_numpy()
        return self

    # -------------------------------------------------------------
    def _fit_mse(self, user_idx_np: np.ndarray, item_idx_np: np.ndarray, ratings_np: np.ndarray):
        """
        Classic MF training with MSE loss on ratings.
        """
        # Torch tensors
        user_idx = torch.tensor(user_idx_np, dtype=torch.long, device=self.device)
        item_idx = torch.tensor(item_idx_np, dtype=torch.long, device=self.device)
        ratings = torch.tensor(ratings_np, dtype=torch.float32, device=self.device)

        n_samples = ratings.shape[0]

        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        for epoch in range(self.n_epochs):
            # Shuffle indices each epoch
            perm = torch.randperm(n_samples, device=self.device)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, self.batch_size):
                batch_idx = perm[start:start + self.batch_size]

                u = user_idx[batch_idx]
                i = item_idx[batch_idx]
                r = ratings[batch_idx]

                # Forward
                p_u = self.user_factors(u)              # (B, k)
                q_i = self.item_factors(i)              # (B, k)
                bu = self.user_bias(u).squeeze(-1)      # (B,)
                bi = self.item_bias(i).squeeze(-1)      # (B,)

                pred = self.mu + bu + bi + (p_u * q_i).sum(dim=1)  # (B,)

                # MSE loss
                mse = (r - pred).pow(2).mean()

                # L2 regularization on factors and biases
                reg_term = (
                    p_u.pow(2).mean()
                    + q_i.pow(2).mean()
                    + bu.pow(2).mean()
                    + bi.pow(2).mean()
                )

                loss = mse + self.reg * reg_term

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(1, n_batches)
            print(f"[MF-MSE] Epoch {epoch+1}/{self.n_epochs}, loss={avg_loss:.4f}")

    # -------------------------------------------------------------
    def _fit_bpr(self, u_pos_np: np.ndarray, i_pos_np: np.ndarray):
        """
        BPR-MF training:
          - positives: (user, pos_item) pairs where rating >= min_pos_rating
          - negatives: for each (u, pos), sample a random item not in user's positives
          - objective: -log σ(s_pos - s_neg) + L2 regularization
        """
        n_samples = u_pos_np.shape[0]

        # Build user -> set(pos_items) map for negative sampling
        user_pos = {}
        for u, i in zip(u_pos_np, i_pos_np):
            user_pos.setdefault(int(u), set()).add(int(i))

        all_items = np.arange(self.n_items, dtype=np.int64)

        # Torch tensors of positives
        user_idx = torch.tensor(u_pos_np, dtype=torch.long, device=self.device)
        item_idx = torch.tensor(i_pos_np, dtype=torch.long, device=self.device)

        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        for epoch in range(self.n_epochs):
            perm = torch.randperm(n_samples, device=self.device)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, self.batch_size):
                batch_idx = perm[start:start + self.batch_size]

                u = user_idx[batch_idx]      # (B,)
                i_pos = item_idx[batch_idx]  # (B,)

                # Sample one negative item for each (u, pos)
                u_np = u.detach().cpu().numpy()
                neg_items = []
                for uu in u_np:
                    pos_items = user_pos[int(uu)]
                    # simple rejection sampling
                    while True:
                        j = np.random.randint(0, self.n_items)
                        if j not in pos_items:
                            neg_items.append(j)
                            break

                i_neg = torch.tensor(
                    neg_items,
                    dtype=torch.long,
                    device=self.device,
                )  # (B,)

                # Forward: compute scores for pos and neg
                p_u = self.user_factors(u)                     # (B, k)
                q_pos = self.item_factors(i_pos)               # (B, k)
                q_neg = self.item_factors(i_neg)               # (B, k)

                bu = self.user_bias(u).squeeze(-1)             # (B,)
                b_pos = self.item_bias(i_pos).squeeze(-1)      # (B,)
                b_neg = self.item_bias(i_neg).squeeze(-1)      # (B,)

                # s = mu + bu + bi + <p_u, q_i>
                s_pos = self.mu + bu + b_pos + (p_u * q_pos).sum(dim=1)  # (B,)
                s_neg = self.mu + bu + b_neg + (p_u * q_neg).sum(dim=1)  # (B,)

                # BPR loss: -log σ(s_pos - s_neg)
                diff = s_pos - s_neg
                bpr_loss = -F.logsigmoid(diff).mean()

                # L2 regularization (on both pos & neg item factors)
                reg_term = (
                    p_u.pow(2).mean()
                    + q_pos.pow(2).mean()
                    + q_neg.pow(2).mean()
                    + bu.pow(2).mean()
                    + b_pos.pow(2).mean()
                    + b_neg.pow(2).mean()
                )

                loss = bpr_loss + self.reg * reg_term

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(1, n_batches)
            print(f"[MF-BPR] Epoch {epoch+1}/{self.n_epochs}, loss={avg_loss:.4f}")

    # -------------------------------------------------------------
    def _sync_to_numpy(self):
        """
        Copy learned embeddings / biases to numpy arrays for fast predict().
        """
        self.eval()
        with torch.no_grad():
            self.P = self.user_factors.weight.detach().cpu().numpy()
            self.Q = self.item_factors.weight.detach().cpu().numpy()
            self.bu_np = self.user_bias.weight.detach().cpu().numpy().reshape(-1)
            self.bi_np = self.item_bias.weight.detach().cpu().numpy().reshape(-1)

    # -------------------------------------------------------------
    def _predict_raw(self, u_idx: int, i_idx: int) -> float:
        """
        Raw prediction in latent space using numpy copies.
        For BPR-trained models, this is a 'score' rather than a calibrated rating,
        but we still include mu and biases for consistency.
        """
        if self.P is None or self.Q is None:
            raise RuntimeError("Call .fit(...) before .predict(...)")
        return (
            self.mu
            + self.bu_np[u_idx]
            + self.bi_np[i_idx]
            + float(np.dot(self.P[u_idx], self.Q[i_idx]))
        )

    def predict(self, u_idx: int, i_idx: int) -> float:
        """
        Clipped to rating range [0.5, 5.0] for consistency with your old MF.
        For BPR mode, this is mostly for pretty printing; ranking metrics depend
        on relative order, not absolute scale.
        """
        raw = self._predict_raw(u_idx, i_idx)
        return float(np.clip(raw, 0.5, 5.0))

    def predict_all_for_user(self, u_idx: int) -> np.ndarray:
        """
        Return predicted ratings/scores for ALL items for a given user index.
        Uses numpy copies of learned factors for speed.
        """
        if self.P is None or self.Q is None:
            raise RuntimeError("Call .fit(...) before .predict_all_for_user(...)")

        # base = global mean + user bias + item bias
        base = self.mu + self.bu_np[u_idx] + self.bi_np  # shape (n_items,)

        # interaction term: P[u] dot Q.T
        interaction = self.P[u_idx] @ self.Q.T           # shape (n_items,)

        raw = base + interaction
        return np.clip(raw, 0.5, 5.0)
