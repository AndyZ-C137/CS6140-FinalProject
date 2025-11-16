# CF/TwoTower.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import Common.Config as C
import torch.nn.functional as F


class TwoTowerNet(nn.Module):
    """
    Simple two-tower model:
      - user tower: user_id -> embedding
      - item tower: item_id -> embedding
      - score = dot(user_emb, item_emb)
    """

    def __init__(self, n_users: int, n_items: int, dim: int = 32):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.global_bias = nn.Parameter(torch.zeros(1))

        # small init
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        u = self.user_emb(user_idx)          # (B, dim)
        v = self.item_emb(item_idx)          # (B, dim)
        scores = (u * v).sum(dim=-1) + self.global_bias  # (B,)
        return scores


@dataclass
class TwoTowerCF:
    """
    Wrapper so this matches your CF API:

      - fit(ratings_df, uid2idx, iid2idx)
      - predict(u_idx, i_idx)
      - predict_all_for_user(u_idx)
    """

    n_users: int
    n_items: int
    dim: int = 32
    lr: float = 5e-3
    reg: float = 0.0  # L2 weight decay
    n_epochs: int = 5
    batch_size: int = 16384
    device: str = "cpu"
    model_type: str = "dot"
    # "mse", "bpr", or "inbatch"
    loss_type: str = "bpr" #BPR Loss (best simple improvement)
    min_pos_rating: float = 4.0

    def __post_init__(self):
        self.device_t = torch.device(self.device)

        if self.model_type == "dot":
            print(">>> Using TwoTowerNet (dot-product) <<<")
            self.model = TwoTowerNet(
                self.n_users, self.n_items, self.dim
            ).to(self.device_t)

        elif self.model_type == "mlp":
            print(">>> Using TwoTowerMLP <<<")
            self.model = TwoTowerMLP(
                self.n_users,
                self.n_items,
                emb_dim=self.dim,
                hidden_dim=self.dim,   # or a different hidden size if you want
            ).to(self.device_t)


        else:
            raise ValueError(f"Unknown model_type={self.model_type}")

        self._trained = False

    # --------------------------------------------------------------
    def fit(self, ratings_df, uid2idx: Dict[int, int], iid2idx: Dict[int, int]):
        if self.loss_type == "mse":
            u_idx = ratings_df["userId"].map(uid2idx).to_numpy()
            i_idx = ratings_df["movieId"].map(iid2idx).to_numpy()
            y = ratings_df["rating"].astype(np.float32).to_numpy()

            self._u_idx = u_idx
            self._i_idx = i_idx

            self._fit_mse(u_idx, i_idx, y)

        elif self.loss_type == "bpr":
            pos_df = ratings_df[ratings_df["rating"] >= self.min_pos_rating].copy()
            u_idx = pos_df["userId"].map(uid2idx).to_numpy()
            i_idx = pos_df["movieId"].map(iid2idx).to_numpy()

            self._u_idx = u_idx
            self._i_idx = i_idx

            self._fit_bpr(u_idx, i_idx)

        elif self.loss_type == "inbatch":
            # same positives as BPR: rating >= threshold
            pos_df = ratings_df[ratings_df["rating"] >= self.min_pos_rating].copy()
            u_idx = pos_df["userId"].map(uid2idx).to_numpy()
            i_idx = pos_df["movieId"].map(iid2idx).to_numpy()

            self._u_idx = u_idx
            self._i_idx = i_idx

            self._fit_inbatch_softmax(u_idx, i_idx)

        else:
            raise ValueError(f"Unknown loss_type={self.loss_type!r}")

        self._trained = True

    def _fit_mse(self, u_idx: np.ndarray, i_idx: np.ndarray, y: np.ndarray):
        # Torch tensors
        u_t = torch.from_numpy(u_idx.astype(np.int64))
        i_t = torch.from_numpy(i_idx.astype(np.int64))
        y_t = torch.from_numpy(y)

        ds = TensorDataset(u_t, i_t, y_t)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        optim = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.reg,
        )
        loss_fn = nn.MSELoss()

        self.model.train()
        for epoch in range(self.n_epochs):
            total_loss = 0.0
            n_batches = 0
            for batch_u, batch_i, batch_y in dl:
                batch_u = batch_u.to(self.device_t)
                batch_i = batch_i.to(self.device_t)
                batch_y = batch_y.to(self.device_t)

                optim.zero_grad()
                pred = self.model(batch_u, batch_i)
                loss = loss_fn(pred, batch_y)
                loss.backward()
                optim.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(1, n_batches)
            print(f"[TwoTower-MSE] Epoch {epoch+1}/{self.n_epochs}, loss={avg_loss:.4f}")


    def _fit_bpr(self, u_idx: np.ndarray, i_idx: np.ndarray):
        """
        BPR training:
          - positives = (u_idx[k], i_idx[k]) from observed ratings
          - negatives = sampled items the user has NOT interacted with
        """
        # 1) Build user -> set of positive items
        user_pos = {}
        for u, i in zip(u_idx, i_idx):
            user_pos.setdefault(int(u), set()).add(int(i))

        self._user_pos = user_pos
        all_items = np.arange(self.n_items, dtype=np.int64)

        # 2) Create dataset of (u_pos, i_pos). BPR ignores rating values.
        u_pos_t = torch.from_numpy(u_idx.astype(np.int64))
        i_pos_t = torch.from_numpy(i_idx.astype(np.int64))
        ds = TensorDataset(u_pos_t, i_pos_t)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        optim = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.reg,
        )

        self.model.train()
        for epoch in range(self.n_epochs):
            total_loss = 0.0
            n_batches = 0

            for batch_u, batch_i_pos in dl:
                batch_u = batch_u.to(self.device_t)
                batch_i_pos = batch_i_pos.to(self.device_t)

                # 3) Sample one negative item per (user, pos)
                batch_u_np = batch_u.cpu().numpy()
                neg_items = []
                for u in batch_u_np:
                    pos_items = user_pos[int(u)]
                    # simple rejection sampling
                    while True:
                        j = np.random.randint(0, self.n_items)
                        if j not in pos_items:
                            neg_items.append(j)
                            break

                batch_i_neg = torch.tensor(
                    neg_items, dtype=torch.long, device=self.device_t
                )

                optim.zero_grad()

                # 4) Compute scores
                s_pos = self.model(batch_u, batch_i_pos)
                s_neg = self.model(batch_u, batch_i_neg)

                # 5) BPR loss: -log(sigmoid(s_pos - s_neg))
                diff = s_pos - s_neg
                loss = -torch.log(torch.sigmoid(diff) + 1e-8).mean()

                loss.backward()
                optim.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(1, n_batches)
            print(f"[TwoTower-BPR] Epoch {epoch+1}/{self.n_epochs}, loss={avg_loss:.4f}")

    def _fit_inbatch_softmax(self, u_idx: np.ndarray, i_idx: np.ndarray):
        """
        In-batch negative training:
          - Each (user, positive_item) is a positive pair.
          - Other items in the same batch act as negatives for that user.
          - Loss: cross-entropy over scores (InfoNCE / sampled softmax style).
        """
        # Build tensors
        u_t = torch.from_numpy(u_idx.astype(np.int64))
        i_t = torch.from_numpy(i_idx.astype(np.int64))

        ds = TensorDataset(u_t, i_t)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        optim = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.reg,
        )

        self.model.train()
        for epoch in range(self.n_epochs):
            total_loss = 0.0
            n_batches = 0

            for batch_u, batch_i in dl:
                batch_u = batch_u.to(self.device_t)
                batch_i = batch_i.to(self.device_t)
                B = batch_u.size(0)

                optim.zero_grad()

                # --- get user/item representations ---
                # For MLP towers, use their towers; otherwise use raw embeddings.
                if isinstance(self.model, TwoTowerMLP):
                    u_repr = self.model.user_tower(batch_u)   # (B, d)
                    v_repr = self.model.item_tower(batch_i)   # (B, d)
                else:
                    u_repr = self.model.user_emb(batch_u)     # (B, d)
                    v_repr = self.model.item_emb(batch_i)     # (B, d)

                # --- compute score matrix: each user vs all items in batch ---
                # logits[b, j] = score(user_b, item_j)
                # (B, d) @ (d, B) -> (B, B)
                logits = u_repr @ v_repr.t()

                # add global bias (broadcast)
                if hasattr(self.model, "global_bias"):
                    logits = logits + self.model.global_bias

                # --- labels: for each row b, positive item is at column b ---
                labels = torch.arange(B, device=self.device_t)

                # Cross-entropy: encourages logits[b,b] > logits[b, j!=b]
                loss = F.cross_entropy(logits, labels)

                loss.backward()
                optim.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(1, n_batches)
            print(f"[TwoTower-InBatch] Epoch {epoch+1}/{self.n_epochs}, loss={avg_loss:.4f}")


    # --------------------------------------------------------------
    def predict(self, u_idx: int, i_idx: int) -> float:
        """
        Scalar prediction in rating space (unclipped).
        Matches signature used by evaluateModel.
        """
        if not self._trained:
            raise RuntimeError("Call fit(...) before predict(...)")

        self.model.eval()
        with torch.no_grad():
            u_t = torch.tensor([u_idx], dtype=torch.long, device=self.device_t)
            i_t = torch.tensor([i_idx], dtype=torch.long, device=self.device_t)
            pred = self.model(u_t, i_t)[0].item()
        raw = float(pred)
        res = float(np.clip(raw, C.RATING_MIN, C.RATING_MAX))
        return res

    # --------------------------------------------------------------
    def predict_all_for_user(self, u_idx: int) -> np.ndarray:
        """
        Vectorized predictions for ALL items for a given user index.
        Returns numpy array of shape (n_items,).
        """
        if not self._trained:
            raise RuntimeError("Call fit(...) before predict_all_for_user(...)")

        self.model.eval()
        with torch.no_grad():
            # (1, dim)
            u_vec = self.model.user_emb(
                torch.tensor([u_idx], dtype=torch.long, device=self.device_t)
            )  # (1, dim)
            # (n_items, dim)
            item_mat = self.model.item_emb.weight  # (n_items, dim)
            scores = (u_vec * item_mat).sum(dim=-1) + self.model.global_bias
            scores = scores.cpu().numpy().astype(np.float32)

        return scores


class TwoTowerMLP(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64, hidden_dim=64):
        super().__init__()

        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)

        self.user_mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.item_mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.global_bias = nn.Parameter(torch.zeros(1))

    def user_tower(self, user_idx):
        u0 = self.user_emb(user_idx)
        return self.user_mlp(u0)

    def item_tower(self, item_idx):
        v0 = self.item_emb(item_idx)
        return self.item_mlp(v0)

    def forward(self, user_idx, item_idx):
        u = self.user_tower(user_idx)
        v = self.item_tower(item_idx)
        scores = (u * v).sum(dim=-1) + self.global_bias
        return scores





