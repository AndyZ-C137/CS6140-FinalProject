# CB/ContentNN.py

from typing import Sequence, Tuple, Optional

import math
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


class ContentEmbeddingNet(nn.Module):
    """
    Simple MLP that maps content features -> embedding -> predicted rating.

    forward(x) returns:
      y_pred : (batch) predicted rating
      z      : (batch, embedding_dim) learned embedding
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (256, 64),
        dropout: float = 0.1,
    ):
        super().__init__()

        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h

        self.feature_extractor = nn.Sequential(*layers)
        self.output = nn.Linear(prev, 1)  # predict rating from embedding

        self.embedding_dim = prev

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.feature_extractor(x)
        y = self.output(z).squeeze(-1)  # (batch,)
        return y, z


def train_content_embedding_net(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    hidden_dims: Sequence[int] = (256, 64),
    dropout: float = 0.1,
    batch_size: int = 1024,
    lr: float = 1e-3,
    epochs: int = 20,
    device: Optional[str] = None,
) -> ContentEmbeddingNet:
    """
    Train ContentEmbeddingNet to predict ratings from content features.

    X_train : (n_train, n_features)
    y_train : (n_train,)
    X_val, y_val : optional validation set for monitoring
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # --- Build datasets/loaders ---
    X_train_t = torch.from_numpy(X_train.astype(np.float32))
    y_train_t = torch.from_numpy(y_train.astype(np.float32))

    train_ds = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    val_loader = None
    if X_val is not None and y_val is not None:
        X_val_t = torch.from_numpy(X_val.astype(np.float32))
        y_val_t = torch.from_numpy(y_val.astype(np.float32))
        val_ds = TensorDataset(X_val_t, y_val_t)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    # --- Model / optimizer ---
    model = ContentEmbeddingNet(
        input_dim=X_train.shape[1],
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # --- Training loop ---
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            y_pred, _ = model(xb)
            loss = criterion(y_pred, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * xb.size(0)

        train_loss /= len(train_ds)
        train_rmse = math.sqrt(train_loss)

        # ---- Validation ----
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    y_pred, _ = model(xb)
                    loss = criterion(y_pred, yb)
                    val_loss += loss.item() * xb.size(0)
            val_loss /= len(val_loader.dataset)
            val_rmse = math.sqrt(val_loss)

            print(
                f"[ContentNN] Epoch {epoch+1}/{epochs} "
                f"train MSE: {train_loss:.4f}  train RMSE: {train_rmse:.4f}  "
                f"val MSE: {val_loss:.4f}  val RMSE: {val_rmse:.4f}"
            )
        else:
            print(
                f"[ContentNN] Epoch {epoch+1}/{epochs} "
                f"train MSE: {train_loss:.4f}  train RMSE: {train_rmse:.4f}"
            )

    return model


def compute_embeddings(
        model: ContentEmbeddingNet,
        X: np.ndarray,
        batch_size: int = 4096,
        device: Optional[str] = None,
) -> np.ndarray:
    """
    Compute movie embeddings for all rows in X.

    Returns
    -------
    Z : (n_samples, embedding_dim) numpy array
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    X_t = torch.from_numpy(X.astype(np.float32))
    loader = DataLoader(X_t, batch_size=batch_size, shuffle=False)

    all_embeds = []
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            _, z = model(xb)
            all_embeds.append(z.cpu().numpy())

    Z = np.vstack(all_embeds)
    return Z


