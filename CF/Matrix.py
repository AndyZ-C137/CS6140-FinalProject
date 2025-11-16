# CF/Matrix.py
from typing import Tuple, Any
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
import Common.Config as C


def build_mappers(train: pd.DataFrame) -> tuple[
    dict[tuple[int, Any], int], dict[tuple[int, Any], int], dict[int, tuple[int, Any]], dict[int, tuple[int, Any]]]:
    """Map user/movie IDs to contiguous indices."""
    uid2idx = {u: i for i, u in enumerate(train["userId"].unique())}
    iid2idx = {m: i for i, m in enumerate(train["movieId"].unique())}
    idx2uid = {i: u for u, i in uid2idx.items()}
    idx2iid = {i: m for m, i in iid2idx.items()}
    return uid2idx, iid2idx, idx2uid, idx2iid


def build_sparse_matrix(
    df: pd.DataFrame,
    uid2idx: dict[int, int],
    iid2idx: dict[int, int],
) -> csr_matrix:
    """Build user–item sparse rating matrix."""
    rows = df["userId"].map(uid2idx)
    cols = df["movieId"].map(iid2idx)

    # guard against unmapped ids (shouldn't happen if df ⊆ train)
    mask = rows.notna() & cols.notna()
    if not mask.all():
        df = df.loc[mask]
        rows = rows.loc[mask]
        cols = cols.loc[mask]

    data = df["rating"].astype(np.float32)
    R = csr_matrix(
        (data, (rows.astype(int), cols.astype(int))),
        shape=(len(uid2idx), len(iid2idx)),
    )
    R.sort_indices()
    return R


# LMB: bias regularization strength
def compute_biases(train: pd.DataFrame, R: csr_matrix, lmb: float | None,) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute global, user, and item bias terms."""
    lmb = C.LMB if lmb is None else float(lmb)
    mu = float(train["rating"].mean())

    # User Bias: sum(r - mu)/(LMB + n_u)
    user_bias = np.zeros(R.shape[0], dtype=np.float32)
    for u in range(R.shape[0]):
        s, e = R.indptr[u], R.indptr[u + 1]
        n = e - s
        if n:
            user_bias[u] = np.sum(R.data[s:e] - mu) / (lmb + n)

    RT = R.T.tocsr()
    # Item bias: sum(r - mu)/(LMB + n_i)
    item_bias = np.zeros(R.shape[1], dtype=np.float32)
    for i in range(R.shape[1]):
        s, e = RT.indptr[i], RT.indptr[i + 1]
        n = e - s
        if n:
            item_bias[i] = np.sum(RT.data[s:e] - mu) / (lmb + n)

    return mu, user_bias, item_bias


def mean_center_rows(R: csr_matrix) -> Tuple[csr_matrix, np.ndarray]:
    """Mean-center each user’s ratings."""
    R_mean_center = R.copy().astype(np.float32)
    user_mean = np.zeros(R.shape[0], dtype=np.float32)
    for u in range(R.shape[0]):
        s, e = R.indptr[u], R.indptr[u + 1]
        user_mean[u] = np.mean(R.data[s:e]) if e > s else 0.0
        R_mean_center.data[s:e] -= user_mean[u]
    return R_mean_center, user_mean

