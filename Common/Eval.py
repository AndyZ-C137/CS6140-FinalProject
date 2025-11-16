# Step 5 - Evaluation Metrics
from typing import Callable

import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, roc_auc_score
from math import sqrt
import numpy as np
import Common.Config as C

class CachedPredictor:
    def __init__(self, base_predict_fn):
        self.base_predict_fn = base_predict_fn
        self.cache = {}  # (u_idx, i_idx) -> score

    def __call__(self, u_idx: int, i_idx: int) -> float:
        key = (int(u_idx), int(i_idx))
        if key in self.cache:
            return self.cache[key]
        val = float(self.base_predict_fn(u_idx, i_idx))
        self.cache[key] = val
        return val


# ---------- Regression Metrics (RMSE, MAE, and R²) ----------
def evalRegressionMetrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:

    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return {'RMSE': np.nan, 'MAE': np.nan, 'R2': np.nan}

    return {'RMSE': sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred)}


# ---------- Ranking metrics (Precision/Recall@K, AUC) ----------
def precision_recall_at_k(
    test_df: pd.DataFrame,
    predict_fn: Callable[[int, int], float],
    uid2idx: dict[int, int],
    idx2iid: dict[int, int],
    R: csr_matrix,
    K: int,
    threshold: float,
    max_users: int,
    max_candidates: int,
) -> dict[str, float]:
    """
    Evaluate Precision@K and Recall@K for top-K recommendations.

    On large datasets, this function uses sampling:
      - at most `max_users` users
      - at most `max_candidates` candidate items per user
    """
    K = C.TOP_K if K is None else int(K)
    threshold = C.PR_THRESHOLD if threshold is None else float(threshold)
    max_users = C.MAX_USERS if max_users is None else int(max_users)
    max_candidates = C.MAX_ITEMS if max_candidates is None else int(max_candidates)

    # Ground truth positives per user
    test_pos = (
        test_df[test_df['rating'] >= threshold]
        .groupby('userId')['movieId']
        .apply(set)
        .to_dict()
    )

    # Limit #users to evaluate
    user_ids = list(test_pos.keys())
    if len(user_ids) > max_users:
        rng = np.random.default_rng(42)
        user_ids = rng.choice(user_ids, size=max_users, replace=False)

    precisions, recalls = [], []

    for u_id in user_ids:
        pos_items = test_pos[u_id]
        if u_id not in uid2idx:
            continue
        u_idx = uid2idx[u_id]

        # Exclude items user already rated
        s_u, e_u = R.indptr[u_idx], R.indptr[u_idx + 1]
        seen = set(R.indices[s_u:e_u])

        # All candidate item indices
        all_items = np.arange(R.shape[1], dtype=int)
        mask_unseen = np.ones(R.shape[1], dtype=bool)
        mask_unseen[list(seen)] = False
        candidates = all_items[mask_unseen]

        # Limit #candidates per user
        if len(candidates) > max_candidates:
            rng = np.random.default_rng(123)
            candidates = rng.choice(candidates, size=max_candidates, replace=False)

        # Score candidates
        scores = [(i_idx, predict_fn(u_idx, i_idx)) for i_idx in candidates]

        # Top-K predicted items (in item indices)
        scores.sort(key=lambda x: x[1], reverse=True)
        top_items_idx = [i for i, _ in scores[:K]]
        top_items = {idx2iid[i] for i in top_items_idx}

        # Compute precision and recall for this user
        tp = len(top_items & pos_items)
        precisions.append(tp / K)
        recalls.append(tp / len(pos_items) if pos_items else 0.0)

    return {
        f'Precision@{K}': float(np.mean(precisions)) if precisions else np.nan,
        f'Recall@{K}': float(np.mean(recalls)) if recalls else np.nan,
    }


def auc_score(
    test_df: pd.DataFrame,
    predict_fn: Callable[[int, int], float],
    uid2idx: dict[int, int],
    iid2idx: dict[int, int],
) -> dict[str, float]:
    """
    Compute global AUC for implicit-style evaluation.
    """
    y_true, y_pred = [], []
    for _, row in test_df.iterrows():
        if row["userId"] not in uid2idx or row["movieId"] not in iid2idx:
            continue
        u, i = uid2idx[row["userId"]], iid2idx[row["movieId"]]
        y_true.append(1 if row["rating"] >= 4.0 else 0)
        y_pred.append(predict_fn(u, i))
    try:
        return {"AUC": roc_auc_score(y_true, y_pred)}
    except Exception:
        return {"AUC": np.nan}


def evaluateModel(
    test_df: pd.DataFrame,
    predict_fn: Callable[[int, int], float],
    uid2idx: dict[int, int],
    iid2idx: dict[int, int],
    idx2iid: dict[int, int],
    R: csr_matrix,
    K: int,
    threshold: float,
    max_users: int,
    max_candidates: int,
) -> dict[str, float]:
    """
    Run regression metrics, PR@K (fast or all-items), and AUC.
    """
    K = C.TOP_K if K is None else int(K)
    threshold = C.PR_THRESHOLD if threshold is None else float(threshold)
    max_users = C.MAX_USERS if max_users is None else int(max_users)
    max_candidates = C.MAX_ITEMS if max_candidates is None else int(max_candidates)

    # ---- Regression metrics (RMSE/MAE/R2) ----
    preds, gold = [], []
    for _, row in test_df.iterrows():
        if row["userId"] not in uid2idx or row["movieId"] not in iid2idx:
            continue
        u, i = uid2idx[row["userId"]], iid2idx[row["movieId"]]
        preds.append(predict_fn(u, i))
        gold.append(float(row["rating"]))


    results = evalRegressionMetrics(gold, preds)

    # ---- Precision/Recall@K ----
    results.update(precision_recall_at_k(test_df, predict_fn, uid2idx, idx2iid, R, K, threshold,
                                         max_users, max_candidates))

    # ---------- NDCG @ K ----------
    results.update(ndcg_at_k(test_df, predict_fn, uid2idx, idx2iid, R, K, threshold, max_users, max_candidates))

    # ---- AUC ----,
    results.update(auc_score(test_df, predict_fn, uid2idx, iid2idx))

    return results


def ndcg_at_k(
    test_df: pd.DataFrame,
    predict_fn: Callable[[int, int], float],
    uid2idx: dict[int, int],
    idx2iid: dict[int, int],
    R: csr_matrix,
    K: int,
    threshold: float,
    max_users: int,
    max_candidates: int,
) -> dict[str, float]:
    """
    Compute NDCG@K over a sample of users.

    - Reuses the same sampling logic as precision_recall_at_k
    - threshold: rating >= threshold is considered "relevant" (gain = 1), others 0
    """
    K = C.TOP_K if K is None else int(K)
    threshold = C.PR_THRESHOLD if threshold is None else float(threshold)
    max_users = C.MAX_USERS if max_users is None else int(max_users)
    max_candidates = C.MAX_ITEMS if max_candidates is None else int(max_candidates)

    # Relevant items per user (liked movies)
    test_pos = (
        test_df[test_df["rating"] >= threshold]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    # Limit #users
    user_ids = list(test_pos.keys())
    if len(user_ids) > max_users:
        rng_users = np.random.default_rng(42)
        user_ids = rng_users.choice(user_ids, size=max_users, replace=False)

    ndcgs: list[float] = []

    all_items = np.arange(R.shape[1], dtype=int)

    for u_id in user_ids:
        pos_items = test_pos[u_id]
        if not pos_items:
            continue
        if u_id not in uid2idx:
            continue

        u_idx = uid2idx[u_id]

        # items already rated by user
        s_u, e_u = R.indptr[u_idx], R.indptr[u_idx + 1]
        seen = set(R.indices[s_u:e_u])

        # candidate set = unseen items
        mask_unseen = np.ones(R.shape[1], dtype=bool)
        if seen:
            mask_unseen[list(seen)] = False
        candidates = all_items[mask_unseen]

        if len(candidates) == 0:
            continue

        # sample candidates if needed
        if len(candidates) > max_candidates:
            rng = np.random.default_rng(123)
            candidates = rng.choice(candidates, size=max_candidates, replace=False)

        # score candidates
        scores = np.empty(len(candidates), dtype=float)
        for idx, i_idx in enumerate(candidates):
            scores[idx] = float(predict_fn(u_idx, i_idx))

        # sort by score desc
        order = np.argsort(-scores)
        ranked_candidates = candidates[order]

        # take top-K for NDCG
        top_k = ranked_candidates[:K]
        # relevance vector: 1 if item is relevant in test, else 0
        rel = np.array(
            [1.0 if idx2iid[i_idx] in pos_items else 0.0 for i_idx in top_k],
            dtype=float,
        )

        if rel.size == 0:
            continue

        # DCG
        discounts = 1.0 / np.log2(np.arange(2, 2 + len(rel)))
        dcg = float(np.sum(rel * discounts))

        # IDCG: ideal ranking = all relevant items at the top (up to K)
        ideal_len = min(len(pos_items), K)
        if ideal_len == 0:
            continue

        # we can reuse the first ideal_len discounts
        idcg = float(np.sum(discounts[:ideal_len]))  # since rel = 1 for those

        if idcg == 0.0:
            continue

        ndcgs.append(dcg / idcg)

    return {f"NDCG@{K}": float(np.mean(ndcgs)) if ndcgs else np.nan}


