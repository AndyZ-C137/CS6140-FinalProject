# CF/Display.py
from typing import Callable, Dict

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from CF.ItemBasedCFFAISS import ItemBasedCFFAISS


# ---------- Formating helper ----------

def format_genres(s: object) -> str:
    if pd.isna(s) or s == "(no genres listed)":
        return "(no genres listed)"
    return str(s).replace("|", ", ")


# ---------- Top K movies the user actually rated ----------

def topKUserRated(
    user_id: int,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    K: int = 10,
) -> pd.DataFrame:
    """
    Show the top-K movies a user has rated, sorted by rating (then recency).
    """
    df = ratings.loc[ratings["userId"] == user_id, ["movieId", "rating", "timestamp"]]
    if df.empty:
        return pd.DataFrame(columns=["movieId", "title", "genres", "rating"])

    # highest ratings first, tie-break by most recent
    df = (
        df.sort_values(["rating", "timestamp"], ascending=[False, False])
          .head(K)
          .copy()
    )

    cols = [c for c in ["movieId", "title", "genres"] if c in movies.columns]
    df = df.merge(movies[cols], on="movieId", how="left")

    if "genres" in df.columns:
        df["genres"] = df["genres"].apply(format_genres)

    order = [c for c in ["movieId", "title", "genres", "rating"] if c in df.columns]
    return df[order]


# ---------- Top K recommendations from *any* CF model ----------

def topKRecommend(
    user_id: int,
    predict_fn: Callable[[int, int], float],
    uid2idx: Dict[int, int],
    idx2iid: Dict[int, int],
    R: csr_matrix,
    movies: pd.DataFrame,
    K: int = 10,
) -> pd.DataFrame:
    """
    Top-K recommended items for a given *userId*, using a CF model that looks like
    predict_fn(u_idx, i_idx) -> rating.

    If predict_fn is a bound method of an ItemBasedCFFAISS instance and that
    instance provides predict_all_for_user(...), we use a fast vectorized path.
    Otherwise we fall back to the generic per-item loop.
    """
    if user_id not in uid2idx:
        raise ValueError(f"user_id {user_id} not in training map")

    u_idx = uid2idx[user_id]

    # items already rated by user
    s, e = R.indptr[u_idx], R.indptr[u_idx + 1]
    seen = set(R.indices[s:e])

    # Try to detect FAISS model (bound method of ItemBasedCFFAISS)
    model = getattr(predict_fn, "__self__", None)

    if model is not None and hasattr(model, "predict_all_for_user"):
        preds = model.predict_all_for_user(u_idx)  # shape (n_items,)

        # push seen items to bottom
        if seen:
            preds[list(seen)] = -9999.0

        n_items = len(preds)
        if K >= n_items:
            top_idx = np.argsort(-preds)
        else:
            top_idx = np.argpartition(-preds, K)[:K]
            top_idx = top_idx[np.argsort(-preds[top_idx])]

        top_movie_ids = [idx2iid[i] for i in top_idx]
        top_scores = preds[top_idx].astype(float)
    else:
        # ---------- GENERIC FALLBACK (original behavior) ----------
        candidates = [i for i in range(R.shape[1]) if i not in seen]
        scored = [(i_idx, predict_fn(u_idx, i_idx)) for i_idx in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:K]
        top_movie_ids = [idx2iid[i] for i, _ in top]
        top_scores = [float(s) for _, s in top]

    out = pd.DataFrame(
        {
            "movieId": top_movie_ids,
            "predicted_rating": top_scores,
        }
    )

    cols = [c for c in ["movieId", "title", "genres"] if c in movies.columns]
    out = out.merge(movies[cols], on="movieId", how="left")

    if "genres" in out.columns:
        out["genres"] = out["genres"].apply(format_genres)

    order = [c for c in ["movieId", "title", "genres", "predicted_rating"] if c in out.columns]
    return out[order]

