# TrainContentBest.py
"""
Train content-based models using fixed best params (no grid search):
- GradientBoostingRegressor + FeatureExtractor
- ContentEmbeddingNet on the same feature space
- Save pipeline, embeddings, and NN weights

Run:
    python TrainContentBest.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor

from Experiment import prepare_content_data, make_base_feature_extractor  # reuse your helpers
from CB.ContentNN import train_content_embedding_net, compute_embeddings


def get_models_dir() -> Path:
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    return models_dir


def build_fixed_gb_pipeline():
    """
    Build a GB + FeatureExtractor pipeline with your best params:

    Best GB params from your notes:
        features__include_actors: False
        features__include_directors: False
        features__include_overview: False
        model__learning_rate: 0.1
        model__max_depth: 3
        model__n_estimators: 100
    """
    fx = make_base_feature_extractor()

    # Apply best feature flags
    fx.include_actors = False
    fx.include_directors = False
    fx.include_overview = False
    # (genres + numeric stay True from make_base_feature_extractor)

    gb = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
    )

    pipe = Pipeline([
        ("features", fx),
        ("model", gb),
    ])
    return pipe


def main():
    models_dir = get_models_dir()

    # -----------------------------
    # 1) Load movie-level data
    # -----------------------------
    X_df, y, movies = prepare_content_data()
    # y is ml_rating_norm (0–1), movies has movieId & metadata

    # -----------------------------
    # 2) Train GB pipeline on ALL data
    # -----------------------------
    pipe = build_fixed_gb_pipeline()
    print("\n[GB] Training fixed-params GradientBoostingRegressor on all movies...")
    pipe.fit(X_df, y)
    print("[GB] Done.")

    gb_path = models_dir / "content_gb_fixed.pkl"
    joblib.dump(pipe, gb_path)
    print(f"[SAVE] Saved GB content pipeline to {gb_path}")

    # Extract the *fitted* FeatureExtractor to reuse for the NN
    best_fx = pipe.named_steps["features"]

    # -----------------------------
    # 3) Build feature matrix for NN
    # -----------------------------
    print("\n[NN] Building feature matrix using fitted FeatureExtractor...")
    X_all = best_fx.transform(movies)

    try:
        import scipy.sparse as sp
        if sp.issparse(X_all):
            X_all = X_all.toarray()
    except ImportError:
        X_all = np.asarray(X_all)

    y_all = movies["ml_rating_norm"].to_numpy()

    # -----------------------------
    # 4) Train ContentEmbeddingNet
    # -----------------------------
    print("[NN] Training ContentEmbeddingNet on fixed feature space...")
    model_nn = train_content_embedding_net(
        X_train=X_all,
        y_train=y_all,
        hidden_dims=(256, 64),
        dropout=0.1,
        batch_size=1024,
        lr=1e-3,
        epochs=20,
    )
    print("[NN] Done training ContentEmbeddingNet.")

    # -----------------------------
    # 5) Compute and save embeddings
    # -----------------------------
    print("[NN] Computing movie embeddings...")
    Z = compute_embeddings(model_nn, X_all)  # shape: (n_movies, emb_dim)

    emb_path = models_dir / "content_Z.npy"
    ids_path = models_dir / "content_movie_ids.npy"

    np.save(emb_path, Z)
    np.save(ids_path, movies["movieId"].to_numpy())
    print(f"[SAVE] Saved embeddings to {emb_path}")
    print(f"[SAVE] Saved movieIds to {ids_path}")

    # -----------------------------
    # 6) Save NN weights
    # -----------------------------
    try:
        import torch
        nn_path = models_dir / "content_embedding_net.pt"
        torch.save(model_nn.state_dict(), nn_path)
        print(f"[SAVE] Saved ContentEmbeddingNet weights to {nn_path}")
    except ImportError:
        print("[WARN] torch not available when saving; NN weights not saved.")

    print("\n[DONE] Fixed-params GB + embeddings training finished.")


if __name__ == "__main__":
    main()
