"""
Content-based model experiments.

Usage:
    - Adjust MODELS_TO_RUN to choose which models to run.
    - Run this file as a script.
"""

from __future__ import annotations

from typing import Dict, Tuple, Any, List

import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from CB.ContentNN import train_content_embedding_net, compute_embeddings
from Common.Data import load_movielens
from CB.Features import FeatureExtractor

from pathlib import Path
import joblib

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

# Which models to run; add or remove as you like
#   "ridge"   : Ridge regression + FeatureExtractor + grid search
#   "gb"      : GradientBoostingRegressor + FeatureExtractor + grid search
#   "nn"      : PyTorch ContentEmbeddingNet on best feature config
MODELS_TO_RUN: List[str] = ["ridge", "gb", "nn"]

MODELS_DIR = Path("../models")
MODELS_DIR.mkdir(exist_ok=True)


# -------------------------------------------------------------------
# Data preparation
# -------------------------------------------------------------------

def prepare_content_data():
    """
    Load MovieLens+IMDb merged movies, build content target.

    Returns
    -------
    X_df : pd.DataFrame
        Movies dataframe (metadata) to be fed to FeatureExtractor.
    y : np.ndarray, shape (n_movies,)
        Normalized MovieLens average rating (0–1).
    movies : pd.DataFrame
        Same as X_df (for clarity / re-use).
    """
    ratings, movies = load_movielens(ratings_csv="../data/movielens/ratings.csv",
                                     movies_csv="../processed_movies_with_overview.csv")
    movies = movies.copy()

    # Build normalized ML rating
    movies["ml_rating_norm"] = movies["avg_rating_ml"] / 5.0

    # Keep only movies that actually have a MovieLens rating
    mask = movies["ml_rating_norm"].notna()
    dropped = (~mask).sum()
    print(f"[prepare_content_data] Dropping {dropped} movies with no ML rating")

    movies = movies.loc[mask].reset_index(drop=True)
    X_df = movies
    y = movies["ml_rating_norm"].to_numpy()

    return X_df, y, movies


def make_base_feature_extractor() -> FeatureExtractor:
    """
    Base FeatureExtractor configuration. You can tweak this in one place.
    """
    return FeatureExtractor(
        include_genres=True,
        include_numeric=True,
        include_overview=True,
        include_directors=True,
        include_actors=True,
        overview_max_features=5000,
        overview_min_df=5,
        overview_ngram_range=(1, 2),
        directors_max_features=2000,
        directors_min_df=1,
        actors_max_features=5000,
        actors_min_df=1,
    )


# -------------------------------------------------------------------
# Sklearn models (Ridge / GB) + grid search
# -------------------------------------------------------------------

def build_model_and_grid(model_name: str) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Given a model name, return (pipeline, param_grid) for GridSearchCV.
    """
    base_fx = make_base_feature_extractor()

    if model_name == "ridge":
        pipe = Pipeline([
            ("features", base_fx),
            ("model", Ridge()),
        ])
        # In build_model_and_grid, for ridge
        param_grid = {
            # freeze feature choices based on your earlier best run
            "features__include_overview": [True, False],
            "features__include_directors": [True, False],
            "features__include_actors": [True, False],
            "features__overview_max_features": [3000, 8000],
            "features__overview_ngram_range": [(1, 1), (1, 2)],

            # only tune alpha
            "model__alpha": [0.1, 1.0, 10.0],
        }

    elif model_name == "gb":
        pipe = Pipeline([
            ("features", base_fx),
            ("model", GradientBoostingRegressor(random_state=42)),
        ])
        param_grid = {
            "features__include_overview": [True, False],
            "features__include_directors": [True, False],
            "features__include_actors": [True, False],
            "model__n_estimators": [300],
            "model__max_depth": [2, 3],
            "model__learning_rate": [0.1, 0.05],
        }

    else:
        raise ValueError(f"Unknown sklearn model: {model_name}")

    return pipe, param_grid


def run_sklearn_model(
    model_name: str,
    X_df,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Run a sklearn model with grid search on the content task.

    Returns
    -------
    best_estimator : Pipeline
        The best pipeline from GridSearchCV.
    metrics : dict
        Contains validation RMSE and CV MSE.
    """
    print(f"\n=== Running sklearn model: {model_name} ===")

    X_train_df, X_val_df, y_train, y_val = train_test_split(
        X_df, y, test_size=test_size, random_state=random_state
    )

    pipe, param_grid = build_model_and_grid(model_name)

    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="neg_mean_squared_error",
        cv=3,
        n_jobs=-1,
        verbose=2,
    )
    gs.fit(X_train_df, y_train)

    print(f"[{model_name}] Best params:", gs.best_params_)
    print(f"[{model_name}] Best CV MSE:", -gs.best_score_)

    best_est = gs.best_estimator_

    joblib.dump(best_est, MODELS_DIR / "content_gb.pkl")
    print("[SAVE] Saved GB content model to models/content_gb.pkl")

    y_val_pred = best_est.predict(X_val_df)
    mse_val= mean_squared_error(y_val, y_val_pred)
    rmse_val = mse_val ** 0.5
    print(f"[{model_name}] Validation RMSE: {rmse_val:.4f}")

    metrics = {
        "cv_mse": float(-gs.best_score_),
        "rmse_val": float(rmse_val),
    }

    return best_est, metrics


# -------------------------------------------------------------------
# PyTorch content NN on best feature extractor
# -------------------------------------------------------------------

def run_content_nn(best_fx: FeatureExtractor, movies, y_all: np.ndarray):
    """
    Train ContentEmbeddingNet on the feature space defined by best_fx.

    Returns
    -------
    model_nn : ContentEmbeddingNet
    Z : np.ndarray, shape (n_movies, embedding_dim)
    """
    print("\n=== Training ContentEmbeddingNet on best feature config ===")

    # Fit the feature extractor on all movies and get full feature matrix
    X_all = best_fx.fit_transform(movies)  # may be sparse
    try:
        import scipy.sparse as sp
        if sp.issparse(X_all):
            X_all = X_all.toarray()
    except ImportError:
        X_all = np.asarray(X_all)

    model_nn = train_content_embedding_net(
        X_train=X_all,
        y_train=y_all,
        hidden_dims=(256, 64),
        dropout=0.1,
        batch_size=1024,
        lr=1e-3,
        epochs=20,
    )

    Z = compute_embeddings(model_nn, X_all)
    # print(f'Embeddings shape: {Z.shape}')

    return model_nn, Z


# -------------------------------------------------------------------
# Main orchestration
# -------------------------------------------------------------------

def main():
    # 1) Prepare data
    X_df, y, movies = prepare_content_data()

    # 2) Run sklearn models (Ridge / GB / etc.)
    best_fx = None
    best_rmse = None
    all_metrics: Dict[str, Dict[str, float]] = {}

    for name in MODELS_TO_RUN:
        if name in ("gb"):
            best_est, metrics = run_sklearn_model(name, X_df, y)
            all_metrics[name] = metrics

            # Track the best FeatureExtractor by validation RMSE
            fx = best_est.named_steps["features"]
            rmse_val = metrics["rmse_val"]

            if (best_rmse is None) or (rmse_val < best_rmse):
                best_rmse = rmse_val
                best_fx = fx

    # 3) Train NN if requested
    if "nn" in MODELS_TO_RUN:
        if best_fx is None:
            # If no sklearn model was run, fall back to a base FeatureExtractor
            print("\n[NN] No sklearn model run; falling back to base FeatureExtractor.")
            best_fx = make_base_feature_extractor()

        y_all = movies["ml_rating_norm"].to_numpy()
        model_nn, Z = run_content_nn(best_fx, movies, y_all)

        np.save("content_Z.npy", Z)
        np.save("content_movie_ids.npy", movies["movieId"].to_numpy())

    print("\n=== Summary of sklearn content models ===")
    for name, m in all_metrics.items():
        print(f"{name}: RMSE_val={m['rmse_val']:.4f}, CV_MSE={m['cv_mse']:.4f}")


if __name__ == "__main__":
    main()

# param_grid = {
#     "features__include_overview": [True, False],
#     "features__include_directors": [True, False],
#     "features__include_actors": [True, False],
#     "features__overview_max_features": [3000, 8000],
#     "features__overview_ngram_range": [(1, 1), (1, 2)],
#     "model__alpha": [0.1, 1.0, 10.0],
# }

# [ridge] Best params: {'features__include_actors': True, 'features__include_directors': False, 'features__include_overview': True, 'features__overview_max_features': 8000, 'features__overview_ngram_range': (1, 2), 'model__alpha': 10.0}
# [ridge] Best CV MSE: 0.019813191259646177
# [ridge] Validation RMSE: 0.1342



# param_grid = {
#             "features__include_overview": [True, False],
#             "features__include_directors": [True, False],
#             "features__include_actors": [True, False],
#             "model__n_estimators": [100],
#             "model__max_depth": [2, 3],
#             "model__learning_rate": [0.05],
# }

# [gb] Best params: {'features__include_actors': False, 'features__include_directors': False, 'features__include_overview': False, 'model__learning_rate': 0.05, 'model__max_depth': 3, 'model__n_estimators': 100}
# [gb] Best CV MSE: 0.019618058831527157
# [gb] Validation RMSE: 0.1323


# param_grid = {
#             "features__include_overview": [True, False],
#             "features__include_directors": [True, False],
#             "features__include_actors": [True, False],
#             "model__n_estimators": [100],
#             "model__max_depth": [2, 3],
#             "model__learning_rate": [0.1],
#         }
# [gb] Best params: {'features__include_actors': False, 'features__include_directors': False, 'features__include_overview': False, 'model__learning_rate': 0.1, 'model__max_depth': 3, 'model__n_estimators': 100}
# [gb] Best CV MSE: 0.01958084603217461
# [gb] Validation RMSE: 0.1315

#
# param_grid = {
#             "features__include_overview": [True, False],
#             "features__include_directors": [True, False],
#             "features__include_actors": [True, False],
#             "model__n_estimators": [300],
#             "model__max_depth": [2, 3],
#             "model__learning_rate": [0.1, 0.05],
#         }