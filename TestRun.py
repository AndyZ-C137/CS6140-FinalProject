# CF/Experiment_MF_TwoTower.py

from pathlib import Path
import numpy as np

from Common.Data import load_movielens, train_test_split
from CF.Matrix import build_mappers, build_sparse_matrix
import Common.Config as C

from CF.MatrixFactorization import MatrixFactorization
from CF.TwoTower import TwoTowerCF

def main():
    # ----------------------------
    # 1) Load + split data
    # ----------------------------
    ratings, movies = load_movielens()
    train, test = train_test_split(ratings, movies)

    # ----------------------------
    # 2) Build mappers + matrix
    # ----------------------------
    uid2idx, iid2idx, idx2uid, idx2iid = build_mappers(train)
    R = build_sparse_matrix(train, uid2idx, iid2idx)
    n_users, n_items = R.shape

    print(f"Train shape: {train.shape}")
    print(f"Test shape:  {test.shape}")
    print(f"n_users={n_users}, n_items={n_items}")

    # ----------------------------
    # 3) Train MF (rating regression)
    # ----------------------------
    mf = MatrixFactorization(
        n_users=n_users,
        n_items=n_items,
        n_factors=80,
        lr=0.002,
        reg=0.02,
        n_epochs=15,
        batch_size=4096,
        loss_type="mse",        # keep it simple for now
        device="cpu",
    )

    print("\n=== Training MF (MSE) ===")
    mf.fit(train, uid2idx, iid2idx)

    # quick sanity check
    some_user_raw = train["userId"].iloc[0]
    some_item_raw = train["movieId"].iloc[0]
    u_idx = uid2idx[some_user_raw]
    i_idx = iid2idx[some_item_raw]
    print(
        f"MF predict(u={some_user_raw}, i={some_item_raw}) "
        f"= {mf.predict(u_idx, i_idx):.3f}"
    )

    # ----------------------------
    # 4) Train TwoTower
    # ----------------------------
    two_tower = TwoTowerCF(
        n_users=n_users,
        n_items=n_items,
        dim=64,
        lr=5e-3,
        reg=0.0,
        n_epochs=5,
        batch_size=2048,
        device="cpu",
        model_type="mlp",       # or "dot"
        loss_type="bpr",        # "mse", "bpr", or "inbatch"
        min_pos_rating=4.0,
    )

    print("\n=== Training TwoTower (BPR) ===")
    two_tower.fit(train, uid2idx, iid2idx)

    print(
        f"TwoTower predict(u={some_user_raw}, i={some_item_raw}) "
        f"= {two_tower.predict(u_idx, i_idx):.3f}"
    )

    # ----------------------------
    # 5) Check vector predictions for one user
    # ----------------------------
    print("\nChecking predict_all_for_user consistency...")
    mf_scores = mf.predict_all_for_user(u_idx)           # (n_items,)
    tt_scores = two_tower.predict_all_for_user(u_idx)    # (n_items,)

    print(f"MF scores shape:       {mf_scores.shape}")
    print(f"TwoTower scores shape: {tt_scores.shape}")
    print("MF scores sample:", mf_scores[:5])
    print("TT scores sample:", tt_scores[:5])

if __name__ == "__main__":
    main()
