from CF.MatrixFactorization import MatrixFactorization

n_users = len(uid2idx)
n_items = len(iid2idx)

mf = MatrixFactorization(
    n_users=n_users,
    n_items=n_items,
    n_factors=40,
    lr=0.01,
    reg=0.05,
    n_epochs=5,   # start small
)

mf.fit(train, uid2idx, iid2idx)
