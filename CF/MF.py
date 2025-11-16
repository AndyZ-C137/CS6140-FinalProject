import numpy as np


class MF:
    """
    Simple matrix factorization model-based CF using SGD.

    - Learns user/item latent factors + biases from (userId, movieId, rating) triples.
    - Exposes predict(u_idx, i_idx) with the same signature as your CF models.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 40,
        lr: float = 0.001,
        reg: float = 0.05,
        n_epochs: int = 100,
        random_state: int = 42,
    ):
        self.n_users    = n_users
        self.n_items    = n_items
        self.n_factors  = n_factors
        self.lr         = lr
        self.reg        = reg
        self.n_epochs   = n_epochs
        self.rng        = np.random.default_rng(random_state)

        # Lazily initialized
        self.P  = None  # user factors (n_users x n_factors)
        self.Q  = None  # item factors (n_items x n_factors)
        self.bu = None  # user biases
        self.bi = None  # item biases
        self.mu = 0.0   # global mean

    def fit(self, train_df, uid2idx, iid2idx):
        """
        train_df: DataFrame with columns: userId, movieId, rating
        uid2idx / iid2idx: mappings to [0..n_users-1], [0..n_items-1]
        """
        # Initialize parameters
        self.P  = 0.01 * self.rng.standard_normal((self.n_users, self.n_factors))
        self.Q  = 0.01 * self.rng.standard_normal((self.n_items, self.n_factors))
        self.bu = np.zeros(self.n_users, dtype=float)
        self.bi = np.zeros(self.n_items, dtype=float)

        # Build index triples for SGD
        user_idx = train_df["userId"].map(uid2idx).to_numpy()
        item_idx = train_df["movieId"].map(iid2idx).to_numpy()
        ratings  = train_df["rating"].to_numpy(dtype=float)

        # Global mean
        self.mu = float(ratings.mean())

        n_samples = len(ratings)
        indices = np.arange(n_samples)

        for epoch in range(self.n_epochs):
            self.rng.shuffle(indices)
            for idx in indices:
                u = user_idx[idx]
                i = item_idx[idx]
                r = ratings[idx]

                # current prediction
                pred = self._predict_raw(u, i)
                err  = r - pred

                # gradients and updates
                Pu = self.P[u].copy()
                Qi = self.Q[i].copy()

                # biases
                self.bu[u] += self.lr * (err - self.reg * self.bu[u])
                self.bi[i] += self.lr * (err - self.reg * self.bi[i])

                # latent factors
                self.P[u] += self.lr * (err * Qi - self.reg * Pu)
                self.Q[i] += self.lr * (err * Pu - self.reg * Qi)

            # (optional) you can compute train RMSE per epoch
            # and print it for monitoring

        return self

    def _predict_raw(self, u_idx: int, i_idx: int) -> float:
        """Internal prediction in latent space (no clipping)."""
        return self.mu + self.bu[u_idx] + self.bi[i_idx] + np.dot(self.P[u_idx], self.Q[i_idx])

    def predict(self, u_idx: int, i_idx: int) -> float:
        """
        Clipped to rating range [0.5, 5.0] etc.
        """
        raw = self._predict_raw(u_idx, i_idx)
        return float(np.clip(raw, 0.5, 5.0))

