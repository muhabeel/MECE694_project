"""Dimensionality reduction from scratch (NumPy only): PCA, Gaussian-kernel PCA and
Fisher LDA, plus a separability score for 2-D projections.

All three follow the fit / transform / fit_transform pattern on feature matrices
(n_samples, n_features). Fit on training data, then transform held-out data, e.g.
fit on session 1 and project session 2. Projections are defined up to the sign of
each component.
"""
import numpy as np


class PCA:
    """Principal component analysis via explicit covariance eigendecomposition.

    C = Xc^T Xc / (N - 1),  C V = V Lambda,  Y = Xc V_k  (Xc = X - mean).
    """

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        centred = X - self.mean_
        cov = centred.T @ centred / (len(X) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)                  # ascending
        order = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = np.clip(eigvals[order], 0, None), eigvecs[:, order]
        self.components_ = eigvecs[:, :self.n_components]       # (n_features, k)
        self.explained_variance_ = eigvals[:self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / eigvals.sum()
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class KernelPCA:
    """Kernel PCA with a Gaussian kernel K_ij = exp(-|x_i - x_j|^2 / (2 sigma^2)).

    The Gram matrix is centred in feature space,
    K~ = K - 1_N K - K 1_N + 1_N K 1_N  (1_N = N x N matrix of 1/N),
    then K~ a_k = lambda_k a_k, with a_k scaled so that lambda_k |a_k|^2 = 1.
    sigma=None uses the median pairwise distance of the training data.
    """

    def __init__(self, n_components=2, sigma=None):
        self.n_components = n_components
        self.sigma = sigma

    @staticmethod
    def _sq_dists(A, B):
        sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.maximum(sq, 0.0)

    def _kernel(self, A, B):
        return np.exp(-self._sq_dists(A, B) / (2 * self.sigma_ ** 2))

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.X_fit_ = X
        if self.sigma is None:
            d = np.sqrt(self._sq_dists(X, X))
            self.sigma_ = float(np.median(d[np.triu_indices(len(X), k=1)]))
        else:
            self.sigma_ = float(self.sigma)
        K = self._kernel(X, X)
        self.K_col_mean_ = K.mean(axis=0)                       # needed to centre new data
        self.K_mean_ = K.mean()
        Kc = K - self.K_col_mean_[None, :] - self.K_col_mean_[:, None] + self.K_mean_
        eigvals, eigvecs = np.linalg.eigh(Kc)
        order = np.argsort(eigvals)[::-1][:self.n_components]
        self.eigenvalues_ = np.clip(eigvals[order], 1e-12, None)
        self.alphas_ = eigvecs[:, order] / np.sqrt(self.eigenvalues_)   # lambda |a|^2 = 1
        return self

    def transform(self, X):
        K = self._kernel(np.asarray(X, dtype=float), self.X_fit_)      # (m, N)
        Kc = K - self.K_col_mean_[None, :] - K.mean(axis=1, keepdims=True) + self.K_mean_
        return Kc @ self.alphas_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LDA:
    """Fisher linear discriminant analysis.

    S_w = sum_c sum_{x in C_c} (x - m_c)(x - m_c)^T,  S_b = sum_c n_c (m_c - m)(m_c - m)^T,
    S_b v = lambda S_w v, solved by whitening S_w (S_w = U D U^T, W = U D^-1/2) and
    eigendecomposing W^T S_b W. At most n_classes - 1 directions carry information.
    reg adds reg * trace(S_w) / n_features to the diagonal of S_w, so a singular S_w
    (e.g. more features than samples per class) still has a solution.
    predict assigns the nearest class mean in the projected space.
    """

    def __init__(self, n_components=2, reg=1e-6):
        self.n_components = n_components
        self.reg = reg

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.mean_ = X.mean(axis=0)
        p = X.shape[1]
        S_w, S_b = np.zeros((p, p)), np.zeros((p, p))
        for c in self.classes_:
            Xc = X[y == c]
            mc = Xc.mean(axis=0)
            S_w += (Xc - mc).T @ (Xc - mc)
            S_b += len(Xc) * np.outer(mc - self.mean_, mc - self.mean_)
        S_w += self.reg * np.trace(S_w) / p * np.eye(p)
        d, U = np.linalg.eigh(S_w)
        W = U / np.sqrt(d)                                      # W^T S_w W = I
        eigvals, eigvecs = np.linalg.eigh(W.T @ S_b @ W)
        order = np.argsort(eigvals)[::-1]
        k = min(self.n_components, len(self.classes_) - 1)
        self.eigenvalues_ = eigvals[order][:k]
        self.scalings_ = W @ eigvecs[:, order[:k]]              # (n_features, k)
        self.class_means_ = np.stack([self.transform(X[y == c]).mean(axis=0)
                                      for c in self.classes_])
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.scalings_

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def predict(self, X):
        Z = self.transform(X)
        d = ((Z[:, None, :] - self.class_means_[None, :, :]) ** 2).sum(-1)
        return self.classes_[d.argmin(axis=1)]


def fisher_ratio(Z, y):
    """Class separability of a projection Z (n_samples, k): trace(S_b) / trace(S_w).
    Higher means classes are further apart relative to their spread."""
    Z, y = np.asarray(Z, dtype=float), np.asarray(y)
    m = Z.mean(axis=0)
    s_w = s_b = 0.0
    for c in np.unique(y):
        Zc = Z[y == c]
        mc = Zc.mean(axis=0)
        s_w += ((Zc - mc) ** 2).sum()
        s_b += len(Zc) * ((mc - m) ** 2).sum()
    return s_b / s_w
