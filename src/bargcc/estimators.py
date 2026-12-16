# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""scikit-learn-style convenience wrappers, not learned reliability estimators."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, ClusterMixin
from sklearn.cluster import KMeans
from .core import fuse_blocks


class BARGCCTransformer(TransformerMixin, BaseEstimator):
    """Pass X=(views, availability[, scores]); never learns quality scores.

    Consistent feature transforms/scalers must be fitted upstream on training
    data only. The gate is deterministic for supplied scores and masks.
    """
    def __init__(self, kappa=0.0, rho=None, dimension_balance=False, row_normalize=False):
        self.kappa = kappa
        self.rho = rho
        self.dimension_balance = dimension_balance
        self.row_normalize = row_normalize

    def fit(self, X, y=None):
        self.transform(X)
        return self

    def transform(self, X):
        if not isinstance(X, (list, tuple)) or len(X) not in (2,3):
            raise ValueError("X must be (views, availability[, scores])")
        views, availability = X[:2]
        scores = X[2] if len(X)==3 else None
        return fuse_blocks(views, availability, scores, kappa=self.kappa,
            rho=self.rho, dimension_balance=self.dimension_balance,
            row_normalize=self.row_normalize)[0]


class BARGCCKMeans(ClusterMixin, BaseEstimator):
    """Fit K-means on training-only fused blocks, then predict held-out rows."""
    def __init__(self, n_clusters=4, kappa=0.0, rho=None, dimension_balance=False,
                 row_normalize=False, random_state=0, n_init=10):
        self.n_clusters=n_clusters
        self.kappa=kappa
        self.rho=rho
        self.dimension_balance=dimension_balance
        self.row_normalize=row_normalize
        self.random_state=random_state
        self.n_init=n_init

    def _transformer(self):
        return BARGCCTransformer(self.kappa,self.rho,self.dimension_balance,self.row_normalize)

    def fit(self, X, y=None):
        self.transformer_ = self._transformer()
        z = self.transformer_.fit_transform(X)
        self.model_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=self.n_init)
        self.model_.fit(z)
        self.cluster_centers_ = self.model_.cluster_centers_
        self.labels_ = self.model_.labels_
        return self

    def predict(self, X):
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(self, "model_")
        return self.model_.predict(self.transformer_.transform(X))

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def transform(self, X):
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(self, "transformer_")
        return self.transformer_.transform(X)
