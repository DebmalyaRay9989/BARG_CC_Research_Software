# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT
"""Array interoperability; all views available, no inferred quality scores."""

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

try:
    from sklearn.utils.validation import validate_data
except ImportError:

    def validate_data(estimator, X, **kwargs):
        return estimator._validate_data(X, **kwargs)


from .estimators import BARGCCTransformer, BARGCCKMeans


def structured(X, view_sizes):
    if view_sizes is None:
        views = [X]
    else:
        if (
            len(view_sizes) == 0
            or any(
                not isinstance(s, (int, np.integer)) or s <= 0
                for s in view_sizes
            )
            or sum(view_sizes) != X.shape[1]
        ):
            raise ValueError(
                "view_sizes must partition all features into positive widths"
            )
        views = np.split(X, np.cumsum(view_sizes)[:-1], axis=1)
    return views, np.ones((X.shape[0], len(views)), dtype=bool)


class BARGCCSklearnTransformer(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        *,
        view_sizes=None,
        kappa=0.0,
        rho=None,
        dimension_balance=False,
        row_normalize=False,
    ):
        self.view_sizes = view_sizes
        self.kappa = kappa
        self.rho = rho
        self.dimension_balance = dimension_balance
        self.row_normalize = row_normalize

    def fit(self, X, y=None):
        X = validate_data(self, X, reset=True, dtype="numeric")
        self.delegate_ = BARGCCTransformer(
            self.kappa, self.rho, self.dimension_balance, self.row_normalize
        ).fit(structured(X, self.view_sizes))
        return self

    def transform(self, X):
        check_is_fitted(self, "delegate_")
        X = validate_data(self, X, reset=False, dtype="numeric")
        return self.delegate_.transform(structured(X, self.view_sizes))


class BARGCCSklearnKMeans(ClusterMixin, TransformerMixin, BaseEstimator):
    def __init__(
        self,
        n_clusters=4,
        *,
        view_sizes=None,
        kappa=0.0,
        rho=None,
        dimension_balance=False,
        row_normalize=False,
        random_state=0,
        n_init=10,
    ):
        self.n_clusters = n_clusters
        self.view_sizes = view_sizes
        self.kappa = kappa
        self.rho = rho
        self.dimension_balance = dimension_balance
        self.row_normalize = row_normalize
        self.random_state = random_state
        self.n_init = n_init

    def fit(self, X, y=None):
        X = validate_data(self, X, reset=True, dtype="numeric")
        self.delegate_ = BARGCCKMeans(
            self.n_clusters,
            self.kappa,
            self.rho,
            self.dimension_balance,
            self.row_normalize,
            self.random_state,
            self.n_init,
        ).fit(structured(X, self.view_sizes))
        self.labels_ = self.delegate_.labels_
        self.cluster_centers_ = self.delegate_.cluster_centers_
        return self

    def predict(self, X):
        check_is_fitted(self, "delegate_")
        X = validate_data(self, X, reset=False, dtype="numeric")
        return self.delegate_.predict(structured(X, self.view_sizes))

    def transform(self, X):
        check_is_fitted(self, "delegate_")
        X = validate_data(self, X, reset=False, dtype="numeric")
        return self.delegate_.transform(structured(X, self.view_sizes))
