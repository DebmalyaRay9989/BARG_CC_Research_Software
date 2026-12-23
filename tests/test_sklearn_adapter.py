# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from bargcc import BARGCCTransformer, BARGCCKMeans
from bargcc.sklearn_adapter import (
    BARGCCSklearnTransformer,
    BARGCCSklearnKMeans,
)


@pytest.mark.parametrize("sizes", [(6,), (2, 4), (1, 2, 3)])
@pytest.mark.parametrize("seed", [11, 23, 37, 47, 59])
@pytest.mark.parametrize("normalize", [False, True])
def test_equivalence(sizes, seed, normalize):
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(size=(48, 6)), rng.normal(size=(17, 6))

    def pack(A):
        return np.split(A, np.cumsum(sizes)[:-1], axis=1), np.ones(
            (len(A), len(sizes)), dtype=bool
        )

    kw = dict(row_normalize=normalize, dimension_balance=True)
    t = BARGCCSklearnTransformer(view_sizes=sizes, **kw).fit(X)
    ref = BARGCCTransformer(**kw).fit(pack(X))
    np.testing.assert_array_equal(t.transform(Y), ref.transform(pack(Y)))
    c = BARGCCSklearnKMeans(view_sizes=sizes, random_state=seed, **kw).fit(X)
    r = BARGCCKMeans(random_state=seed, **kw).fit(pack(X))
    np.testing.assert_array_equal(c.labels_, r.labels_)
    np.testing.assert_array_equal(c.cluster_centers_, r.cluster_centers_)
    np.testing.assert_array_equal(c.predict(Y), r.predict(pack(Y)))
    np.testing.assert_array_equal(c.transform(Y), r.transform(pack(Y)))


@pytest.mark.parametrize(
    "cls", [BARGCCSklearnTransformer, BARGCCSklearnKMeans]
)
def test_pipeline(cls):
    X = np.random.default_rng(11).normal(size=(30, 6))
    model = make_pipeline(StandardScaler(), clone(cls())).fit(X)
    np.testing.assert_equal(model.transform(X).shape[0], len(X))
    with pytest.raises(ValueError):
        model.transform(X[:, :3])


@pytest.mark.parametrize(
    "cls", [BARGCCSklearnTransformer, BARGCCSklearnKMeans]
)
def test_validation(cls):
    from sklearn.exceptions import NotFittedError

    X = np.random.default_rng(42).normal(size=(30, 6))
    with pytest.raises(NotFittedError):
        cls().transform(X)
    model = cls().fit(X)
    for bad in (
        X[:, :2],
        X.ravel(),
        np.full_like(X, np.nan),
        np.full_like(X, np.inf),
    ):
        with pytest.raises(ValueError):
            model.transform(bad)
    with pytest.raises(ValueError):
        cls(view_sizes=(2, 2)).fit(X)
    np.testing.assert_array_equal(
        model.transform(X), cls(view_sizes=(6,)).fit(X).transform(X)
    )


def test_grid_search():
    from sklearn.model_selection import GridSearchCV
    from sklearn.linear_model import LogisticRegression

    X = np.random.default_rng(42).normal(size=(60, 6))
    y = np.arange(60) % 2
    pipe = make_pipeline(BARGCCSklearnTransformer(), LogisticRegression())
    search = GridSearchCV(
        pipe,
        {"bargccsklearntransformer__row_normalize": [False, True]},
        cv=3,
        error_score="raise",
    )
    search.fit(X, y)
    np.testing.assert_equal(len(search.predict(X)), len(X))
