# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from bargcc import (
    CentroidAuditor,
    storage_error_bounds
)


def make_index(centers):
    centers = np.ascontiguousarray(
        centers, dtype=np.float32
    )
    index = faiss.IndexFlatL2(centers.shape[1])
    index.add(centers)
    return index


def test_faiss_reconstruction():
    centers = np.array([
        [0., 0.],
        [2., 2.],
        [5., 5.]
    ], dtype=np.float32)

    auditor = CentroidAuditor.from_faiss(
        make_index(centers)
    )

    np.testing.assert_array_equal(
        auditor.centroids, centers
    )


def test_faiss_certification_agreement():
    centers = np.array([
        [0., 0.],
        [2., 2.],
        [5., 5.]
    ], dtype=np.float32)

    x = np.array([
        [0.1, 0.2],
        [2.1, 2.2],
        [5.1, 5.2]
    ], dtype=np.float32)

    index = make_index(centers)
    auditor = CentroidAuditor.from_faiss(index)

    flags, labels = auditor.certify(x, 0.01)
    exact, reference = auditor.certify(
        x, 0.01, use_filter=False
    )

    _, retrieved = index.search(x, 1)

    assert flags.all()
    np.testing.assert_array_equal(flags, exact)
    np.testing.assert_array_equal(labels, reference)
    np.testing.assert_array_equal(
        labels, retrieved[:, 0]
    )


def test_faiss_snapshot():
    index = make_index([[0., 0.], [2., 2.]])

    auditor = CentroidAuditor.from_faiss(index)

    index.add(
        np.array([[5., 5.]], dtype=np.float32)
    )

    assert len(auditor.centroids) == 2
    assert index.ntotal == 3


@pytest.mark.parametrize("count", [0, 1])
def test_insufficient_centers(count):
    index = faiss.IndexFlatL2(2)

    if count:
        index.add(
            np.zeros((count, 2), dtype=np.float32)
        )

    with pytest.raises(ValueError):
        CentroidAuditor.from_faiss(index)


def test_reject_inner_product():
    index = faiss.IndexFlatIP(2)

    with pytest.raises(TypeError):
        CentroidAuditor.from_faiss(index)


def test_reject_approximate_index():
    index = faiss.IndexHNSWFlat(2, 8)

    with pytest.raises(TypeError):
        CentroidAuditor.from_faiss(index)


def test_exact_boundary():
    index = make_index([[0.], [2.]])
    auditor = CentroidAuditor.from_faiss(index)

    flags, labels = auditor.certify(
        [[1.]], 0.
    )

    assert not flags[0]
    assert labels[0] == 0


def test_float32_storage_label_flip():
    index = make_index([
        [0., 0.],
        [2., 2.]
    ])

    auditor = CentroidAuditor.from_faiss(index)

    original = np.array([[
        1. + 3 * 2.**-26,
        1. - 2.**-24 + 3 * 2.**-27
    ]], dtype=np.float64)

    stored = original.astype(np.float32)

    bounds = storage_error_bounds(
        original, stored
    )

    _, original_labels = auditor.certify(
        original, 0., use_filter=False
    )

    flags, stored_labels = auditor.certify(
        stored, bounds
    )

    assert original_labels[0] == 1
    assert stored_labels[0] == 0
    assert not flags[0]
