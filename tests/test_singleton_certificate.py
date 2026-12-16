# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT


import math

import numpy as np
import pytest

from bargcc.core import (
    block_perturbation_bound,
    centroid_assignment_certificate,
    fuse_blocks,
)


@pytest.mark.parametrize("kappa", [0.0, 0.1, 0.7, 1.0, 10.0])
@pytest.mark.parametrize("delta", [0.0, 0.05, 0.1, 0.2, 1.0])
def test_singleton_bound_is_zero(kappa, delta):
    assert block_perturbation_bound(
        1.0, 1, kappa, delta
    ) == 0.0


@pytest.mark.parametrize("n_available", [2, 3, 4, 6])
@pytest.mark.parametrize("delta", [0.0, 0.1, 0.2, 1.0])
def test_multiview_bound_unchanged(n_available, delta):
    radius = 2.0
    kappa = 0.7

    expected = (
        radius
        * math.sqrt(n_available)
        * min(kappa * delta, math.sqrt(2.0))
    )

    actual = block_perturbation_bound(
        radius, n_available, kappa, delta
    )

    assert actual == pytest.approx(expected)


def test_multiview_bound_saturation():
    actual = block_perturbation_bound(2.0, 3, 10.0, 1.0)
    assert actual == pytest.approx(2.0 * math.sqrt(6.0))


@pytest.mark.parametrize("dimension_balance", [False, True])
def test_singleton_fusion_score_invariance(dimension_balance):
    views = [
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([[5.0, 6.0], [7.0, 8.0]]),
    ]

    mask = np.array([
        [True, False],
        [False, True],
    ])

    scores_a = np.zeros((2, 2))
    scores_b = np.ones((2, 2))

    z_a, w_a, _ = fuse_blocks(
        views,
        mask,
        scores_a,
        kappa=0.7,
        dimension_balance=dimension_balance,
    )

    z_b, w_b, _ = fuse_blocks(
        views,
        mask,
        scores_b,
        kappa=0.7,
        dimension_balance=dimension_balance,
    )

    np.testing.assert_array_equal(z_a, z_b)
    np.testing.assert_array_equal(w_a, w_b)
    np.testing.assert_array_equal(w_a, mask.astype(float))


def test_singleton_assignment_certification():
    embeddings = np.array([[0.0, 0.0]])

    centroids = np.array([
        [0.0, 0.0],
        [2.0, 2.0],
    ])

    epsilon = block_perturbation_bound(
        1.0, 1, 0.7, 0.2
    )

    certified, gaps, assignments = (
        centroid_assignment_certificate(
            embeddings,
            centroids,
            epsilon,
        )
    )

    assert certified[0]
    assert gaps[0] > 0
    assert assignments[0] == 0


def test_centroid_tie_remains_uncertified():
    embeddings = np.array([[1.0, 0.0]])

    centroids = np.array([
        [0.0, 0.0],
        [2.0, 0.0],
    ])

    certified, gaps, _ = centroid_assignment_certificate(
        embeddings,
        centroids,
        0.0,
    )

    assert not certified[0]
    assert gaps[0] == 0.0


@pytest.mark.parametrize(
    "args",
    [
        (-1.0, 1, 0.7, 0.2),
        (1.0, 0, 0.7, 0.2),
        (1.0, 1.5, 0.7, 0.2),
        (1.0, 1, -0.7, 0.2),
        (1.0, 1, 0.7, -0.2),
        (float("inf"), 1, 0.7, 0.2),
        (float("nan"), 1, 0.7, 0.2),
        (1.0, True, 0.7, 0.2),
        (1.0, np.bool_(True), 0.7, 0.2),
    ],
)
def test_invalid_bound_inputs(args):
    with pytest.raises(ValueError):
        block_perturbation_bound(*args)
