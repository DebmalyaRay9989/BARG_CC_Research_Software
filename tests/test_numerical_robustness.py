# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

from bargcc.core import centroid_assignment_certificate


@pytest.mark.parametrize(
    "scale",
    [
        1e-200,
        1e-150,
        1e-100,
        1e-10,
        1.0,
        1e10,
        1e100,
        1e150,
        1e200,
    ],
)
def test_centroid_scale_robustness(scale):
    x = np.array([[0.0]])

    centroids = np.array([
        [2.0 * scale],
        [scale],
    ])

    certified, gap, labels = (
        centroid_assignment_certificate(
            x, centroids, 0.0
        )
    )

    assert labels[0] == 1
    assert np.isfinite(gap[0])
    assert gap[0] == pytest.approx(
        scale, rel=1e-12, abs=0.0
    )
    assert certified[0]


def test_nonrepresentable_distance():
    x = np.array([[1e308]])

    centroids = np.array([
        [-1e308],
        [0.0],
    ])

    with pytest.raises(ValueError):
        centroid_assignment_certificate(
            x, centroids, 0.0
        )


def test_strict_certificate_boundary():
    x = np.array([[0.0]])
    centroids = np.array([[1.0], [3.0]])

    certified, gap, labels = (
        centroid_assignment_certificate(
            x, centroids, 1.0
        )
    )

    assert gap[0] == 2.0
    assert labels[0] == 0
    assert not certified[0]
