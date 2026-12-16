# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

from fractions import Fraction

import numpy as np
import pytest

from bargcc.exact import exact_centroid_assignment_certificate as exact


@pytest.mark.parametrize('scale', [1e-200, 1e-150, 1., 1e150, 1e200, np.nextafter(0., 1.)])
def test_scale(scale):
    cert, idx = exact([[0]], [[2*scale], [scale]], 0.)
    assert bool(cert[0]) and idx[0] == 1


@pytest.mark.parametrize('eps,expected', [(np.nextafter(1.,0.),True), (1.,False), (np.nextafter(1.,2.),False)])
def test_strict_boundary(eps, expected):
    cert, idx = exact([[0]], [[1], [3]], eps)
    assert bool(cert[0]) == expected and idx[0] == 0


def test_rounding_counterexample():
    cert, idx = exact([[2.**-54]], [[0.], [1.]], np.nextafter(.5,0.))
    assert not cert[0] and idx[0] == 0


def test_tie_and_batch():
    cert, idx = exact([[1.], [0.], [2.]], [[0.], [2.]], [0., .9, 1.])
    np.testing.assert_array_equal(cert, [False, True, False])
    np.testing.assert_array_equal(idx, [0,0,1])


def test_duplicate_centers():
    cert, idx = exact([[1.,2.]], [[1.,2.], [1.,2.], [4.,5.]], 0.)
    assert not cert[0] and idx[0] == 0


def test_nonrepresentable_float_distance():
    cert, idx = exact([[1e308]], [[-1e308], [0.]], 0.)
    assert cert[0] and idx[0] == 1


@pytest.mark.parametrize('x,c,e', [([], [[0],[1]],0), ([[0]], [[0]],0), ([[0,1]], [[0],[1]],0), ([[float('nan')]], [[0],[1]],0), ([[0]], [[0],[1]],-1), ([[0]], [[0],[1]],float('inf')), ([[0]], [[0],[1]],[0,1]), ([[]],[[],[]],0)])
def test_invalid(x,c,e):
    with pytest.raises(ValueError):
        exact(x,c,e)


def test_independent_1d_reference():
    rng = np.random.default_rng(72)
    c = rng.normal(size=(5,1))
    x = rng.normal(size=(100,1))
    e = rng.uniform(0,.2,size=100)
    cert, idx = exact(x,c,e)
    for i, row in enumerate(x):
        distances = [abs(Fraction(float(row[0]))-Fraction(float(v[0]))) for v in c]
        order = sorted(range(len(c)), key=lambda j:(distances[j], j))
        expected = distances[order[1]]-distances[order[0]] > 2*Fraction(float(e[i]))
        assert idx[i] == order[0] and bool(cert[i]) == expected
