# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import sys
from pathlib import Path
import numpy as np
import pytest
from bargcc.voronoi import exact_voronoi_centroid_assignment_certificate as certify
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from voronoi_reference import reference


def test_strict_boundary_and_tie():
    x = [[-.5,10],[-.5,10],[-.5,10],[0,10]]
    eps = [np.nextafter(.5,0), .5, np.nextafter(.5,1), 0]
    ok, y = certify(x,[[-1,0],[1,0]],eps)
    assert ok.tolist() == [True,False,False,False]
    assert y.tolist() == [0,0,0,0]


def test_second_nearest_not_limiting():
    ok, y = certify([[0],[0]], [[1],[1.125],[-1.25]], [.1,.2])
    assert ok.tolist() == [True,False] and y.tolist() == [0,0]


def test_duplicate_centroids_and_zero_radius():
    ok,y = certify([[0],[2]],[[0],[0],[2]],0)
    assert ok.tolist() == [False,True] and y.tolist() == [0,2]


@pytest.mark.parametrize('x,c,e', [
    ([[0]],[[0],[1]],-1), ([[0]],[[0],[1]],np.inf),
    ([[0]],[[0],[1]],[0,1]), ([[np.nan]],[[0],[1]],0),
    ([[0]],[[0]],0), ([[0,1]],[[0],[1]],0), ([],[[0],[1]],0),
    ([[0]],[[0],[np.inf]],0)])
def test_invalid_inputs(x,c,e):
    with pytest.raises(ValueError): certify(x,c,e)


@pytest.mark.parametrize('scale',[np.nextafter(0.,1.), 2.**-500, 1., 2.**500, 2.**1000])
def test_extreme_scales(scale):
    x = [[0.],[scale]]; c = [[-scale],[scale]]; e = [0.,scale]
    a,b = certify(x,c,e)
    expected = [reference(p,c,r) for p,r in zip(x,e)]
    assert a.tolist() == [v[0] for v in expected]
    assert b.tolist() == [v[1] for v in expected]


def test_random_reference_and_dominance():
    rng = np.random.default_rng(20261212)
    for d,k in [(1,2),(3,5),(8,10)]:
        c = rng.integers(-32,33,(k,d))/8
        x = rng.integers(-32,33,(100,d))/8
        e = rng.integers(0,33,100)/16
        ok,y = certify(x,c,e)
        for i,(p,r) in enumerate(zip(x,e)):
            ref,label,gap = reference(p,c,r)
            assert bool(ok[i]) == ref and y[i] == label
            assert not gap or ok[i]
