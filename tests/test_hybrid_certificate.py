# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from fractions import Fraction
from bargcc.hybrid import hybrid_centroid_assignment_certificate as hybrid, _distance_intervals
from bargcc.exact_integer import exact_integer_centroid_assignment_certificate as integer
from bargcc.exact import exact_centroid_assignment_certificate as rational


def compare(x, c, e, **kw):
    a, b, diag = hybrid(x, c, e, return_diagnostics=True, **kw)
    p, q = integer(x, c, e)
    np.testing.assert_array_equal(a, p)
    np.testing.assert_array_equal(b, q)
    assert diag['interval_rows'] + diag['exact_rows'] == len(x)
    return a, b, diag


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('d', [1, 3, 16])
def test_random(seed, d):
    rng = np.random.default_rng(seed)
    x, c = rng.normal(size=(80,d)), rng.normal(size=(5,d))
    e = rng.uniform(0,.5,80)
    a,b,diag = compare(x,c,e,batch_size=19)
    assert diag['interval_rows'] == len(x)


@pytest.mark.parametrize('seed', range(5))
def test_wide(seed):
    rng = np.random.default_rng(seed)
    def sample(shape):
        return np.ldexp(rng.uniform(-1,1,shape),rng.integers(-1074,1024,shape,dtype=np.int32))
    x,c,e = sample((30,7)),sample((4,7)),np.abs(sample((30,)))
    a,b,diag = compare(x,c,e)
    p,q = rational(x,c,e)
    np.testing.assert_array_equal(a,p)
    np.testing.assert_array_equal(b,q)
    assert diag['exact_rows'] > 0


@pytest.mark.parametrize('power', [-1000,-500,0,500,1000])
def test_independent_boundary(power):
    s = np.ldexp(1.,power)
    t = 2.5*s
    for e, expected in [(np.nextafter(t,0.),True),(t,False),(np.nextafter(t,np.inf),False)]:
        a,b,diag = compare([[0.,0.]],[[6*s,8*s],[3*s,4*s]],e)
        assert bool(a[0]) == expected and b[0] == 1
        assert diag['exact_rows'] == 1


@pytest.mark.parametrize('x,c,e,want,j',[
    ([[2.**-54]],[[0.],[1.]],np.nextafter(.5,0.),False,0),
    ([[1.]],[[0.],[2.]],0.,False,0),
    ([[1e308]],[[-1e308],[0.]],0.,True,1),
    ([[0.]],[[2*np.nextafter(0.,1.)],[np.nextafter(0.,1.)]],0.,True,1),
    ([[1.,2.]],[[1.,2.],[1.,2.],[4.,5.]],0.,False,0),
    ([[0.]],[[0.],[1.]],np.finfo(float).max,False,0),
])
def test_edge(x,c,e,want,j):
    a,b,diag = compare(x,c,e)
    assert bool(a[0]) == want and b[0] == j
    assert diag['exact_rows'] == 1


def test_mixed_paths():
    a,b,d = compare([[.1],[.5],[.9]],[[0.],[1.]],0.,batch_size=2)
    assert d == {'interval_rows':2,'exact_rows':1,'total_rows':3}
    a,b,d = compare([[.1],[.5],[.9]],[[0.],[1.]],0.,use_filter=False)
    assert d['exact_rows'] == 3


@pytest.mark.parametrize('d',[1,2,3,9,16])
def test_interval_enclosure_independent(d):
    rng = np.random.default_rng(d)
    x,c = rng.normal(size=(12,d)),rng.normal(size=(4,d))
    lo,hi = _distance_intervals(x,c)
    for i,row in enumerate(x):
        for j,center in enumerate(c):
            actual = sum((Fraction(float(a))-Fraction(float(b)))**2 for a,b in zip(row,center))
            assert Fraction(float(lo[i,j]))**2 <= actual <= Fraction(float(hi[i,j]))**2


@pytest.mark.parametrize('batch',[0,-1,True,1.5])
def test_invalid_batch(batch):
    with pytest.raises(ValueError):
        hybrid([[0.]],[[0.],[1.]],0.,batch_size=batch)


@pytest.mark.parametrize('x,c,e', [([],[[0],[1]],0),([[0]],[[0]],0),([[0,1]],[[0],[1]],0),([[np.nan]],[[0],[1]],0),([[0]],[[0],[1]],-1),([[0]],[[0],[1]],np.inf),([[0]],[[0],[1]],[0,1]),([[]],[[],[]],0)])
def test_invalid(x,c,e):
    with pytest.raises(ValueError):
        hybrid(x,c,e)
