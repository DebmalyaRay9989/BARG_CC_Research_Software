# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from fractions import Fraction
from bargcc.exact import exact_centroid_assignment_certificate as reference
from bargcc.exact_integer import exact_integer_centroid_assignment_certificate as integer


def agree(x,c,e):
    a,b = reference(x,c,e)
    p,q = integer(x,c,e)
    np.testing.assert_array_equal(a,p)
    np.testing.assert_array_equal(b,q)


@pytest.mark.parametrize('seed', range(5))
def test_normal(seed):
    rng = np.random.default_rng(seed)
    agree(rng.normal(size=(80,12)),rng.normal(size=(5,12)),rng.uniform(0,.3,80))


@pytest.mark.parametrize('seed', range(5))
def test_wide_exponents(seed):
    rng = np.random.default_rng(seed)
    def sample(shape):
        return np.ldexp(rng.uniform(-1,1,shape),rng.integers(-1074,1024,shape,dtype=np.int32))
    agree(sample((20,5)),sample((4,5)),np.abs(sample((20,))))


@pytest.mark.parametrize('power', [-1000,-500,0,500,1000])
def test_independent_pythagorean_boundary(power):
    s = np.ldexp(1.,power)
    t = 2.5*s
    for e, expected in [(np.nextafter(t,0.),True),(t,False),(np.nextafter(t,np.inf),False)]:
        cert, idx = integer([[0.,0.]],[[6*s,8*s],[3*s,4*s]],e)
        assert bool(cert[0]) == expected and idx[0] == 1


def test_independent_1d():
    rng = np.random.default_rng(27)
    x,c = rng.normal(size=(100,1)),rng.normal(size=(5,1))
    e = rng.uniform(0,.2,100)
    cert,idx = integer(x,c,e)
    for i,row in enumerate(x):
        ds = sorted((abs(Fraction(float(row[0]))-Fraction(float(v[0]))),j) for j,v in enumerate(c))
        assert idx[i] == ds[0][1]
        assert bool(cert[i]) == (ds[1][0]-ds[0][0] > 2*Fraction(float(e[i])))


@pytest.mark.parametrize('x,c,e,expected,index',[
    ([[2.**-54]],[[0.],[1.]],np.nextafter(.5,0.),False,0),
    ([[1.]],[[0.],[2.]],0.,False,0),
    ([[1e308]],[[-1e308],[0.]],0.,True,1),
    ([[0.]],[[2*np.nextafter(0.,1.)],[np.nextafter(0.,1.)]],0.,True,1),
    ([[1.,2.]],[[1.,2.],[1.,2.],[4.,5.]],0.,False,0),
    ([[0.]],[[0.],[1.]],np.finfo(float).max,False,0),
])
def test_edges(x,c,e,expected,index):
    agree(x,c,e)
    a,b = integer(x,c,e)
    assert bool(a[0]) == expected and b[0] == index


@pytest.mark.parametrize('x,c,e', [([],[[0],[1]],0),([[0]],[[0]],0),([[0,1]],[[0],[1]],0),([[np.nan]],[[0],[1]],0),([[0]],[[0],[1]],-1),([[0]],[[0],[1]],np.inf),([[0]],[[0],[1]],[0,1]),([[]],[[],[]],0)])
def test_invalid(x,c,e):
    with pytest.raises(ValueError):
        integer(x,c,e)
