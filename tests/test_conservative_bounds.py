# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

from fractions import Fraction as F
import math
import numpy as np
import pytest
from bargcc.conservative_bounds import (conservative_view_norm,
    conservative_block_perturbation_bound as bound)


def check_minimal(value, square):
    assert F(value)**2 >= square
    if value:
        assert F(math.nextafter(value, 0.0))**2 < square
    else:
        assert square == 0


@pytest.mark.parametrize('r,m,k,d', [
    (1.,2,.5,.1), (1.,3,1.,1.), (2.,4,100.,1.),
    (1e-200,2,1e-200,1.), (1e200,2,1e-200,1.),
    (1e308,2,1e-308,1.), (1e-300,2,1e308,1e308),
    (0.,3,1e308,1e308), (1.,2,0.,1.), (1.,2,1.,0.),
    (1.,2,1.,math.nextafter(0.,1.)), (1.,100,1.,.001),
    (1.,2,1.,math.sqrt(2.)), (1.,2,1.,math.nextafter(math.sqrt(2.),0.)),
])
def test_minimal_bound(r,m,k,d):
    check_minimal(bound(r,m,k,d), F(r)**2*m*min((F(k)*F(d))**2, F(2)))


@pytest.mark.parametrize('v', [[0.], [3.,4.], [1.,1.], [1e-300,1e-300],
    [1e300,1e300], [math.nextafter(0.,1.)], [-3.,4.], [1.,0.,0.]])
def test_norm(v):
    check_minimal(conservative_view_norm(v), sum(F(x)**2 for x in v))


@pytest.mark.parametrize('args', [(-1.,2,1.,1.), (1.,0,1.,1.),
    (1.,True,1.,1.), (1.,np.bool_(True),1.,1.), (1.,2.,1.,1.),
    (1.,2,-1.,1.), (1.,2,1.,-1.), (float('nan'),2,1.,1.),
    (1.,2,float('inf'),1.), (1.,1,1.,float('inf'))])
def test_invalid(args):
    with pytest.raises(ValueError): bound(*args)


@pytest.mark.parametrize('v', [[], [[1.]], [np.inf], [np.nan]])
def test_invalid_norm(v):
    with pytest.raises(ValueError): conservative_view_norm(v)


def test_singleton():
    assert bound(1e308,1,1e308,1e308)==0.


def test_overflow():
    with pytest.raises(OverflowError): bound(1e308,4,2.,1.)
    with pytest.raises(OverflowError): conservative_view_norm([1.7e308,1.7e308])


def test_underflow_repaired():
    assert bound(1e-200,2,1e-200,1.) == math.nextafter(0.,1.)


def test_intermediate_overflow_repaired():
    assert math.isfinite(bound(1e308,4,1e-308,1.))
