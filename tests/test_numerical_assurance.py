# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

from fractions import Fraction as F
import numpy as np
import pytest
from bargcc.numerical_assurance import certified_radius, storage_error_bounds, quantize_storage


def q(v):
    return F.from_float(float(v))


def exact_predicate(z, c, r):
    z = list(map(q,z)); c = [list(map(q,row)) for row in c]; r=q(r)
    d=[sum((a-b)**2 for a,b in zip(z,row)) for row in c]
    y=min(range(len(c)),key=d.__getitem__)
    return all(d[j]>d[y] and (d[j]-d[y])**2 > 4*r*r*sum((a-b)**2 for a,b in zip(c[j],c[y])) for j in range(len(c)) if j!=y),y


def test_exact_unit_boundary():
    out=certified_radius([[0,4]],[[0,0],[2,0]])
    assert out.radius_squared==(F(1),)
    assert out.unique.tolist()==[True]
    assert out.max_radius[0]==np.nextafter(1.,0.)
    assert exact_predicate([0,4],[[0,0],[2,0]],out.max_radius[0])==(True,0)
    assert exact_predicate([0,4],[[0,0],[2,0]],1.)==(False,0)


@pytest.mark.parametrize('c,z', [([[0],[2]],[[1]]),([[0],[0]],[[2]]),([[0],[2],[2]],[[2]])])
def test_ties(c,z):
    out=certified_radius(z,c)
    assert not out.unique[0] and out.radius_squared==(F(0),)
    assert np.isnan(out.max_radius[0])
    assert out.labels[0]==exact_predicate(z[0],c,0.)[1]


@pytest.mark.parametrize('scale',[np.nextafter(0.,1.),2.**-700,2.**-448,1.,2.**448,2.**700])
def test_extreme_radii(scale):
    c=[[0.],[scale]]; z=[[0.]]
    out=certified_radius(z,c)
    assert out.radius_squared==(q(scale)**2/4,)
    r=out.max_radius[0]
    assert exact_predicate(z[0],c,r)==(True,0)
    assert exact_predicate(z[0],c,np.nextafter(r,np.inf))==(False,0)


def test_radius_beyond_max_finite():
    m=np.finfo(float).max
    out=certified_radius([[-m]],[[m],[m/2]])
    assert out.unique[0] and out.max_radius[0]==m


@pytest.mark.parametrize('seed',range(5))
def test_random_radius(seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(12,4)); c=rng.normal(size=(5,4))
    out=certified_radius(x,c)
    for i,(z,r) in enumerate(zip(x,out.max_radius)):
        assert exact_predicate(z,c,r)==(True,out.labels[i])
        assert exact_predicate(z,c,np.nextafter(r,np.inf))==(False,out.labels[i])


@pytest.mark.parametrize('dtype',['float16','float32'])
def test_storage(dtype):
    x=np.random.default_rng(2).normal(size=(16,7))
    stored,r=quantize_storage(x,dtype)
    assert stored.dtype==np.dtype(dtype)
    for a,b,e in zip(x,stored,r):
        norm=sum((q(v)-q(w))**2 for v,w in zip(a,b))
        assert q(e)**2>=norm
        if e>0:
            assert q(np.nextafter(e,0.))**2<norm
    assert np.array_equal(r,storage_error_bounds(x,stored))


def test_zero_and_subnormal_displacement():
    a=np.nextafter(0.,1.)
    assert storage_error_bounds([[a,a],[0,0]],[[0,0],[0,0]]).tolist()==[2*a,0.]


@pytest.mark.parametrize('fn,args',[
    (certified_radius,([[2**53+1]],[[0],[2]])),
    (certified_radius,([[0]],[[0]])),
    (certified_radius,([[0,1]],[[0],[1]])),
    (certified_radius,([],[[0],[1]])),
    (storage_error_bounds,([[0]],[[0,1]])),
    (storage_error_bounds,([[2**53+1]],[[0]])),
    (storage_error_bounds,([[np.finfo(float).max]],[[-np.finfo(float).max]])),
    (quantize_storage,([[1e10]],'float16')),
    (quantize_storage,([[1]],'int8')),
])
def test_invalid(fn,args):
    with pytest.raises(ValueError): fn(*args)


def test_quantization_audit_application():
    c=[[0.],[2.+2.**-24]]; x=[[1.+2.**-24]]
    stored,e=quantize_storage(x,'float32')
    flags,label=exact_predicate(stored[0],c,e[0])
    assert not flags and label==0
    assert exact_predicate(x[0],c,0.)==(True,1)
