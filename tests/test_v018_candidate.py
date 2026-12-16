# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

from fractions import Fraction
import numpy as np
import pytest
from bargcc._binary64 import lossless_binary64
from bargcc.voronoi import exact_voronoi_centroid_assignment_certificate as direct
from bargcc.voronoi_cached import PreparedVoronoiCertificate
from bargcc.filtered_geometry import filtered_voronoi_centroid_assignment_certificate as filtered


def fraction_reference(z,c,r):
    q=lambda v: Fraction.from_float(float(v))
    z=list(map(q,z));c=[list(map(q,row)) for row in c];r=q(r)
    ds=[sum((a-b)**2 for a,b in zip(z,row)) for row in c]
    y=min(range(len(c)),key=ds.__getitem__)
    f=all(ds[j]>ds[y] and (ds[j]-ds[y])**2>4*r*r*sum((a-b)**2 for a,b in zip(c[j],c[y])) for j in range(len(c)) if j!=y)
    return f,y

@pytest.mark.parametrize('value',[2**53+1,-2**53-1,np.uint64(2**64-1),np.array([2**53+1],dtype=np.int64),[1.,2**53+1],np.array([2**53+1],dtype=object),float('inf'),float('nan'),1j,'1',True,10**400,np.ma.array([1.],mask=[True])])
def test_reject_conversion(value):
    with pytest.raises(ValueError): lossless_binary64(value)

@pytest.mark.parametrize('value',[2**53,2**53+2,2**63,2**64-2048,np.float16(0.1),np.float32(0.1),np.nextafter(0.,1.),np.array([2**53+2],dtype=np.int64),np.array([2**64-2048],dtype=np.uint64)])
def test_exact_conversion(value):
    assert np.isfinite(lossless_binary64(value)).all()


def test_extended_precision():
    x=np.longdouble(1)+np.finfo(np.longdouble).eps
    if np.finfo(np.longdouble).nmant > 52:
        with pytest.raises(ValueError): lossless_binary64(x)
        with pytest.raises(ValueError): lossless_binary64(np.array([x]))

@pytest.mark.parametrize('api',[direct,filtered,lambda x,c,r:PreparedVoronoiCertificate(c).certify(x,r)])
@pytest.mark.parametrize('x,c,r',[([[2**53+1]],[[2**53],[2**53+2]],0),([[0]],[[0],[2**53+1]],0),([[0]],[[0],[2]],2**53+1),([[0.,2**53+1]],[[0.,0.],[1.,1.]],0)])
def test_reject_at_api(api,x,c,r):
    with pytest.raises(ValueError): api(x,c,r)

@pytest.mark.parametrize('scale',[2.**-1074,2.**-700,2.**-448,1.,2.**448,2.**700])
def test_ties_boundaries_extremes(scale):
    c=np.array([[0.],[2*scale]])
    z=np.array([[0.],[scale],[2*scale],[np.nextafter(scale,0.)]])
    r=np.array([scale,0.,np.nextafter(scale,0.),0.])
    f,y,diag=filtered(z,c,r,return_diagnostics=True)
    assert list(zip(f,y))==[fraction_reference(a,c,b) for a,b in zip(z,r)]
    assert diag['exact_rows']>=1

@pytest.mark.parametrize('seed',range(10))
def test_random_vs_fraction(seed):
    rng=np.random.default_rng(seed); c=rng.normal(size=(8,7));z=rng.normal(size=(40,7));r=rng.uniform(0,2,len(z))
    f,y,diag=filtered(z,c,r,return_diagnostics=True)
    assert list(zip(f,y))==[fraction_reference(a,c,b) for a,b in zip(z,r)]
    assert diag['interval_rows']>0


def test_boundary_and_duplicates():
    c=np.array([[0.,0.],[2.,0.],[0.,2.]])
    z=np.repeat([[0.,0.],[1.,0.],[0.5,0.]],3,axis=0)
    r=np.tile([np.nextafter(.5,0.),.5,np.nextafter(.5,np.inf)],3)
    f,y,diag=filtered(z,c,r,return_diagnostics=True)
    assert list(zip(f,y))==[fraction_reference(a,c,b) for a,b in zip(z,r)]
    assert diag['exact_rows']>0
    f,y=filtered([[0,0]],[[0,0],[0,0]],0)
    assert not f[0] and y[0]==0


def test_exact_bypass():
    f,y,d=filtered([[0.]],[[0.],[2.]],0.,use_filter=False,return_diagnostics=True)
    assert f[0] and y[0]==0 and d['exact_rows']==1

@pytest.mark.parametrize('name,func',[('exact','exact_centroid_assignment_certificate'),('exact_integer','exact_integer_centroid_assignment_certificate'),('hybrid','hybrid_centroid_assignment_certificate')])
def test_other_certificate_boundaries(name,func):
    # These are also required in the full repository run; the standalone
    # fixture deliberately contains only the two geometric source modules.
    mod=pytest.importorskip('bargcc.'+name)
    api=getattr(mod,func)
    for x,c,r in [([[2**53+1]],[[2**53],[2**53+2]],0),([[0]],[[0],[2**53+1]],0),([[0]],[[0],[2]],2**53+1)]:
        with pytest.raises(ValueError): api(x,c,r)
