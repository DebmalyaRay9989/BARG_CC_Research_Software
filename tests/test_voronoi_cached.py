# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import sys
from pathlib import Path
import numpy as np
import pytest
from bargcc.voronoi_cached import PreparedVoronoiCertificate as Prepared, exact_cached_voronoi_centroid_assignment_certificate as cached
from bargcc.voronoi import exact_voronoi_centroid_assignment_certificate as original
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
from voronoi_reference import reference


def check(x,c,e):
    a,b=cached(x,c,e)
    p,q=original(x,c,e)
    np.testing.assert_array_equal(a,p)
    np.testing.assert_array_equal(b,q)
    for i,(row,r) in enumerate(zip(x,np.broadcast_to(e,(len(x),)))):
        flag,label,_=reference(row,c,r)
        assert bool(a[i])==flag and b[i]==label

@pytest.mark.parametrize('seed',range(5))
def test_random(seed):
    rng=np.random.default_rng(seed)
    for d,k in [(1,2),(3,5),(8,10)]:
        x=rng.normal(size=(30,d)); c=rng.normal(size=(k,d)); e=rng.uniform(0,2,30)
        check(x,c,e)

@pytest.mark.parametrize('seed',range(3))
def test_wide(seed):
    rng=np.random.default_rng(seed)
    def sample(shape):
        return np.ldexp(rng.uniform(-1,1,shape),rng.integers(-1074,1024,shape,dtype=np.int32))
    check(sample((10,4)),sample((5,4)),np.abs(sample((10,))))

@pytest.mark.parametrize('scale',[np.nextafter(0.,1.),2.**-500,1.,2.**500,2.**1000])
def test_scale(scale):
    check(np.array([[0.],[scale]]),np.array([[-scale],[scale]]),[0.,scale])

def test_boundaries_duplicates():
    check([[-.5,10]]*3+[[0,10]],[[-1,0],[1,0]],[np.nextafter(.5,0),.5,np.nextafter(.5,1),0])
    check([[0],[2]],[[0],[0],[2]],0)
    check([[0],[0]],[[1],[1.125],[-1.25]],[.1,.2])

def test_reuse_and_snapshot():
    c=np.array([[0.],[2.]])
    obj=Prepared(c); c[:]=10.
    for e in [0.,.25,1.,np.nextafter(1.,0.)]:
        a,b=obj.certify([[0.],[2.]],e)
        p,q=original([[0.],[2.]],[[0.],[2.]],e)
        np.testing.assert_array_equal(a,p); np.testing.assert_array_equal(b,q)

@pytest.mark.parametrize('x,c,e', [([[0]],[[0],[1]],-1),([[0]],[[0],[1]],np.inf),([[0]],[[0],[1]],[0,1]),([[np.nan]],[[0],[1]],0),([[0]],[[0]],0),([[0,1]],[[0],[1]],0),([],[[0],[1]],0),([[0]],[[0],[np.inf]],0)])
def test_invalid(x,c,e):
    with pytest.raises(ValueError): cached(x,c,e)
