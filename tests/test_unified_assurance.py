# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import itertools
from fractions import Fraction as F
import numpy as np
import pytest
from bargcc.unified_assurance import (certify_center_uncertainty as certify,
    audit_center_quantization, CentroidAuditor)
from bargcc.filtered_geometry import filtered_voronoi_centroid_assignment_certificate as fixed
from bargcc.audit_cli import run_audit

@pytest.mark.parametrize('e,d,expected',[(0,0,True),(1,0,True),(2,0,False),
    (0,1,True),(0,2,False),(1,1,False),(.5,1,True),(0,[0,4],False)])
def test_boundary(e,d,expected):
    f,y=certify([[0]],[[0],[4]],e,d)
    assert f.tolist()==[expected] and y.tolist()==[0]

@pytest.mark.parametrize('c',[[[0],[0]],[[0],[2]]])
def test_tie(c):
    f,y=certify([[0 if c[1][0]==0 else 1]],c,0,.1)
    assert not f[0] and y[0]==0

@pytest.mark.parametrize('seed',range(5))
def test_fixed_agreement(seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(12,3));c=rng.normal(size=(4,3));r=rng.random(12)
    for use in (False,True):
        a=certify(x,c,r,use_filter=use);b=fixed(x,c,r,use_filter=False)
        assert all(np.array_equal(p,q) for p,q in zip(a,b))

@pytest.mark.parametrize('seed',range(5))
def test_exact_sampled_worlds(seed):
    # Exact exhaustive discrete offsets on 1D balls, not an exhaustive real-ball test.
    rng=np.random.default_rng(seed)
    c=rng.integers(-10,11,size=(3,1)); x=rng.integers(-12,13,size=(8,1))
    e=rng.integers(0,3,size=8);d=rng.integers(0,3,size=3)
    flags,labels=certify(x,c,e,d)
    for i,(flag,y) in enumerate(zip(flags,labels)):
        if not flag: continue
        for offsets in itertools.product(*[(-int(r),0,int(r)) for r in [e[i],*d]]):
            z=F(int(x[i,0])+offsets[0]); ds=[(z-F(int(c[j,0])+offsets[j+1]))**2 for j in range(3)]
            assert all(ds[y]<ds[j] for j in range(3) if j!=y)

def test_mixed_fixed_pairs():
    # At z=(0,4), c0=(0,0), c1=(2,0), gap screen fails for e=.5;
    # exact pair geometry succeeds, third uncertain center is far away.
    f,y=certify([[0,4]],[[0,0],[2,0],[100,100]],.5,[0,0,.25])
    assert f[0] and y[0]==0

@pytest.mark.parametrize('scale',[2.**-1074,2.**-600,2.**600,2.**1000])
def test_extreme(scale):
    f,y=certify([[0]],[[0],[4*scale]],scale,scale/2 if scale>2.**-1074 else scale)
    assert y[0]==0
    assert bool(f[0]) == (scale>2.**-1074)

@pytest.mark.parametrize('dtype',['float16','float32'])
@pytest.mark.parametrize('both',[False,True])
def test_quantization(dtype,both):
    rng=np.random.default_rng(2);x=rng.normal(size=(20,3));c=rng.normal(size=(5,3))
    out=audit_center_quantization(x,c,dtype,embedding_dtype=dtype if both else None)
    assert out.stored_centroids.dtype==np.dtype(dtype)
    assert not np.any(out.certified & out.label_changed)
    assert np.all(out.embedding_bounds>=0) and np.all(out.center_bounds>=0)
    for orig,stored,bound in [(x,out.stored_embeddings,out.embedding_bounds),(c,out.stored_centroids,out.center_bounds)]:
        for a,b,r in zip(orig,stored,bound):
            assert sum((F(float(u))-F(float(v)))**2 for u,v in zip(a,b))<=F(float(r))**2

def test_center_rounding_flip():
    c=[[1.0001],[1.0011]];x=[[1.00055]]
    out=audit_center_quantization(x,c,'float16')
    assert out.label_changed[0] and not out.certified[0]

@pytest.mark.parametrize('args',[
    ([],[[0],[1]],0,0),([[0]],[[0]],0,0),([[0,1]],[[0],[1]],0,0),
    ([[0]],[[0],[1]],-1,0),([[0]],[[0],[1]],0,-1),([[0]],[[0],[1]],0,[0]),
    ([[0]],[[0],[1]],[0,1],0),([[2**53+1]],[[0],[1]],0,0),
    ([[0]],[[0],[1]],0,2**53+1),([[0]],[[0],[1]],0,float('inf'))])
def test_invalid(args):
    with pytest.raises(ValueError): certify(*args)

def test_invalid_options():
    with pytest.raises(ValueError): certify([[0]],[[0],[1]],0,use_filter='yes')
    with pytest.raises(ValueError): CentroidAuditor([[0]])
    with pytest.raises(ValueError): audit_center_quantization([[0]],[[0]],'float16')

@pytest.mark.parametrize('kind',['KMeans','MiniBatchKMeans'])
def test_adapter(kind):
    from sklearn import cluster
    cls=getattr(cluster,kind)
    x=np.array([[0.,0.],[0.,.1],[5.,5.],[5.,5.1]])
    m=cls(n_clusters=2,random_state=42,n_init=1).fit(x)
    a=CentroidAuditor.from_sklearn(m)
    f,y=a.certify(x,0)
    assert f.all() and np.array_equal(y,m.predict(x))
    expected=a.centroids.copy(); m.cluster_centers_[:]=99; a.centroids[:]=0
    assert np.array_equal(a.centroids,expected)
    assert a.radius(x).unique.all()
    assert not (a.audit_quantization(x).certified & a.audit_quantization(x).label_changed).any()

def test_invalid_model():
    from sklearn.cluster import KMeans
    from sklearn.exceptions import NotFittedError
    with pytest.raises(NotFittedError): CentroidAuditor.from_sklearn(KMeans(2))
    with pytest.raises(TypeError): CentroidAuditor.from_sklearn(object())

@pytest.mark.parametrize('exact',[False,True])
def test_cli(tmp_path,exact,capsys):
    p=tmp_path/'input.npz';o=tmp_path/'result.npz'
    np.savez(p,embeddings=[[0.],[2.]],centroids=[[0.],[4.]],error_bounds=0.)
    run_audit(p,o,exact=exact)
    with np.load(o,allow_pickle=False) as a:
        assert a['certified'].tolist()==[True,False] and a['labels'].tolist()==[0,0]
    assert 'conditional Euclidean certificate' in capsys.readouterr().out
    with pytest.raises(FileExistsError): run_audit(p,o)
    with pytest.raises(ValueError): run_audit(p,p)

def test_cli_invalid(tmp_path):
    p=tmp_path/'input.npz'; np.savez(p, embeddings=[[0.]])
    with pytest.raises(ValueError): run_audit(p,tmp_path/'x.npz')
    with pytest.raises(ValueError): run_audit(p,tmp_path/'x.txt')


def test_cli_routing(tmp_path,capsys):
    from bargcc.cli import main
    p=tmp_path/'input.npz'; o=tmp_path/'output.npz'
    np.savez(p,embeddings=[[0.]],centroids=[[0.],[4.]],error_bounds=1.,center_error_bounds=1.)
    main(['audit',str(p),str(o),'--exact'])
    with np.load(o,allow_pickle=False) as data:
        assert data['certified'].tolist()==[False] and data['labels'].tolist()==[0]
    assert 'conditional Euclidean certificate' in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(['audit',str(p),str(o)])
    assert exc.value.code==2
