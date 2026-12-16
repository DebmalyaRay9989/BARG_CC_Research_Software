# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import math
import numpy as np
import pytest
from bargcc import (certified_strength,certified_weights,fuse_blocks,
                    block_perturbation_bound,centroid_assignment_certificate,
                    conservative_adopt,BARGCCKMeans,BARGCCTransformer)


def fixture():
    views=[np.array([[1.,2.],[3.,4.],[5.,6.]]),np.array([[1.],[5.],[2.]])]
    mask=np.array([[1,1],[1,0],[0,1]])
    score=np.array([[.3,.7],[.9,.8],[.4,.1]])
    return views,mask,score


def test_strength():
    assert abs(certified_strength(.1,3)-0.5*math.log(9/2))<1e-12
    assert math.isinf(certified_strength(.1,1))
    with pytest.raises(ValueError): certified_strength(.5,3)


def test_masked_gate():
    v,m,s=fixture()
    alpha,c=certified_weights(s,m,kappa=.75,rho=.1)
    assert c.certified
    np.testing.assert_allclose(alpha.sum(1),1)
    assert alpha[1,1]==0 and alpha[2,0]==0
    assert np.all(alpha[m.astype(bool)] >= .1 - 1e-12)
    with pytest.raises(ValueError): certified_weights(s,m,kappa=5,rho=.1)


def test_uniform_masking():
    v,m,s=fixture()
    z,a,_=fuse_blocks(v,m,s,kappa=0)
    np.testing.assert_allclose(a[0],[.5,.5])
    np.testing.assert_allclose(z[0],[1,2,1])
    assert np.all(z[1,-1:]==0) and np.all(z[2,:2]==0)


def test_dimension_balance_and_norm():
    v,m,s=fixture()
    z,a,c=fuse_blocks(v,m,s,kappa=.1,rho=.1,dimension_balance=True,row_normalize=True)
    np.testing.assert_allclose(np.linalg.norm(z,axis=1),1)


def test_reject_all_missing():
    v,m,s=fixture(); m[0]=0
    with pytest.raises(ValueError): fuse_blocks(v,m,s)


def test_reject_bad_scores():
    v,m,s=fixture(); s[0,0]=2
    with pytest.raises(ValueError): fuse_blocks(v,m,s)


def test_bound_and_centroid_certificate():
    assert block_perturbation_bound(2,3,.5,.2)==pytest.approx(2*math.sqrt(3)*.1)
    ok,gap,idx=centroid_assignment_certificate([[.01,0.],[.5,0.]],[[0.,0.],[1.,0.]],[.1,0.])
    assert ok.tolist()==[True,False]
    assert idx[0]==0
    assert gap[1]==0


def test_bound_numerical_random():
    rng=np.random.default_rng(0)
    for _ in range(50):
        v=[rng.normal(size=(1,6)) for _ in range(3)]
        v=[x / max(1,np.linalg.norm(x)) for x in v]
        mask=np.ones((1,3),bool)
        s=rng.uniform(size=(1,3))
        d=rng.uniform(-.1,.1,size=(1,3))
        s2=np.clip(s+d,0,1)
        kappa=.7
        z1,_,_=fuse_blocks(v,mask,s,kappa=kappa)
        z2,_,_=fuse_blocks(v,mask,s2,kappa=kappa)
        bound=block_perturbation_bound(1,3,kappa,np.abs(s-s2).max())
        assert np.linalg.norm(z1-z2)<=bound+1e-10


def test_selector_fail_closed():
    assert conservative_adopt({'mask':.05,'other':.04},.01).adopted
    assert not conservative_adopt({'mask':.05,'other':-.01},.01).adopted
    assert not conservative_adopt({'mask':None},.01).adopted
    assert not conservative_adopt({'mask':.05},float('nan')).adopted


def test_estimator():
    rng=np.random.default_rng(1)
    views=[rng.normal(size=(20,3)),rng.normal(size=(20,2))]
    mask=np.ones((20,2),bool)
    scores=np.full((20,2),.5)
    X=(views,mask,scores)
    m=BARGCCKMeans(n_clusters=3,rho=.1,kappa=.7,random_state=1).fit(X)
    assert m.predict(X).shape==(20,)
    assert BARGCCTransformer(kappa=.7,rho=.1).fit_transform(X).shape==(20,5)
