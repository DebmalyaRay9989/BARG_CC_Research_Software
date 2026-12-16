# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import pytest

def test_neural_forward():
    torch = pytest.importorskip("torch")
    from bargcc.neural import NeuralBARGCC
    net=NeuralBARGCC([4,3],embedding_dim=8,hidden_dim=12,kappa=.7,rho=.1,n_clusters=3)
    views=[torch.randn(5,4),torch.randn(5,3)]
    mask=torch.ones(5,2,dtype=torch.bool)
    mask[0,1]=0
    quality=torch.rand(5,2)
    (h,logits),a=net(views,mask,quality,return_weights=True)
    assert h.shape==(5,8) and logits.shape==(5,3)
    assert a[0,1]==0
    assert torch.allclose(a.sum(1),torch.ones(5),atol=1e-6)
    (h.sum()+logits.sum()).backward()
