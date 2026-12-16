# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import torch
from bargcc.neural import NeuralBARGCC

model=NeuralBARGCC([144,128,16],embedding_dim=64,hidden_dim=128,kappa=.75,rho=.1,n_clusters=4)
features=[torch.randn(6,d) for d in (144,128,16)]
mask=torch.ones(6,3,dtype=torch.bool)
mask[0,1]=False
scores=torch.rand(6,3)
(out,logits),alpha=model(features,mask,scores,return_weights=True)
print(out.shape, logits.shape, alpha.shape)
# You must define an actual experimental training loss and frozen evaluation protocol.
