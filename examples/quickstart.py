# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import numpy as np
from bargcc import certified_strength, fuse_blocks, BARGCCKMeans, block_perturbation_bound

rng=np.random.default_rng(42)
views=[rng.normal(size=(30,8)),rng.normal(size=(30,5)),rng.normal(size=(30,4))]
mask=np.ones((30,3),dtype=bool)
mask[::4,1]=False
scores=rng.uniform(size=(30,3))
rho=.1
kappa=certified_strength(rho,3)
Z,alpha,cert=fuse_blocks(views,mask,scores,kappa=kappa,rho=rho,dimension_balance=True)
print('fused',Z.shape,'minimum observed weight',alpha[mask].min(),'certified',cert.certified)
model=BARGCCKMeans(n_clusters=3,kappa=kappa,rho=rho,dimension_balance=True,random_state=42)
model.fit((views[:],mask,scores))
print('train cluster ids',model.labels_[:10])
print('example fixed-mask embedding perturbation bound',block_perturbation_bound(1,3,kappa,.05))
