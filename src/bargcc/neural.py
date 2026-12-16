# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Optional torch reference architecture, not an archived-checkpoint reproduction.

The neural training recipe and objectives in the paper are not fully specified
by this standalone model. Custom training losses and the experimental protocol
must be supplied by researchers; no trained model weights are shipped.
"""
try:
    import torch
    from torch import nn
except ImportError as exc:
    raise ImportError("Neural BARG-CC requires pip install 'bargcc[torch]'") from exc


class NeuralBARGCC(nn.Module):
    """Per-view encoders + masked gate + view-aligned residual fusion.

    This is a reference *building block*, not a claim of exact manuscript
    benchmark replication. Input encoders are MLPs for pre-extracted features.
    mask is Boolean (B,M); quality in [0,1], (B,M).
    Output is (B, embedding_dim), with optional soft cluster logits.
    """
    def __init__(self, view_dims, embedding_dim=64, hidden_dim=128,
                 kappa=0.0, rho=None, residual_gamma=0.5, n_clusters=None):
        super().__init__()
        if not view_dims or min(view_dims) < 1 or embedding_dim<1 or hidden_dim<1:
            raise ValueError("positive nonempty view dimensions required")
        from .core import certified_strength
        self.view_dims = list(view_dims)
        self.kappa = float(kappa)
        self.rho = rho
        self.residual_gamma = float(residual_gamma)
        if not 0<=residual_gamma or not torch.isfinite(torch.tensor(self.kappa)) or self.kappa<0:
            raise ValueError("invalid kappa or residual_gamma")
        if rho is not None and self.kappa > certified_strength(rho,len(view_dims)) + 1e-12:
            raise ValueError("gate strength exceeds participation floor limit")
        self.encoders=nn.ModuleList([
            nn.Sequential(nn.Linear(d,hidden_dim), nn.ReLU(), nn.Linear(hidden_dim,embedding_dim))
            for d in view_dims])
        self.residual=nn.Sequential(nn.Linear(embedding_dim,embedding_dim),nn.Tanh())
        self.projection=nn.Linear(embedding_dim,embedding_dim,bias=False)
        self.head=nn.Linear(embedding_dim,n_clusters) if n_clusters is not None else None

    def forward(self, views, availability, quality, *, return_weights=False):
        if len(views)!=len(self.view_dims):
            raise ValueError("number of views differs from architecture")
        n=views[0].shape[0]
        device=views[0].device
        if availability.shape!=(n,len(views)) or quality.shape!=(n,len(views)):
            raise ValueError("mask and quality must be (batch,n_views)")
        if not torch.all((availability==0)|(availability==1)):
            raise ValueError("binary availability required")
        mask=availability.to(device=device,dtype=torch.bool)
        if not torch.all(mask.any(dim=1)):
            raise ValueError("all-missing records are rejected")
        q=quality.to(device=device,dtype=views[0].dtype)
        if not bool(torch.isfinite(q).all()) or not bool(((q>=0)&(q<=1)).all()):
            raise ValueError("quality must be finite in [0,1]")
        logits=(self.kappa*(2*q-1)).masked_fill(~mask,torch.finfo(q.dtype).min)
        alpha=torch.softmax(logits,dim=1)*mask
        alpha=alpha/alpha.sum(dim=1,keepdim=True)
        embeddings=[]
        for j,(v, enc) in enumerate(zip(views,self.encoders)):
            if v.shape != (n,self.view_dims[j]):
                raise ValueError("view input shape mismatch")
            embeddings.append(enc(v)*mask[:,j:j+1])
        h=torch.stack(embeddings,dim=1)
        # centered score shifts modulate a view-aligned residual contribution.
        mean=(q*mask).sum(dim=1,keepdim=True)/mask.sum(dim=1,keepdim=True)
        adjusted=h+self.residual_gamma*(q-mean)[:,:,None]*self.residual(h)
        weighted=(alpha[:,:,None]*adjusted).sum(dim=1)
        fused=self.projection(weighted)
        result=(fused,self.head(fused)) if self.head is not None else fused
        return (result,alpha) if return_weights else result
