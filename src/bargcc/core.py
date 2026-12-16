# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Manuscript-aligned *fixed-mask, fixed-embedding* BARG-CC primitives.

The guarantees do not cover changing masks, retrained encoders, reclustered
centroids, semantic utility or a score error bound not separately established.
"""
from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np


def _as_mask(mask, n=None, m=None):
    a = np.asarray(mask)
    if a.ndim != 2 or 0 in a.shape or (n is not None and a.shape != (n, m)):
        raise ValueError("availability must have shape (n_samples, n_views)")
    if a.dtype.kind not in "biu" or not np.isin(a, [0, 1]).all():
        raise ValueError("availability must be binary (0/1 or bool)")
    a = a.astype(bool)
    if not a.any(axis=1).all():
        raise ValueError("all-missing rows are not supported; reject or filter explicitly")
    return a


def validate_multiview(views: Sequence[np.ndarray], availability):
    """Validate and return (views, binary mask); zero values do NOT mean missing."""
    if not isinstance(views, (list, tuple)) or not views:
        raise ValueError("views must be a nonempty sequence of 2-D arrays")
    arrays = [np.asarray(x, dtype=np.float64) for x in views]
    n = arrays[0].shape[0] if arrays[0].ndim == 2 else -1
    if n < 1 or any(x.ndim != 2 or x.shape[0] != n or x.shape[1] < 1 or not np.isfinite(x).all() for x in arrays):
        raise ValueError("all views must have equal sample counts, positive width and finite values")
    mask = _as_mask(availability, n, len(arrays))
    return arrays, mask


def certified_strength(rho: float, max_available: int) -> float:
    """Maximum κ for active-view share >= ρ, for up to max_available views.

    The maximum is infinite for max_available=1. For M>=2, κρ =
    0.5 * log((1/rho - 1)/(M - 1)).
    """
    if isinstance(max_available, bool) or not isinstance(max_available, (int, np.integer)) or max_available < 1:
        raise ValueError("max_available must be a positive integer")
    if not np.isfinite(rho) or not (0 < rho <= 1/max_available):
        raise ValueError("require 0 < rho <= 1/max_available")
    if max_available == 1:
        return math.inf
    return max(0.0, 0.5 * math.log((1/rho - 1)/(max_available - 1)))


@dataclass(frozen=True)
class ParticipationCertificate:
    rho: float
    kappa: float
    max_available: int
    kappa_limit: float
    worst_case_lower_share: float
    certified: bool


def certified_weights(scores, availability, *, kappa: float = 0.0, rho: float | None = None):
    """Compute stable masked-softmax and certify an optional participation floor.

    Never floors/renormalizes probabilities after softmax. Scores must be [0,1].
    If rho is provided, a strength outside the sufficient certified region raises.
    """
    scores = np.asarray(scores, dtype=np.float64)
    mask = _as_mask(availability)
    if scores.shape != mask.shape:
        raise ValueError("scores and mask must have identical (n, m) shapes")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("reliability scores must be finite and in [0,1]")
    if not np.isfinite(kappa) or kappa < 0:
        raise ValueError("kappa must be finite and nonnegative")
    m = int(mask.sum(axis=1).max())
    if rho is not None:
        limit = certified_strength(float(rho), m)
        if kappa > limit + 1e-12:
            raise ValueError(f"κ={kappa:g} exceeds floor-certified limit κρ={limit:g}")
    else:
        limit = math.inf
    logits = np.where(mask, kappa * (2 * scores - 1), -np.inf)
    centered = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.where(mask, np.exp(centered), 0.0)
    alpha = exp / exp.sum(axis=1, keepdims=True)
    tail = math.exp(-2*kappa)
    lower = tail/(tail+m-1) if m>1 else 1.0
    certificate = ParticipationCertificate(float(rho) if rho is not None else math.nan,
        float(kappa), m, float(limit), lower, rho is not None and kappa <= limit+1e-12)
    return alpha, certificate


def masked_softmax(scores, availability, kappa=0.0):
    """Unrestricted masked-softmax; no participation-floor certificate."""
    return certified_weights(scores, availability, kappa=kappa)[0]


def fuse_blocks(views, availability, scores=None, *, kappa=0.0, rho=None,
                dimension_balance=False, row_normalize=False):
    """b_i=[sqrt(M_i * alpha_im) e_im]_m, zeroing unavailable blocks.

    Optional division by sqrt(d_m) is a simple width control; it is NOT a full
    train-fitted feature scaler. Optional post-concatenation L2 normalization
    alters the scope of fixed-embedding bounds if the original norms vary.
    """
    arrays, mask = validate_multiview(views, availability)
    if scores is None:
        scores = np.full(mask.shape, .5)
    alpha, cert = certified_weights(scores, mask, kappa=kappa, rho=rho)
    weights = np.sqrt(mask.sum(axis=1)[:,None] * alpha)
    blocks = []
    for j, x in enumerate(arrays):
        scale = math.sqrt(x.shape[1]) if dimension_balance else 1.0
        blocks.append(np.where(mask[:,j,None], x * (weights[:,j,None]/scale), 0.0))
    fused = np.concatenate(blocks, axis=1)
    if row_normalize:
        norms = np.linalg.norm(fused, axis=1, keepdims=True)
        # Zero vectors remain zero: do not silently invent a representation.
        fused = np.divide(fused, norms, out=np.zeros_like(fused), where=norms>0)
    return fused, alpha, cert


def block_perturbation_bound(
    max_view_norm,
    n_available,
    kappa,
    score_error,
):
    """Bound score-induced displacement for fixed masks and embeddings.

    For one available view, the normalized masked-softmax weight
    is identically one, giving an exact zero displacement bound.

    For two or more available views:

        epsilon = R * sqrt(M) * min(kappa * delta, sqrt(2))

    The guarantee assumes frozen embeddings and availability masks.
    It does not cover encoder retraining, changing masks, centroid
    refitting or unrestricted post-fusion normalization.
    """

    vals = np.asarray(
        [max_view_norm, n_available, kappa, score_error],
        dtype=float,
    )

    if (
        not np.isfinite(vals).all()
        or (vals < 0).any()
        or isinstance(n_available, (bool, np.bool_))
        or n_available < 1
        or int(n_available) != n_available
    ):
        raise ValueError(
            "nonnegative finite bounds and "
            "integer n_available>=1 required"
        )

    # Exact singleton-view invariance.
    if n_available == 1:
        return 0.0

    # Preserve the existing multi-view perturbation bound.
    return float(
        max_view_norm
        * math.sqrt(n_available)
        * min(kappa * score_error, math.sqrt(2.0))
    )



def centroid_assignment_certificate(embeddings, centroids, error_bounds):
    """Strict fixed-centroid assignment guarantee: runner-up gap > 2ε.

    Returns (certified_boolean_array, gap_array, assigned_cluster_indices).
    Ties are not certified. Center fitting or changing the view masks invalidates
    the guarantee.
    """
    x = np.asarray(embeddings, dtype=float)
    c = np.asarray(centroids, dtype=float)
    if x.ndim != 2 or c.ndim != 2 or c.shape[0] < 2 or x.shape[0] == 0 or x.shape[1] != c.shape[1] or not np.isfinite(x).all() or not np.isfinite(c).all():
        raise ValueError("expected finite (N,D) embeddings and (K,D) centroids, K>=2")
    eps = np.asarray(error_bounds, dtype=float)
    if eps.ndim == 0:
        eps = np.full(x.shape[0], eps.item())
    if eps.shape != (x.shape[0],) or not np.isfinite(eps).all() or (eps < 0).any():
        raise ValueError("error_bounds must be finite nonnegative scalar or length N")
    # Numerically safer Euclidean distance calculation.
    with np.errstate(over="ignore", under="ignore",
                     invalid="ignore"):
        differences = x[:, None, :] - c[None, :, :]

        distances = np.hypot.reduce(
            differences,
            axis=2,
            initial=0.0,
        )

    if not np.isfinite(distances).all():
        raise ValueError(
            "Centroid distances exceed the representable "
            "floating-point range. Rescale the input data."
        )
    idx = np.argmin(distances, axis=1)
    top2 = np.partition(distances, 1, axis=1)[:,:2]
    gap = top2[:,1] - top2[:,0]
    with np.errstate(over="ignore"):
        certified = gap > 2.0 * eps

    return certified, gap, idx
