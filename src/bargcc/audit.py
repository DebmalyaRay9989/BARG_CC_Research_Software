# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Fixed-mask, frozen-feature, fixed-centroid research audits.

Scores and masks are supplied by the caller. Labels are used only for optional
held-out metrics, never for fitting. Sampling is diagnostic, not a proof.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from .core import (validate_multiview, fuse_blocks, block_perturbation_bound,
                   centroid_assignment_certificate)


def audit_partition(views, mask, scores, train, test, *, n_clusters,
                    kappa=.7, rho=.1, radii=(0., .05, .1, .2), draws=20,
                    seed=42, labels=None, dimension_balance=False):
    """Compare uniform/gated K-means; audit gated assignments on held-out rows.

    Input matrices must already have aligned rows and frozen preprocessing.
    Indices must be unique, nonempty and disjoint. No row normalization after
    fusion is allowed by this interface, so the displacement bound applies to
    the representation actually audited. Returns JSON-compatible records.
    """
    views, mask = validate_multiview(views, mask)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != mask.shape or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('scores must match mask and be finite in [0,1]')
    n = len(mask)
    def indices(x):
        x = np.asarray(x)
        if x.ndim != 1 or x.size == 0 or x.dtype.kind not in 'iu' or (x < 0).any() or (x >= n).any() or len(np.unique(x)) != len(x):
            raise ValueError('split indices must be unique nonempty in-range integers')
        return x
    train, test = indices(train), indices(test)
    if np.intersect1d(train, test).size:
        raise ValueError('training and held-out rows overlap')
    if not isinstance(n_clusters, (int, np.integer)) or isinstance(n_clusters, bool) or not 2 <= n_clusters <= len(train):
        raise ValueError('require 2 <= n_clusters <= training rows')
    if not isinstance(draws, (int, np.integer)) or isinstance(draws, bool) or draws < 1:
        raise ValueError('draws must be a positive integer')
    radii = np.asarray(list(radii), dtype=float)
    if radii.ndim != 1 or not len(radii) or not np.isfinite(radii).all() or ((radii < 0) | (radii > 1)).any() or len(np.unique(radii)) != len(radii):
        raise ValueError('radii must be unique finite values in [0,1]')
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != (n,):
            raise ValueError('labels must contain one value per row')
    xtr, xte = [v[train] for v in views], [v[test] for v in views]
    mt, st = mask[test], scores[test]
    metrics = {}
    for method, strength, floor in [('uniform', 0., None), ('gated', kappa, rho)]:
        ztr, _, _ = fuse_blocks(xtr, mask[train], scores[train], kappa=strength, rho=floor, dimension_balance=dimension_balance)
        z, a, cert = fuse_blocks(xte, mt, st, kappa=strength, rho=floor, dimension_balance=dimension_balance)
        model = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(ztr)
        _, _, pred = centroid_assignment_certificate(z, model.cluster_centers_, 0.)
        metrics[method] = {'min_active_weight': float(a[mt].min()), 'participation_floor_certified': bool(cert.certified)}
        if labels is not None:
            metrics[method].update(ari=float(adjusted_rand_score(labels[test], pred)), nmi=float(normalized_mutual_info_score(labels[test], pred)))
    # Last loop iteration is gated. Per-row norm of largest available scaled block.
    norms = np.column_stack([np.linalg.norm(v, axis=1) / (np.sqrt(v.shape[1]) if dimension_balance else 1.) for v in xte])
    R = np.max(np.where(mt, norms, 0.), axis=1)
    if not np.isfinite(R).all():
        raise ValueError('nonfinite view norms; rescale inputs')
    rng = np.random.default_rng(seed)
    audits = []
    for delta in sorted(radii):
        eps = np.array([block_perturbation_bound(r, int(m), kappa, delta) for r, m in zip(R, mt.sum(1))])
        ok, gap, base = centroid_assignment_certificate(z, model.cluster_centers_, eps)
        violations = changes = 0
        max_drift = 0.
        for _ in range(draws):
            p = np.clip(st + rng.uniform(-delta, delta, size=st.shape), 0., 1.)
            zp, _, _ = fuse_blocks(xte, mt, p, kappa=kappa, rho=rho, dimension_balance=dimension_balance)
            drift = np.linalg.norm(zp - z, axis=1)
            _, _, lp = centroid_assignment_certificate(zp, model.cluster_centers_, 0.)
            violations += int(np.sum(drift > eps + 1e-12))
            changes += int(np.sum(ok & (lp != base)))
            max_drift = max(max_drift, float(drift.max()))
        audits.append(dict(score_error=float(delta), certified_rows=int(ok.sum()),
            coverage=float(ok.mean()), sampled_checks=int(draws*len(test)),
            observed_bound_violations=violations, certified_label_changes=changes,
            max_observed_drift=max_drift, min_centroid_gap=float(gap.min())))
    return dict(seed=int(seed), train_rows=len(train), heldout_rows=len(test),
                kappa=float(kappa), rho=None if rho is None else float(rho),
                dimension_balance=bool(dimension_balance), draws=int(draws),
                metrics=metrics, audits=audits,
                scope='fixed mask, frozen feature blocks, fixed fitted centroids; float64 diagnostics, not outward-rounded')
