# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Reproducible fixed-mask audit on a derived three-view digit representation.
Not a natural multimodal benchmark or a guarantee for changing masks/centroids.
"""
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import adjusted_rand_score
from bargcc import (BARGCCKMeans, certified_weights, fuse_blocks,
                    block_perturbation_bound, centroid_assignment_certificate)


def main():
    rng = np.random.default_rng(42)
    data = load_digits()
    # Three nonoverlapping pixel blocks of widths 24, 24 and 16.
    views = [data.data[:, :24], data.data[:, 24:48], data.data[:, 48:]]
    views = [v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.) for v in views]
    train, test = train_test_split(np.arange(len(data.data)), test_size=.2,
                                  random_state=42, stratify=data.target)
    mask = rng.random((len(data.data), 3)) > .2
    mask[~mask.any(axis=1), 0] = True
    # Controlled scores, not fitted reliability estimates or semantic labels.
    scores = rng.uniform(.1, .9, size=mask.shape)
    kappa, rho = .7, .1
    model = BARGCCKMeans(n_clusters=10, kappa=kappa, rho=rho, random_state=42)
    model.fit(([v[train] for v in views], mask[train], scores[train]))
    x, m, s = [v[test] for v in views], mask[test], scores[test]
    z, a, cert = fuse_blocks(x, m, s, kappa=kappa, rho=rho)
    delta = .1
    eps = np.array([block_perturbation_bound(1., int(n), kappa, delta) for n in m.sum(1)])
    ok, gap, labels = centroid_assignment_certificate(z, model.cluster_centers_, eps)
    sampled = 0
    violations = 0
    certified_label_changes = 0
    max_ratio = 0.
    for _ in range(100):
        p = np.clip(s + rng.uniform(-delta, delta, size=s.shape), 0, 1)
        zp, _, _ = fuse_blocks(x, m, p, kappa=kappa, rho=rho)
        drift = np.linalg.norm(zp-z, axis=1)
        _, _, lp = centroid_assignment_certificate(zp, model.cluster_centers_, 0.)
        sampled += len(test)
        violations += int(np.sum(drift > eps + 1e-12))
        certified_label_changes += int(np.sum(ok & (lp != labels)))
        max_ratio = max(max_ratio, float((drift/eps).max()))
    uniform = BARGCCKMeans(n_clusters=10, kappa=0., random_state=42)
    uniform.fit(([v[train] for v in views], mask[train], scores[train]))
    result = dict(samples=len(data.data), train_rows=len(train), heldout_rows=len(test),
                  seed=42, kappa=kappa, rho=rho, certified_floor=cert.certified,
                  min_active_weight=float(a[m].min()), score_error=delta,
                  certified_rows=int(ok.sum()), sampled_checks=sampled,
                  drift_bound_violations=violations, certified_label_changes=certified_label_changes,
                  max_observed_drift_to_bound_ratio=max_ratio,
                  gated_ari=float(adjusted_rand_score(data.target[test], labels)),
                  uniform_ari=float(adjusted_rand_score(data.target[test], uniform.predict((x,m,s)))))
    print(json.dumps(result, indent=2))
    assert cert.certified and violations == 0 and certified_label_changes == 0

if __name__ == '__main__':
    main()
