# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Exact strict fixed-centroid stability on stored binary64 inputs.

The caller supplies a valid Euclidean displacement bound. This does not
cover centroid refitting, changes in masks, or upstream numerical errors.
"""
import numpy as np
from ._binary64 import lossless_binary64


def _dyadic(value):
    numerator, denominator = float(value).as_integer_ratio()
    return numerator, denominator.bit_length() - 1


def exact_voronoi_centroid_assignment_certificate(embeddings, centroids, error_bounds):
    """Return (certified, indices) for strict stability on closed L2 balls.

    Inputs must convert losslessly to finite binary64; require N,D>=1 and K>=2.
    Bounds are a nonnegative scalar or vector of length N. The lowest
    centroid index wins a nominal tie, which is always uncertified.
    True iff the unique nominal nearest centroid remains uniquely nearest
    throughout the specified closed Euclidean ball. Python integer arithmetic
    evaluates the predicate exactly; no square root or tolerance is used.
    """
    x = lossless_binary64(embeddings, 'embeddings')
    c = lossless_binary64(centroids, 'centroids')
    if (x.ndim != 2 or c.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0
            or c.shape[0] < 2 or x.shape[1] != c.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(c).all()):
        raise ValueError('expected finite nonempty (N,D) and (K,D), K>=2')
    eps = lossless_binary64(error_bounds, 'error_bounds')
    if eps.ndim == 0:
        eps = np.full(x.shape[0], eps.item(), dtype=np.float64)
    if eps.shape != (len(x),) or not np.isfinite(eps).all() or (eps < 0).any():
        raise ValueError('error_bounds must be finite nonnegative scalar or length N')
    pairs = [tuple(map(_dyadic, center)) for center in c]
    base = max(e for row in pairs for _, e in row)
    centers = [tuple(n << (base-e) for n,e in row) for row in pairs]
    flags = np.zeros(len(x), dtype=bool)
    labels = np.empty(len(x), dtype=np.intp)
    for i, row in enumerate(x):
        p = tuple(map(_dyadic, row))
        en, ee = _dyadic(eps[i])
        exponent = max(base, ee, max(e for _,e in p))
        shift = exponent - base
        point = tuple(n << (exponent-e) for n,e in p)
        cc = [tuple(n << shift for n in center) for center in centers] if shift else centers
        ds = [sum((a-b)**2 for a,b in zip(point, center)) for center in cc]
        y = min(range(len(ds)), key=ds.__getitem__)
        labels[i] = y
        e_int = en << (exponent-ee)
        factor = 4 * e_int * e_int
        flags[i] = all(
            ds[j] > ds[y] and (ds[j]-ds[y])**2 > factor * sum(
                (a-b)**2 for a,b in zip(cc[j], cc[y]))
            for j in range(len(cc)) if j != y
        )
    return flags, labels
