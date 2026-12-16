# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Exact fixed-centroid decisions for stored binary64 inputs.

The caller must supply a valid displacement bound. This module does not
validate how that bound was computed, nor guarantee semantic correctness.
"""
from fractions import Fraction

import numpy as np
from ._binary64 import lossless_binary64


def _fraction(v):
    return Fraction.from_float(float(v))


def exact_centroid_assignment_certificate(embeddings, centroids, error_bounds):
    """Return (certified, indices) using exact rational arithmetic.

    Inputs must convert losslessly to finite float64 before exact evaluation.
    A scalar error bound or a vector of length N is accepted. Ties select
    the lowest centroid index and are never certified. Unlike the fast
    API, no approximate distance gap is returned. Runtime is O(N*K*D)
    rational operations; use this as an opt-in reference for small audits.
    """
    x = lossless_binary64(embeddings, 'embeddings')
    c = lossless_binary64(centroids, 'centroids')
    if (x.ndim != 2 or c.ndim != 2 or x.shape[0] == 0
            or x.shape[1] == 0 or c.shape[0] < 2
            or x.shape[1] != c.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(c).all()):
        raise ValueError('expected finite nonempty (N,D) and (K,D), K>=2')
    eps = lossless_binary64(error_bounds, 'error_bounds')
    if eps.ndim == 0:
        eps = np.full(x.shape[0], eps.item(), dtype=np.float64)
    if (eps.shape != (x.shape[0],) or not np.isfinite(eps).all()
            or (eps < 0).any()):
        raise ValueError('error_bounds must be finite nonnegative scalar or length N')
    centers = [tuple(map(_fraction, row)) for row in c]
    certified = np.zeros(len(x), dtype=bool)
    indices = np.empty(len(x), dtype=np.intp)
    for i, row in enumerate(x):
        r = tuple(map(_fraction, row))
        ds = [sum(((a-b)**2 for a,b in zip(r, center)), Fraction(0))
              for center in centers]
        first, second = sorted(range(len(ds)), key=lambda j: (ds[j], j))[:2]
        a, b = ds[first], ds[second]
        t = 2 * _fraction(eps[i])
        q = b - a - t*t
        certified[i] = q > 0 and q*q > 4*t*t*a
        indices[i] = first
    return certified, indices
