# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Exact fixed-centroid decisions for stored float64 inputs and supplied bounds."""
import numpy as np
from ._binary64 import lossless_binary64


def _dyadic(value):
    n, d = float(value).as_integer_ratio()
    return n, d.bit_length() - 1


def exact_integer_centroid_assignment_certificate(embeddings, centroids, error_bounds):
    """Return (certified, indices), matching the rational reference API.

    Uses a common power-of-two grid per observation. Ties select the lowest
    index and are uncertified. Does not establish upstream bound validity.
    Integer bit complexity depends on input exponent range.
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
    pairs = [tuple(map(_dyadic, row)) for row in c]
    base = max(e for row in pairs for _, e in row)
    centers = [tuple(n << (base-e) for n,e in row) for row in pairs]
    certified = np.zeros(len(x), dtype=bool)
    indices = np.empty(len(x), dtype=np.intp)
    for i, row in enumerate(x):
        r = tuple(map(_dyadic, row))
        en, ee = _dyadic(eps[i])
        exponent = max(base, ee, max(e for _,e in r))
        shift = exponent - base
        point = tuple(n << (exponent-e) for n,e in r)
        if shift:
            ds = [sum((a-(b << shift))**2 for a,b in zip(point,center))
                  for center in centers]
        else:
            ds = [sum((a-b)**2 for a,b in zip(point,center))
                  for center in centers]
        first = min(range(len(ds)), key=lambda j: (ds[j], j))
        a = ds[first]
        b = min(v for j,v in enumerate(ds) if j != first)
        t = en << (exponent-ee+1)
        tt = t*t
        q = b-a-tt
        certified[i] = q > 0 and q*q > 4*tt*a
        indices[i] = first
    return certified, indices
