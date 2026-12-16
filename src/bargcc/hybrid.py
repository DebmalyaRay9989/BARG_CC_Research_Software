# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Interval-filtered exact fixed-centroid certification for binary64 inputs.

The interval path assumes IEEE-754 binary64 round-to-nearest basic arithmetic,
correctly rounded square root and gradual underflow. Set use_filter=False to
bypass these assumptions and use the exact integer path for every row.
The supplied displacement bounds must already be valid.
"""
import operator
import numpy as np
from ._binary64 import lossless_binary64
from .exact_integer import exact_integer_centroid_assignment_certificate


def _down(a):
    return np.nextafter(a, -np.inf)


def _up(a):
    return np.nextafter(a, np.inf)


def _sum_nonnegative(a, upper):
    """Pairwise interval endpoint sums; round outwards at each addition."""
    while a.shape[-1] > 1:
        n = a.shape[-1]
        pairs = a[..., :n - n % 2:2] + a[..., 1:n:2]
        pairs = _up(pairs) if upper else np.maximum(0., _down(pairs))
        a = np.concatenate((pairs, a[..., -1:]), axis=-1) if n % 2 else pairs
    return a[..., 0]


def _distance_intervals(x, c):
    with np.errstate(all='ignore'):
        d = np.abs(x[:, None, :] - c[None, :, :])
        lo = np.maximum(0., _down(d))
        hi = _up(d)
        lo = np.maximum(0., _down(lo * lo))
        hi = _up(hi * hi)
        lo = np.maximum(0., _down(np.sqrt(_sum_nonnegative(lo, False))))
        hi = _up(np.sqrt(_sum_nonnegative(hi, True)))
    return lo, hi


def hybrid_centroid_assignment_certificate(embeddings, centroids, error_bounds,
                                           *, batch_size=128, use_filter=True,
                                           return_diagnostics=False):
    """Return (certified, indices), optionally followed by a diagnostics dict.

    Only resolve a row by the interval filter when the nearest centroid is
    uniquely established and the strict gap predicate is proven true or false.
    All other rows use exact dyadic integers, including ties and nonfinite
    interval endpoints. No approximate gap is returned. Lossless input conversion to
    float64 precedes both paths.
    """
    x = lossless_binary64(embeddings, 'embeddings')
    c = lossless_binary64(centroids, 'centroids')
    if (x.ndim != 2 or c.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0
            or c.shape[0] < 2 or x.shape[1] != c.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(c).all()):
        raise ValueError('expected finite nonempty (N,D) and (K,D), K>=2')
    eps = lossless_binary64(error_bounds, 'error_bounds')
    if eps.ndim == 0:
        eps = np.full(len(x), eps.item(), dtype=np.float64)
    if eps.shape != (len(x),) or not np.isfinite(eps).all() or (eps < 0).any():
        raise ValueError('error_bounds must be finite nonnegative scalar or length N')
    try:
        if isinstance(batch_size, (bool, np.bool_)):
            raise TypeError
        batch_size = operator.index(batch_size)
        if batch_size < 1:
            raise TypeError
    except TypeError:
        raise ValueError('batch_size must be a positive integer') from None
    if not isinstance(use_filter, (bool, np.bool_)):
        raise ValueError('use_filter must be boolean')
    certified = np.zeros(len(x), dtype=bool)
    indices = np.empty(len(x), dtype=np.intp)
    fast_count = 0
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        point, e = x[start:stop], eps[start:stop]
        solved = np.zeros(len(point), dtype=bool)
        if use_filter:
            lo, hi = _distance_intervals(point, c)
            row = np.arange(len(point))
            j = np.argmin(hi, axis=1)
            first_lo, first_hi = lo[row, j].copy(), hi[row, j].copy()
            finite = np.isfinite(lo).all(axis=1) & np.isfinite(hi).all(axis=1)
            lo[row, j] = np.inf
            hi[row, j] = np.inf
            next_lo, next_hi = lo.min(axis=1), hi.min(axis=1)
            unique = first_hi < next_lo
            with np.errstate(all='ignore'):
                gap_lo = _down(next_lo - first_hi)
                gap_hi = _up(next_hi - first_lo)
                threshold = 2. * e
            yes = gap_lo > threshold
            no = gap_hi <= threshold
            solved = finite & np.isfinite(threshold) & unique & (yes | no)
            certified[start:stop][solved] = yes[solved]
            indices[start:stop][solved] = j[solved]
            fast_count += int(solved.sum())
        unresolved = ~solved
        if unresolved.any():
            a, b = exact_integer_centroid_assignment_certificate(point[unresolved], c, e[unresolved])
            certified[start:stop][unresolved] = a
            indices[start:stop][unresolved] = b
    if return_diagnostics:
        return certified, indices, {'interval_rows': fast_count, 'exact_rows': len(x)-fast_count, 'total_rows': len(x)}
    return certified, indices
