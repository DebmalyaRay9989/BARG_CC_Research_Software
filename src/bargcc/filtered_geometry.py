# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Conservative filter for exact fixed-center Voronoi audits (candidate, MIT).

Assumes IEEE binary64 round-to-nearest basic arithmetic and correctly rounded
sqrt; use_filter=False bypasses the filter. No BLAS-based distance identity.
See FILTER_PROOF.md for the normal-range guard and error budget.
"""
import operator
import numpy as np
from ._binary64 import lossless_binary64
from .voronoi import exact_voronoi_centroid_assignment_certificate

_MIN = 2.0**-448
_MAX = 2.0**448


def _safe(a):
    m = np.abs(a)
    return ((m == 0) | ((m >= _MIN) & (m <= _MAX))).all(axis=-1)


def _distance_intervals(x, c):
    # All nonzero differences and their squares are normal under _safe.
    delta = x[:, None, :] - c[None, :, :]
    np.square(delta, out=delta)
    d = np.sum(delta, axis=-1, dtype=np.float64)
    # Generous relative enclosure: 8u*(D+8), with u=2^-53.
    eta = (x.shape[1] + 8) * 2.0**-50
    lo = np.maximum(0., np.nextafter(d * (1. - eta), -np.inf))
    hi = np.nextafter(d * (1. + eta), np.inf)
    # Zero sums in the guarded domain are exactly zero.
    hi[d == 0.] = 0.
    return lo, hi


def _resolve(z, c, r):
    lo, hi = _distance_intervals(z, c)
    i = np.arange(len(z))
    y = np.argmin(hi, axis=1)
    yl, yh = lo[i, y].copy(), hi[i, y].copy()
    # Distance-gap interval in squared distance units.
    gl = np.nextafter(lo - yh[:, None], -np.inf)
    gh = np.nextafter(hi - yl[:, None], np.inf)
    gl[i, y] = np.inf
    gh[i, y] = np.inf
    unique = (gl > 0.).all(axis=1)
    # Squared center-pair distances for candidate winners only.
    ll, lh = _distance_intervals(c[y], c)
    sl = np.maximum(0., np.nextafter(np.sqrt(ll), -np.inf))
    sh = np.nextafter(np.sqrt(lh), np.inf)
    sh[lh == 0.] = 0.
    tl = np.maximum(0., np.nextafter((2. * r[:, None]) * sl, -np.inf))
    th = np.nextafter((2. * r[:, None]) * sh, np.inf)
    th[(r == 0.), :] = 0.
    # Self comparison is ignored. Strict certification requires every competitor.
    yes = gl > th
    no = gh <= tl
    yes[i, y] = True
    no[i, y] = False
    good = yes.all(axis=1)
    bad = no.any(axis=1)
    finite = np.isfinite(lo).all(axis=1) & np.isfinite(hi).all(axis=1) & np.isfinite(tl).all(axis=1) & np.isfinite(th).all(axis=1)
    solved = finite & unique & (good | bad)
    return solved, good, y


def filtered_voronoi_centroid_assignment_certificate(
        embeddings, centroids, error_bounds, *, batch_size=128,
        use_filter=True, return_diagnostics=False):
    """Return exact geometric (flags, labels), optionally diagnostics.

    Only proven interval decisions bypass exact integer arithmetic. All other
    rows, including nominal ties, extreme magnitudes, and near-boundary
    comparisons, use the released direct exact predicate. A valid supplied
    radius and fixed centers remain required. Input conversion is lossless.
    """
    x = lossless_binary64(embeddings, 'embeddings')
    c = lossless_binary64(centroids, 'centroids')
    r = lossless_binary64(error_bounds, 'error_bounds')
    if (x.ndim != 2 or c.ndim != 2 or not len(x) or not x.shape[1]
            or len(c) < 2 or x.shape[1] != c.shape[1]):
        raise ValueError('expected nonempty (N,D), (K,D), K>=2')
    if r.ndim == 0:
        r = np.full(len(x), r.item())
    if r.shape != (len(x),) or (r < 0).any():
        raise ValueError('error_bounds must be a nonnegative scalar or length N')
    if isinstance(batch_size, (bool, np.bool_)):
        raise ValueError('batch_size must be a positive integer')
    try:
        batch_size = operator.index(batch_size)
    except TypeError:
        raise ValueError('batch_size must be a positive integer') from None
    if batch_size < 1 or not isinstance(use_filter, (bool, np.bool_)):
        raise ValueError('invalid batch_size or use_filter')
    flags = np.zeros(len(x), dtype=bool)
    labels = np.empty(len(x), dtype=np.intp)
    # Limit temporary distance tensor to approximately 16 MiB (one row minimum).
    batch_size = min(batch_size, max(1, 2**21 // (len(c)*x.shape[1])))
    allow = use_filter and x.shape[1] <= 2**20 and bool(_safe(c).all())
    n_fast = 0
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        zz, rr = x[start:stop], r[start:stop]
        resolved = np.zeros(len(zz), dtype=bool)
        if allow:
            eligible = np.flatnonzero(_safe(zz) & _safe(rr[:, None]))
            if eligible.size:
                with np.errstate(all='ignore'):
                    ok, cert, y = _resolve(zz[eligible], c, rr[eligible])
                sel = eligible[ok]
                resolved[sel] = True
                flags[start + sel] = cert[ok]
                labels[start + sel] = y[ok]
                n_fast += len(sel)
        pending = np.flatnonzero(~resolved)
        if pending.size:
            f, y = exact_voronoi_centroid_assignment_certificate(zz[pending], c, rr[pending])
            flags[start + pending] = f
            labels[start + pending] = y
    if return_diagnostics:
        return flags, labels, {'interval_rows': int(n_fast), 'exact_rows': int(len(x)-n_fast), 'total_rows': len(x)}
    return flags, labels
