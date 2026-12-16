# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Exact fixed-center radius and representation-storage bounds.

Finite losslessly converted binary64 inputs only. All decisive comparisons
use rational arithmetic; no approximate square root is trusted.
"""
from dataclasses import dataclass
from fractions import Fraction
import struct
import numpy as np
from ._binary64 import lossless_binary64

_MAX_FINITE_BITS = 0x7fefffffffffffff


def _float(bits):
    return struct.unpack('>d', struct.pack('>Q', bits))[0]


def _fraction(value):
    return Fraction.from_float(float(value))


def _square(bits):
    return _fraction(_float(bits)) ** 2


def _last_below(q):
    """Largest nonnegative finite binary64 r with r*r < q, q > 0."""
    lo, hi = 0, _MAX_FINITE_BITS
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _square(mid) < q:
            lo = mid
        else:
            hi = mid - 1
    return _float(lo)


def _ceil_sqrt(q):
    """Smallest nonnegative finite binary64 r with r*r >= q."""
    if q == 0:
        return 0.0
    if q > _square(_MAX_FINITE_BITS):
        raise ValueError('displacement norm has no finite binary64 upper bound')
    lo, hi = 0, _MAX_FINITE_BITS
    while lo < hi:
        mid = (lo + hi) // 2
        if _square(mid) >= q:
            hi = mid
        else:
            lo = mid + 1
    return _float(lo)


def _matrix(value, name):
    a = lossless_binary64(value, name)
    if a.ndim != 2 or not a.shape[0] or not a.shape[1]:
        raise ValueError(f'{name} must be a nonempty matrix')
    return a


@dataclass(frozen=True)
class RadiusResult:
    """Exact squared supremum and largest strictly admissible finite radius.

    Ties have squared supremum zero, unique=False and max_radius=NaN:
    no radius, including zero, certifies a strict assignment. For unique
    assignments, the exact real radius supremum is excluded (closed ball).
    """
    labels: np.ndarray
    unique: np.ndarray
    radius_squared: tuple
    max_radius: np.ndarray


def certified_radius(embeddings, centroids):
    """Compute exact squared bisector-radius supremum for each observation.

    Reference-oriented rational implementation, not a performance claim.
    Does not certify changing centers, preprocessing, or semantic validity.
    """
    x = _matrix(embeddings, 'embeddings')
    c = _matrix(centroids, 'centroids')
    if len(c) < 2 or c.shape[1] != x.shape[1]:
        raise ValueError('require K>=2 and equal feature dimensions')
    centers = [tuple(map(_fraction, row)) for row in c]
    labels = np.empty(len(x), dtype=np.intp)
    unique = np.zeros(len(x), dtype=bool)
    max_radius = np.full(len(x), np.nan, dtype=np.float64)
    squared = []
    for i, row in enumerate(x):
        z = tuple(map(_fraction, row))
        d = [sum((a-b)**2 for a,b in zip(z, center)) for center in centers]
        y = min(range(len(c)), key=d.__getitem__)
        labels[i] = y
        if any(d[j] == d[y] for j in range(len(c)) if j != y):
            squared.append(Fraction(0))
            continue
        q = min((d[j]-d[y])**2 / (4*sum((a-b)**2 for a,b in zip(centers[y],centers[j])))
                for j in range(len(c)) if j != y)
        squared.append(q)
        unique[i] = True
        max_radius[i] = _last_below(q)
    return RadiusResult(labels, unique, tuple(squared), max_radius)


def storage_error_bounds(original, stored):
    """Smallest finite binary64 upper bound on each exact L2 displacement.

    Both matrices denote the actual stored values. Reject lossy conversion
    to binary64, nonfinite values and unrepresentable finite upper bounds.
    """
    a = _matrix(original, 'original')
    b = _matrix(stored, 'stored')
    if a.shape != b.shape:
        raise ValueError('original and stored shapes must match')
    return np.asarray([_ceil_sqrt(sum((_fraction(x)-_fraction(y))**2
                                     for x,y in zip(ar, br)))
                       for ar,br in zip(a,b)], dtype=np.float64)


def quantize_storage(embeddings, dtype='float32'):
    """Return float16/float32 stored array and exact outward L2 bounds.

    Measures the actual conversion, not a bound for arbitrary quantizers.
    Rejects conversion overflow. Original values must be available.
    """
    x = _matrix(embeddings, 'embeddings')
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype('float16'), np.dtype('float32')):
        raise ValueError('dtype must be float16 or float32')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        stored = x.astype(dtype)
    if not np.isfinite(stored).all():
        raise ValueError('storage conversion overflowed; rescale or use higher precision')
    return stored, storage_error_bounds(x, stored)
