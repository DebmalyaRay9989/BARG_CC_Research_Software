# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Conservative binary64 bounds for ideal fixed-mask BARG-CC fusion.

Inputs are converted to stored binary64 values before exact arithmetic.
Does not bound floating-point errors in the computed fusion or score pipeline.
"""
from fractions import Fraction
import math
import operator
import struct
import numpy as np

_MAX_BITS = 0x7fefffffffffffff


def _float_from_bits(bits):
    return struct.unpack('>d', struct.pack('>Q', bits))[0]


def _nonnegative(value, name):
    v = float(value)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return Fraction(v)


def _ceil_sqrt_binary64(square):
    """Least nonnegative finite binary64 whose exact square >= square."""
    if square == 0:
        return 0.0
    if square > Fraction(_float_from_bits(_MAX_BITS))**2:
        raise OverflowError('no finite binary64 upper bound exists')
    lo, hi = 0, _MAX_BITS
    while lo < hi:
        mid = (lo + hi) // 2
        if Fraction(_float_from_bits(mid))**2 >= square:
            hi = mid
        else:
            lo = mid + 1
    return _float_from_bits(lo)


def conservative_view_norm(vector):
    """Least finite binary64 upper bound of the exact Euclidean norm."""
    x = np.asarray(vector, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError('expected finite nonempty one-dimensional vector')
    return _ceil_sqrt_binary64(sum((Fraction(float(v))**2 for v in x), Fraction(0)))


def conservative_block_perturbation_bound(max_view_norm, n_available, kappa, score_error):
    """Round the analytical bound upwards exactly, for binary64 R, kappa, delta.

    R must already upper-bound all active ideal block norms. For M=1 the
    ideal displacement is exactly zero. M must be a positive integer.
    Raises OverflowError if no finite binary64 upper bound exists.
    """
    r = _nonnegative(max_view_norm, 'max_view_norm')
    k = _nonnegative(kappa, 'kappa')
    d = _nonnegative(score_error, 'score_error')
    if isinstance(n_available, (bool, np.bool_)):
        raise ValueError('n_available must be a positive integer')
    try:
        m = operator.index(n_available)
    except TypeError:
        raise ValueError('n_available must be a positive integer') from None
    if m < 1:
        raise ValueError('n_available must be a positive integer')
    if m == 1:
        return 0.0
    square = r*r*m*min((k*d)**2, Fraction(2))
    return _ceil_sqrt_binary64(square)
