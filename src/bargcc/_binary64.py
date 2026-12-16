# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Lossless conversion at certificate boundaries (candidate, MIT)."""
import numpy as np


def lossless_binary64(value, name='input'):
    """Accept finite real integer/float values exactly representable in binary64.

    Preserve individual scalar types in Python sequences before conversion.
    Already-rounded upstream arrays cannot be reconstructed by this routine.
    Decimal, Fraction, complex, string, boolean and masked values are rejected.
    """
    def fail():
        raise ValueError(f'{name} must contain finite real values exactly representable in binary64; explicitly convert upstream if stored-float semantics are intended')

    if np.ma.isMaskedArray(value):
        fail()
    try:
        a = np.asarray(value) if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
    except (TypeError, ValueError, OverflowError):
        fail()
    if a.dtype.kind == 'f':
        with np.errstate(all='ignore'):
            b = a.astype(np.float64, copy=False)
            if not np.isfinite(b).all() or not np.equal(a, b.astype(a.dtype)).all():
                fail()
        return b
    if a.dtype.kind in 'iu':
        # Integers with magnitude <= 2**53 are all exactly representable.
        if a.size == 0 or (a.max() <= 2**53 and (a.dtype.kind == 'u' or a.min() >= -2**53)):
            return a.astype(np.float64)
    elif a.dtype.kind != 'O':
        fail()
    b = np.empty(a.shape, dtype=np.float64)
    for idx, v in np.ndenumerate(a):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer, float, np.floating)):
            fail()
        try:
            f = float(v)
        except (TypeError, ValueError, OverflowError):
            fail()
        if not np.isfinite(f):
            fail()
        if isinstance(v, (int, np.integer)):
            # Python integer comparison, not NumPy's potentially lossy promotion.
            if int(v) != int(f):
                fail()
        elif isinstance(v, np.floating):
            if v != type(v)(f):
                fail()
        elif v != f:
            fail()
        b[idx] = f
    return b
