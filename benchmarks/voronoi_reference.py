# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Independent Fraction midpoint oracle and legacy gap predicate."""
from fractions import Fraction as F


def reference(point, centers, radius):
    z = tuple(F(float(v)) for v in point)
    cs = [tuple(F(float(v)) for v in c) for c in centers]
    r = F(float(radius))
    distances = [sum((a-b)**2 for a,b in zip(z,c)) for c in cs]
    y = min(range(len(cs)), key=distances.__getitem__)
    # Signed inner product with the normal of each midpoint hyperplane.
    ok = True
    for j, c in enumerate(cs):
        if j == y:
            continue
        normal = tuple(b-a for a,b in zip(cs[y],c))
        signed = sum(((a+b)/2-v)*n for a,b,v,n in zip(cs[y],c,z,normal))
        norm2 = sum(n*n for n in normal)
        ok &= signed > 0 and signed*signed > r*r*norm2
    a,b = sorted(distances)[:2]
    t = 2*r
    q = b-a-t*t
    gap = q > 0 and q*q > 4*t*t*a
    return bool(ok), y, bool(gap)
