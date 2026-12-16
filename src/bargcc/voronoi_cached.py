# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Prepared exact Voronoi certification for fixed binary64 centroids.

All comparisons use Python integers; no upstream error-bound guarantee.
Centroids are snapshotted on construction. Storage O(KD+K^2).
"""
import numpy as np
from ._binary64 import lossless_binary64


def _dyadic(v):
    n, d = float(v).as_integer_ratio()
    return n, d.bit_length() - 1


class PreparedVoronoiCertificate:
    """Reuse exact centroid coordinates and pairwise squared distances.

    ``certify`` returns boolean flags and lowest-index nominal assignments.
    A tie is uncertified. Do not reuse a prepared object after a centroid
    refit: construct a new object. The input centroid array is not retained.
    """
    def __init__(self, centroids):
        c = lossless_binary64(centroids, 'centroids')
        if c.ndim != 2 or c.shape[0] < 2 or c.shape[1] == 0 or not np.isfinite(c).all():
            raise ValueError('expected finite (K,D), K>=2, D>=1')
        self._dimension = c.shape[1]
        pairs = [tuple(map(_dyadic, row)) for row in c]
        self._base = max(e for row in pairs for _, e in row)
        self._centers = tuple(tuple(n << (self._base-e) for n,e in row) for row in pairs)
        k = len(self._centers)
        distances = [[0]*k for _ in range(k)]
        for j in range(k):
            for y in range(j):
                distances[j][y] = distances[y][j] = sum((a-b)**2 for a,b in zip(self._centers[j],self._centers[y]))
        self._distances = tuple(tuple(row) for row in distances)

    def certify(self, embeddings, error_bounds):
        x = lossless_binary64(embeddings, 'embeddings')
        if x.ndim != 2 or len(x)==0 or x.shape[1]!=self._dimension or not np.isfinite(x).all():
            raise ValueError('expected finite nonempty (N,D) matching centroids')
        eps = lossless_binary64(error_bounds, 'error_bounds')
        if eps.ndim == 0:
            eps = np.full(len(x),eps.item(),dtype=np.float64)
        if eps.shape != (len(x),) or not np.isfinite(eps).all() or (eps<0).any():
            raise ValueError('error_bounds must be finite nonnegative scalar or length N')
        flags = np.zeros(len(x),dtype=bool)
        labels = np.empty(len(x),dtype=np.intp)
        base, centers, distances = self._base,self._centers,self._distances
        for i,row in enumerate(x):
            p = tuple(map(_dyadic,row))
            en,ee = _dyadic(eps[i])
            # The point/centroid grid need not include the radius exponent.
            s = max(base,max(e for _,e in p))
            shift = s-base
            point = tuple(n << (s-e) for n,e in p)
            ds = [sum((a-(b << shift))**2 for a,b in zip(point,c)) for c in centers] if shift else [sum((a-b)**2 for a,b in zip(point,c)) for c in centers]
            y = min(range(len(ds)),key=ds.__getitem__)
            labels[i] = y
            a = ds[y]
            if en == 0:
                flags[i] = all(v>a for j,v in enumerate(ds) if j!=y)
                continue
            # g=(ds[j]-a)*2^-2s, d2=distances[y][j]*2^-2base,
            # eps=en*2^-ee. Compare exactly after moving powers of two.
            exponent = 4*s-2*base-2*ee
            left_shift = max(0,-exponent)
            right_factor = (4*en*en) << max(0,exponent)
            flags[i] = all(v>a and (((v-a)**2)<<left_shift)>right_factor*distances[y][j] for j,v in enumerate(ds) if j!=y)
        return flags,labels


def exact_cached_voronoi_centroid_assignment_certificate(embeddings,centroids,error_bounds):
    """One-shot convenience interface including preparation cost."""
    return PreparedVoronoiCertificate(centroids).certify(embeddings,error_bounds)
