# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Conservative exact certification with bounded point and center uncertainty.

Certificates concern Euclidean nearest-center geometry, not arbitrary model
predict methods, preprocessing, or retraining. False means not established.
"""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from ._binary64 import lossless_binary64
from .numerical_assurance import certified_radius, quantize_storage
from .filtered_geometry import filtered_voronoi_centroid_assignment_certificate


def _matrix(value, name):
    a = lossless_binary64(value, name)
    if a.ndim != 2 or not a.shape[0] or not a.shape[1]:
        raise ValueError(f'{name} must be a nonempty matrix')
    return a


def _bounds(value, size, name):
    a = lossless_binary64(value, name)
    if a.ndim == 0:
        a = np.full(size, a.item(), dtype=np.float64)
    if a.shape != (size,) or (a < 0).any():
        raise ValueError(f'{name} must be nonnegative scalar or length {size}')
    return a


def _f(x):
    return Fraction.from_float(float(x))


def _sq(a, b):
    return sum((u-v)**2 for u,v in zip(a,b))


def _gap_strict(a, b, t):
    # sqrt(b) - sqrt(a) > t iff q>0 and q²>4t²a, t>=0.
    q = b-a-t*t
    return q > 0 and q*q > 4*t*t*a


def certify_center_uncertainty(embeddings, centroids, error_bounds,
                               center_error_bounds=0., *, use_filter=True):
    """Return (certified, labels) for independent closed L2 uncertainty balls.

    error_bounds: scalar or length N; center_error_bounds: scalar or length K.
    Each center can move independently, and a point's displacement is shared
    across competitors. Bounds must be justified by the caller. For a pair
    with both center bounds zero use the exact fixed-center bisector test;
    otherwise use the sufficient distance-gap test with threshold
    2*point_bound + winner_bound + competitor_bound. The latter can abstain
    on stable assignments. With all center bounds zero the existing exact
    geometric engine (optional conservative filter) is used.
    """
    x = _matrix(embeddings, 'embeddings')
    c = _matrix(centroids, 'centroids')
    if len(c) < 2 or x.shape[1] != c.shape[1]:
        raise ValueError('require K>=2 and equal feature dimensions')
    e = _bounds(error_bounds, len(x), 'error_bounds')
    d = _bounds(center_error_bounds, len(c), 'center_error_bounds')
    if not isinstance(use_filter, (bool, np.bool_)):
        raise ValueError('use_filter must be boolean')
    if not d.any():
        return filtered_voronoi_centroid_assignment_certificate(x,c,e,use_filter=use_filter)
    centers = [tuple(map(_f,row)) for row in c]
    delta = tuple(map(_f,d))
    flags = np.zeros(len(x), dtype=bool)
    labels = np.empty(len(x), dtype=np.intp)
    for i,row in enumerate(x):
        z = tuple(map(_f,row))
        eps = _f(e[i])
        ds = [_sq(z,cj) for cj in centers]
        y = min(range(len(c)), key=ds.__getitem__)
        labels[i] = y
        def pair(j, y=y, ds=ds, eps=eps):
            if delta[y] == 0 and delta[j] == 0:
                g = ds[j]-ds[y]
                return g > 0 and g*g > 4*eps*eps*_sq(centers[y],centers[j])
            return _gap_strict(ds[y],ds[j],2*eps+delta[y]+delta[j])
        flags[i] = all(pair(j) for j in range(len(c)) if j != y)
    return flags, labels


@dataclass(frozen=True)
class QuantizationAudit:
    stored_embeddings: np.ndarray
    stored_centroids: np.ndarray
    embedding_bounds: np.ndarray
    center_bounds: np.ndarray
    original_labels: np.ndarray
    stored_labels: np.ndarray
    certified: np.ndarray

    @property
    def label_changed(self):
        return self.original_labels != self.stored_labels


def audit_center_quantization(embeddings, centroids, dtype='float32', *,
                              embedding_dtype=None):
    """Audit actual center storage conversion, optionally convert points too.

    Returns exact nominal geometric labels before and after conversion and
    a sufficient certificate around the stored values covering the originals.
    No claim about runtime floating-point model.predict labels is made.
    """
    x = _matrix(embeddings,'embeddings')
    c = _matrix(centroids,'centroids')
    if len(c) < 2 or x.shape[1] != c.shape[1]:
        raise ValueError('require K>=2 and equal feature dimensions')
    cs, db = quantize_storage(c,dtype)
    if embedding_dtype is None:
        xs, eb = x.copy(), np.zeros(len(x), dtype=np.float64)
    else:
        xs, eb = quantize_storage(x,embedding_dtype)
    _, original = filtered_voronoi_centroid_assignment_certificate(x,c,0.)
    flags, stored = certify_center_uncertainty(xs,cs,eb,db)
    return QuantizationAudit(xs,cs,eb,db,original,stored,flags)


class CentroidAuditor:
    """Snapshot finite Euclidean centers; audit in their feature coordinates.

    Not a predictor wrapper. Refitting a model requires a fresh snapshot.
    """
    def __init__(self, centroids):
        c = _matrix(centroids,'centroids')
        if len(c) < 2:
            raise ValueError('require at least two centers')
        self._centroids = c.copy()
        self._centroids.setflags(write=False)

    @property
    def centroids(self):
        return self._centroids.copy()

    @classmethod
    def from_sklearn(cls, model):
        from sklearn.cluster import KMeans, MiniBatchKMeans
        from sklearn.utils.validation import check_is_fitted
        if type(model) not in (KMeans, MiniBatchKMeans):
            raise TypeError('expected fitted sklearn KMeans or MiniBatchKMeans; pass centers explicitly for other Euclidean models')
        check_is_fitted(model, 'cluster_centers_')
        return cls(model.cluster_centers_)

    @classmethod
    def from_faiss(cls, index):
        """Snapshot a CPU FAISS IndexFlatL2 centroid index.

        Certification concerns the exact Euclidean geometry
        of reconstructed stored vectors, not the numerical
        accuracy of FAISS search itself. Create a new auditor
        after changing the index.
        """
        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "FAISS is required for this adapter"
            ) from exc

        if type(index) is not faiss.IndexFlatL2:
            raise TypeError(
                "Expected a CPU FAISS IndexFlatL2 index"
            )

        if index.metric_type != faiss.METRIC_L2:
            raise ValueError("Expected the squared-L2 metric")

        if index.ntotal < 2 or index.d < 1:
            raise ValueError(
                "At least two indexed vectors are required"
            )

        centers = index.reconstruct_n(
            0, int(index.ntotal)
        )

        return cls(centers)

    def certify(self, embeddings, error_bounds, center_error_bounds=0., *, use_filter=True):
        return certify_center_uncertainty(embeddings,self._centroids,error_bounds,
                                          center_error_bounds,use_filter=use_filter)

    def radius(self, embeddings):
        return certified_radius(embeddings,self._centroids)

    def audit_quantization(self, embeddings, dtype='float32', *, embedding_dtype=None):
        return audit_center_quantization(embeddings,self._centroids,dtype,
                                         embedding_dtype=embedding_dtype)
