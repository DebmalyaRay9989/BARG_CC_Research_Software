# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""BARG-CC research API. No empirical performance claims are implied."""
from .core import (ParticipationCertificate, certified_strength, masked_softmax,
    certified_weights, fuse_blocks, block_perturbation_bound,
    centroid_assignment_certificate, validate_multiview)
from .estimators import BARGCCTransformer, BARGCCKMeans
from .selection import SelectionDecision, conservative_adopt, bonferroni_normal_bounds
__version__ = "0.1.9"
__all__ = ["ParticipationCertificate", "certified_strength", "masked_softmax",
"certified_weights", "fuse_blocks", "block_perturbation_bound", "centroid_assignment_certificate",
"validate_multiview", "BARGCCTransformer", "BARGCCKMeans", "SelectionDecision",
"conservative_adopt", "bonferroni_normal_bounds"]

from .voronoi_cached import PreparedVoronoiCertificate
from .filtered_geometry import filtered_voronoi_centroid_assignment_certificate
__all__ += ["PreparedVoronoiCertificate", "filtered_voronoi_centroid_assignment_certificate"]

from .numerical_assurance import RadiusResult, certified_radius, storage_error_bounds, quantize_storage
__all__ += ["RadiusResult", "certified_radius", "storage_error_bounds", "quantize_storage"]

from .unified_assurance import CentroidAuditor, QuantizationAudit, certify_center_uncertainty, audit_center_quantization
__all__ += ["CentroidAuditor", "QuantizationAudit", "certify_center_uncertainty", "audit_center_quantization"]
