# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Fail-closed decision logic. Confidence bounds MUST be justified externally."""
from dataclasses import dataclass
import math
from collections.abc import Mapping
import numpy as np


@dataclass(frozen=True)
class SelectionDecision:
    selected: str
    adopted: bool
    reason: str
    margins: dict


def conservative_adopt(reference_lower_bounds: Mapping[str,float],
                       uniform_lower_bound: float, *,
                       utility_margin: float = 0.0, quality_margin: float = 0.0,
                       candidate="gated", fallback="masking") -> SelectionDecision:
    """Adopt iff ALL externally valid simultaneous lower bounds clear margins.

    This function does not calculate confidence bounds or claim coverage.
    Inputs must correspond to frozen candidates, matched development groups,
    and a valid simultaneous one-sided procedure, not inspected test scores.
    """
    if not reference_lower_bounds:
        raise ValueError("at least one reference is required")
    if not all(math.isfinite(x) and x>=0 for x in (utility_margin,quality_margin)):
        raise ValueError("margins must be finite and nonnegative")
    if not isinstance(candidate, str) or not isinstance(fallback,str) or not candidate or not fallback or candidate==fallback:
        raise ValueError("distinct candidate and fallback names required")
    bounds = dict(reference_lower_bounds)
    if not all(isinstance(k,str) and k for k in bounds):
        raise ValueError("reference names must be nonempty strings")
    values = list(bounds.values()) + [uniform_lower_bound]
    # Treat invalid/incomplete evidence as no adoption rather than guessing.
    if any(v is None or not isinstance(v,(int,float,np.floating)) or not np.isfinite(v) for v in values):
        return SelectionDecision(fallback,False,"missing or invalid lower-bound evidence",bounds)
    accepted = (all(v > utility_margin for v in bounds.values()) and uniform_lower_bound > quality_margin)
    reason = "all supplied simultaneous lower bounds clear margins" if accepted else "one or more lower bounds do not clear prespecified margins"
    return SelectionDecision(candidate if accepted else fallback,accepted,reason,bounds)


def bonferroni_normal_bounds(paired_by_reference: Mapping[str,np.ndarray], alpha=0.05):
    """Descriptive normal-theory simultaneous one-sided LCBs for paired groups.

    CAUTION: This is NOT a general population-coverage guarantee. Group rows
    must be independent and representative, variance and normal approximation
    justified, and contrasts prespecified. Do not use overlapping resplits or
    pooled OCR tokens as independent groups. For confirmatory use validate
    assumptions, target estimand, and all multiplicity family members first.
    """
    from statistics import NormalDist
    if not 0 < alpha < 1 or not paired_by_reference:
        raise ValueError("require 0<alpha<1 and at least one comparison")
    result={}
    critical = NormalDist().inv_cdf(1-alpha/len(paired_by_reference))
    for key, x in paired_by_reference.items():
        a=np.asarray(x,dtype=float)
        if a.ndim != 1 or len(a)<3 or not np.isfinite(a).all():
            raise ValueError("each contrast requires >=3 finite group-level differences")
        result[key]=float(a.mean()-critical*a.std(ddof=1)/np.sqrt(len(a)))
    return result
