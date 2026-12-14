# Numerical guarantees and limitations

## Exact fixed-center predicate

For a finite stored embedding z and at least two finite stored centers, define squared distances D_j = ||z-c_j||². Let y be the smallest index minimizing D_j. For each j != y, let g_j = D_j-D_y and L_j = ||c_j-c_y||². For a supplied finite nonnegative Euclidean radius e, strict nearest-center stability on the closed ball is equivalent to

    g_j > 0 and g_j² > 4 e² L_j, for all j != y.

Indeed, the squared-distance difference is affine in the displacement; its minimum on the ball is g_j - 2 e sqrt(L_j). The strict inequality excludes boundary contact. Nominal ties are never certified, even at radius zero. Integer arithmetic on dyadic representations evaluates the direct predicate exactly. Inputs must convert losslessly to finite binary64. The enhanced source rejects lossy integer conversions rather than silently rounding them.

The interval filter resolves only provable decisions under its documented IEEE binary64 arithmetic assumptions, with direct exact fallback on unresolved rows, ties and out-of-range magnitudes. The caller may disable filtering via `use_filter=False`. See the [implementation](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/0cc114e8cbfa73dd0afd83867588337245ccad83/src/bargcc/filtered_geometry.py). Empirical agreement is not a substitute for the mathematical assumptions.

## Radius and storage bounds

For a unique nominal winner, the squared real radius supremum is min_j g_j²/(4 L_j). Its square root is excluded for a closed ball. `certified_radius` returns the exact squared value and largest strictly admissible finite binary64 radius, not an inclusive real maximum. The routine is reference-oriented, using rational arithmetic. `storage_error_bounds` computes the smallest finite binary64 upper bound on each exact L2 difference between the supplied original and stored values, rejecting nonfinite or unrepresentable bounds. It cannot recover an unknown original representation.

## Moving centers

Let d_j = ||z-c_j||, e be the point radius, and delta_j the center radii. A sufficient condition for each competitor is

    d_j - d_y > 2e + delta_y + delta_j.

This follows by lower-bounding the competitor distance and upper-bounding the winner distance with the triangle inequality. The implementation compares radicals without evaluating approximate square roots, using exact rational arithmetic. Fixed-center pairs use the stronger exact bisector predicate. A false joint result is an abstention, not evidence of an actual assignment change. Rational moving-center evaluation can be expensive.

## Scope

- The guarantee concerns Euclidean geometry, not approximate model prediction, FAISS search correctness, unknown input corruption or upstream arithmetic.
- Bounds must enclose the actual perturbation; no guarantee covers retraining, preprocessing changes or semantic cluster validity unless separately justified.
- Quantization audits measure actual stored/reconstructed representations, not all possible quantizer implementations. An uncertified observation can retain its nominal label.
- The original PyPI version and enhanced source share a version string but are not identical source snapshots.
- All numerical coverage and runtime figures are workload-specific; repeated CI configurations do not constitute independent research replication.
