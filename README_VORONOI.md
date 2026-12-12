
> **Version 0.1.7 integration update:** This extension
> has been integrated into BARG-CC. The prototype notes
> below are retained as historical development records.
>
> Current validation includes 343 regression tests per
> configuration and 4,116 successful test executions
> across twelve platform configurations.
>
> See the [current README](README.md) and
> [published scientific evidence](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/releases/tag/mloss-voronoi-evidence-v1)
> for the completed validation results.

# BARG-CC geometric certification prototype

This additive development kit is not a released PyPI version. The existing BARG-CC APIs and package version should remain unchanged until integration, real-data audits and release review are complete.

## API
`from bargcc.voronoi import exact_voronoi_centroid_assignment_certificate`

Returns `(certified, indices)`; all arithmetic is exact for the finite binary64 inputs after conversion. `True` means the unique nominal centroid stays uniquely nearest throughout the specified closed Euclidean ball. Equality/ties are not certified. Centroids must be fixed; the supplied displacement radius must be valid. No claim about refitting, missing-mask changes, upstream rounding, semantic accuracy or runtime improvement is made.

## Integration
Copy `src/bargcc/voronoi.py`, `tests/test_voronoi_extension.py`, and the two `benchmarks/voronoi_*.py` files into the corresponding repository paths. Do not overwrite existing files without review. Run from the repository root in an isolated Python environment with NumPy and pytest:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_voronoi_extension.py
python -m pytest -q
python benchmarks/voronoi_audit.py --output evidence/voronoi_synthetic_audit_local.json
```

The standalone kit passed 17 pytest cases locally using Python 3.13.5 and NumPy 2.3.5 with `PYTHONPATH=src`. The 805-instance audit uses a separate Fraction midpoint implementation and a Fraction implementation of the legacy sufficient predicate, not an installed BARG-CC legacy engine. The evidence JSON documents the synthetic experiment only. No full existing regression suite, real data, runtime benchmark or independent external reproduction was performed.

Before release, add the API documentation, run full supported cross-platform CI, compare against the released legacy APIs on the original document-derived inputs, and report paired certificate counts, runtime and disagreement details. The Voronoi geometry is classical, not a new mathematical theorem. Do not insert new claims into the MLOSS paper before validating and releasing the integrated implementation.
