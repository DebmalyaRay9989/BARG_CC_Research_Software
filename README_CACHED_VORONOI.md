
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

# Prepared exact Voronoi certificate (development extension)

Additive files; do not overwrite the prior voronoi.py, reference oracle or document audit. Intended for the existing research-voronoi-certification branch. Requires NumPy and the existing BARG-CC development environment.

`PreparedVoronoiCertificate(centroids).certify(embeddings, error_bounds)` snapshots stored finite binary64 centroids and uses exact integer comparisons. Rebuild after centroid refitting. `exact_cached_voronoi_centroid_assignment_certificate(x,c,e)` includes preparation cost. Strict ties are never certified. This does not validate the supplied displacement bound. Pairwise centroid distances require O(K²) storage and O(K²D) preparation. The row grid excludes the radius exponent; exact power-of-two shifts align both sides of the comparison.

Tests: `python -m pytest -q tests/test_voronoi_cached.py`; `python -m pytest -q -rs`. Standalone 23 tests passed in the generation environment, not yet in the full Windows suite. Synthetic timing-harness smoke (60 calls, 20 medians) passed. No archive replay or speedup claim yet.

Benchmark: `python -u benchmarks/voronoi_cached_benchmark.py --parent /absolute/path/to/authorized/parent_v36.zip --audit evidence/voronoi_document_full --output evidence/voronoi_cached_smoke --repeats 5 --smoke`. Remove `--smoke` and change output to `evidence/voronoi_cached_full` for full replay. Do not overwrite existing outputs. Requires the unchanged `voronoi_document_audit.py`, `voronoi_efficiency_benchmark.py` and completed full document audit. Four methods: gap, original geometric, cached cold, cached warm. All decisions must match archived flags and labels. 7000 timed calls (448000 repeated method-row evaluations), plus 350 separate preparation calls; warm cache preparation is charged once per configuration in amortized runtime. Allocation probe is tracemalloc, not RSS. Timing sums are descriptive; compare methods within this run only.

The historical archive is not bundled in the active tree. Use an independently authorized local copy and verify its SHA256 as described in [historical provenance](HISTORICAL_ARCHIVE_PROVENANCE.md). Do not upload uncleared inputs or outputs.
