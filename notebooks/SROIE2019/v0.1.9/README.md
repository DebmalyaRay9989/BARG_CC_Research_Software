# BARG-CC v0.1.9 — SROIE2019 research tutorial and evidence supplement

Author: Debmalya Ray (IIIT Bangalore, as stated in the supplied notebook).
Software target: `bargcc==0.1.9`. Supplement prepared 2026-12-19. No source, dependency, version, tag, or existing PyPI distribution changes.

## Files

- [Advanced research tutorial (notebook)](BARG_CC_SROIE2019_Advanced_Research_Tutorial.ipynb): 59 cells, 40 Python cells, 20 embedded plots. Includes reported SROIE evidence and a separate educational simulation.
- [Detailed research tutorial (notebook)](BARG_CC_SROIE2019_Detailed_Research_Tutorial.ipynb): 30 cells, 16 code cells, previously captured Windows environment and archive-verification outputs.
- [Advanced research tutorial (PDF)](BARG_CC_SROIE2019_Advanced_Research_Tutorial.pdf): 35-page reading/export copy.
- [SHA256SUMS.txt](SHA256SUMS.txt): SHA-256 hashes for the three artifacts and this README.

The two supplied advanced notebook copies have identical SHA-256 hashes and are represented once. All three published artifacts retain their supplied bytes; filenames are normalized only. Captured notebook outputs may show author-local filesystem paths; no raw receipt archive or receipt dataset is included. This is a documentation/evidence supplement, not a new software release or an independent replication. The repository's existing license conventions should be reviewed by the author for these additional artifacts; the supplement does not assert new file-level license grants or full REUSE compliance.

## Reported SROIE2019 results (historical, not newly reproduced)

| Metric | Reported value |
|---|---:|
| Original image-text records | 973 |
| Retained after image/text deduplication | 956 (612 train, 344 test) |
| Feature representations | 5 |
| Fitted model configurations | 100 |
| Quantization depths | 9 (4–12 bits) |
| Dependent evaluation rows | 309,600 |
| Exact certificate coverage | 75.922% |
| Distance-gap certificate coverage | 62.817% |
| Coverage improvement | 13.105 percentage points |
| Observed assignment preservation | 99.082% |
| Reported storage savings | 63.260% |
| Reported API-only speedup | 1.850x |
| Sampled internal oracle comparisons | 1,800; zero discrepancies reported |

The 309,600 rows reuse the same held-out receipts across methods, seeds and depths; they are not independent documents. Speedup is API-only and system-specific; the storage claim is from the original measurement. Reported outcomes concern fixed-centroid certification with valid displacement bounds and not refitting, OCR quality, semantic clustering quality, RAG accuracy, or independent replication.

## Separate synthetic demonstration (captured in advanced notebook)

- 360 training and 180 held-out generated observations.
- Five representations, 20 model fits, nine depths, 32,400 dependent evaluation rows.
- Zero observed false gap and geometric reference certificates in the saved outputs; these are floating-point educational references, not BARG-CC exact certificate revalidation.
- Default tutorial checks passed in the saved execution. The optional BARG-CC package smoke test, historical archive inspection and fresh SROIE extraction were not run in that execution.

## Installation and reading

```bash
pip install bargcc==0.1.9
```

The notebooks include recorded outputs. Run the default advanced notebook using Python with NumPy, pandas, SciPy, scikit-learn, Matplotlib and ipykernel. Fresh SROIE extraction is optional and requires local data/model dependencies. Review notebook paths and code before execution. No new PyPI distributions are created or uploaded; PyPI cannot overwrite the published wheel/source filenames, and arbitrary notebook/PDF assets belong on GitHub.

Original software release: https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/releases/tag/v0.1.9

PyPI: https://pypi.org/project/bargcc/0.1.9/
