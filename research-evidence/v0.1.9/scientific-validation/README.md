# BARG-CC 0.1.9 validation results

How often can an assignment to a fixed Euclidean centroid be certified after quantization? This directory summarizes three author-run evaluations.

| Workload | Held-out documents | Fitted models | Bit depths | Evaluation cases |
| --- | ---: | ---: | ---: | ---: |
| SciFact | 1,555 | 15 | 9 | 209,925 |
| SciFact-Open subset | 15,000 | 15 | 9 | 2,025,000 |
| SROIE2019 | 344 | 100 | 9 | 309,600 |
| **Total** | | | | **2,544,525** |

Each case combines a document, a fitted model and a bit depth. The same documents recur. The two scientific text workloads compare uncertainty regions derived from a quantizer. The receipt workload compares two tests on the same measured error ball.

- [Results and denominators](SCIENTIFIC_VALIDATION.md) explain which comparisons support each finding.
- [Aggregate CSV](AGGREGATE_RESULTS.csv) contains the 14 headline metrics and units.
- [Evaluation protocol](REPRODUCIBILITY_PROTOCOL.md) gives the model settings and arithmetic checks.
- [Limitations](SCIENTIFIC_LIMITATIONS.md) cover dependence, timing and interpretation.
- [Data sources](DATA_AVAILABILITY.md) and [licensing](LICENSING.md) describe the scope of this release.
- [Software audit](SOFTWARE_QUALITY.json) and [community snapshot](COMMUNITY_METRICS.json) record historical observations.

The authors performed these evaluations. Independent research replication remains open.
