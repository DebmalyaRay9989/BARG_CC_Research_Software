<!-- SPDX-FileCopyrightText: 2026 Debmalya Ray -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Array interoperability (experimental)

Import `BARGCCSklearnTransformer` and `BARGCCSklearnKMeans` from `bargcc.sklearn_adapter`. Both accept dense numeric arrays; `view_sizes=(2,4)` partitions six columns into two views. Default `None` uses one view. All views are available; no quality scores are inferred. Use the original structured API for masks and scores. Clustering `transform` returns fused features, not distances. Fit upstream preprocessing on training data only. No new certification guarantee is implied. Compatibility claims are limited to the recorded development-source validation configurations.


## Development status

These adapters are experimental development-source additions.
They are not features of the existing published PyPI 0.1.9
artifact. The structured BARG-CC API remains available.

## Validation scope

Historical author-side development validation recorded:

- 140 adapter test executions across four scikit-learn versions.
- 95 estimator checks passed and two were skipped.
- 550 regression executions representing 520 unique passing
  test identities.

An additional 35 targeted tests passed with scikit-learn 1.7.2
and Python 3.13.11 on Windows.

These are separate validation campaigns, not additive counts
of unique tests.

The two skipped estimator checks concern Array API inputs.
Array API compatibility has not been established.

## Interface limitations

The adapters accept dense numeric arrays. They do not infer
missing-view masks or quality scores. Use the structured API
for those capabilities.

BARGCCSklearnKMeans.transform returns fused features, not
the cluster-distance representation returned by conventional
scikit-learn KMeans.transform.

The adapters do not introduce a new mathematical certification
guarantee. External replication and ecosystem endorsement
have not been established.
