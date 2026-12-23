<!-- SPDX-FileCopyrightText: 2026 Debmalya Ray -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Array interoperability (experimental)

Import `BARGCCSklearnTransformer` and `BARGCCSklearnKMeans` from `bargcc.sklearn_adapter`. Both accept dense numeric arrays; `view_sizes=(2,4)` partitions six columns into two views. Default `None` uses one view. All views are available; no quality scores are inferred. Use the original structured API for masks and scores. Clustering `transform` returns fused features, not distances. Fit upstream preprocessing on training data only. No new certification guarantee is implied. Compatibility is established only for versions and checks recorded in the accompanying validation report.
