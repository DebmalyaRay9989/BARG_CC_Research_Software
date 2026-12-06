# Research audit protocol

`bargcc.audit.audit_partition` fits independent uniform and gated K-means models only on training rows. The reference centers are frozen before the held-out audit. Labels, if supplied, are used only for ARI and NMI evaluation. The digits example uses label-stratified splits, not label-guided center fitting. No learned reliability model is supplied.

For an active-view count M, available block norm maximum R (after optional dimension balancing), gate strength kappa and score-error radius delta, use epsilon = R sqrt(M) min(kappa delta, sqrt(2)). An assignment is certified if its nearest/runner-up Euclidean distance gap is strictly larger than 2 epsilon. Fixed masks and frozen features are necessary; row normalization after fusion is excluded. This is a real-arithmetic sufficient condition implemented using ordinary float64, not an interval-arithmetic proof. Random perturbations are diagnostic checks only.

## Built-in demonstration

```
python examples/research_audit.py --seeds 11 23 42 47 59 --radii 0 .05 .1 .2 --draws 20 --output evidence/digits_multiseed_replay.json
```

Three disjoint digit pixel blocks (24, 24, 16); row-wise per-block norm scaling; 20% simulated missingness (repair all-missing rows); synthetic uniform scores in [0.1,0.9]; 80/20 seeded stratified split; 10 clusters; kappa=.7, rho=.1. Each seed uses its own split, mask and scores. For each radius and seed, 20 draws for each held-out row, clipped to the score domain. No natural multimodal claims. Report mean and range across seeds, not confidence intervals or independent replication.

## External feature input (including FUNSD or RVL-CDIP)

Create an NPZ file from your own authorized upstream feature extraction workflow. The API does not download datasets or perform OCR, image embedding or text encoding. Keep record IDs aligned across views and preserve dataset-specific train/test grouping; fit any data-dependent preprocessing only on training records. For FUNSD, document-level labels suitable for a clustering objective must be supplied and justified, not assumed from entity tags. RVL-CDIP can use its document class labels for held-out evaluation. No external results are included.

| Key | Shape / meaning |
|---|---|
| `view_0`, `view_1`, ... | N x D_m finite feature matrices, zero values allowed |
| `mask` | N x M boolean or binary integer, at least one view per row |
| `scores` | N x M finite scores in [0,1], independently justified |
| `train`, `test` | nonempty disjoint arrays of unique zero-based integer indices |
| `labels` | optional N-vector of numeric or Unicode labels (no pickled objects) |

```
python examples/research_audit.py --input FUNSD_features.npz --clusters 4 --output evidence/funsd_audit.json
```

The cluster count 4 is illustrative only; set it from the documented study protocol. Use `--rho` and `--kappa` compatible with the maximum available view count. A sufficient floor violation raises rather than silently changing the requested strength. File SHA-256, environment, per-seed metrics and per-radius diagnostics are saved. External runs reuse the supplied split across seeds and vary K-means initialization and perturbation sampling. Do not treat them as independent datasets or independent external adoption. No private feature matrices should be committed.
