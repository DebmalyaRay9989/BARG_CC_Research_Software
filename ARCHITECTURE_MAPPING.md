# Implementation map to the BARG-CC manuscript

| Manuscript concept | Module | Status / assumptions |
|---|---|---|
| Reliability score r in [0,1] and binary availability a | `bargcc.core` | Strict validation; all-missing rows rejected |
| Masked-softmax α with logits κ(2r−1) | `certified_weights` | Implemented; no post-softmax floor approximation |
| Sufficient participation floor ρ | `certified_strength` | Implemented; shared κ checked against maximum active views |
| b=[sqrt(Mα_m) e_m]_m | `fuse_blocks` | Implemented; unavailable blocks exactly zero |
| Dimension balancing and row normalization | `fuse_blocks` options | Exploratory geometry controls, not a trained preprocessing pipeline |
| Fixed-mask block perturbation bound | `block_perturbation_bound` | Implemented; requires independently justified max norm and score-error bound |
| Frozen-centroid assignment certificate | `centroid_assignment_certificate` | Implemented; does not permit reclustering |
| Fit K-means on training representations and assign held-out | `BARGCCKMeans` | Implemented; user must preserve train/test separation |
| Select candidate only when all lower bounds clear margins | `conservative_adopt` | Implemented as a decision rule, NOT a confidence guarantee |
| One-sided Bonferroni bounds under additional assumptions | `bonferroni_normal_bounds` | Illustrative helper; requires independent group-level units and justified normal approximation |
| Per-view neural encoders, score-centered residual modulation, learned projection | `bargcc.neural.NeuralBARGCC` | Optional PyTorch reference scaffold; no checkpoint or experiment-specific loss supplied |
| Original FUNSD OCR/text reconstruction, proxy training, exact published losses | Not part of v0.1.0 | Must be ported and separately verified before exact manuscript replication |
| Matched HSACC/ToRES official-code experiments | Not part of v0.1.0 | No official external implementations or results included |

This package should not be cited as evidence that the neural gate beats masking. It provides reusable algorithmic primitives and a testable software basis for future experiments.

## Development candidate 0.1.3
`bargcc.audit.audit_partition` composes the existing gating, K-means and fixed-centroid primitives with disjoint split checks, optional ARI/NMI and repeated uncertainty-radius diagnostics. `examples/research_audit.py` provides constructed digits or aligned-feature NPZ inputs.
