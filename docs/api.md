# API guide
| Function/class | Purpose | Input/return |
|---|---|---|
| `certified_strength(rho, max_available)` | Sufficient gate-strength limit | Positive floor, number of available views; float |
| `certified_weights(scores, availability, kappa=..., rho=...)` | Masked weights and floor certificate | N by M scores in [0,1], binary mask; weights, certificate |
| `fuse_blocks(views, availability, scores, ...)` | Weighted concatenation | Sequence of N by D arrays; fused array, weights, certificate |
| `block_perturbation_bound(R, M, kappa, score_error)` | Fixed-mask/frozen-embedding drift bound | Nonnegative quantities; float |
| `centroid_assignment_certificate(embeddings, centroids, error_bounds)` | Fixed-centroid stability | N by D, K by D, scalar or N-vector; flags, gaps, labels |
| `BARGCCKMeans` | Fit a reference K-means partition | Tuple of views, mask, scores; fit/predict |
| `conservative_adopt` | Fail-closed selection | Externally justified simultaneous lower bounds; decision |

Each input view has the same number of rows. Missing entries are indicated by the mask, not a numeric zero. All-missing records raise an error. Fit feature transforms on training data only. See `examples/quickstart.py` and `docs/scope.md`.

## Research audit

`bargcc.audit.audit_partition(views, mask, scores, train, test, *, n_clusters, kappa=.7, rho=.1, radii=(0., .05, .1, .2), draws=20, seed=42, labels=None, dimension_balance=False)` returns JSON-compatible per-method ARI/NMI (if labels supplied), minimum active weight, and per-radius coverage and sampled violations. It fits only on training rows and rejects duplicate, invalid or overlapping split indices. See [protocol and NPZ schema](research_audit.md).
