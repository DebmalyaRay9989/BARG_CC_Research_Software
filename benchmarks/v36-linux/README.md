# BARG-CC V3.6 fixed-centroid certification audit

Parent evidence: successful GitHub Actions run 48806209532, commit 3ace350284a948476d798e4d34dff4b59c45c234. Source and parent metadata/per-seed metrics extracted from validated V3.5.2 results archive SHA-256 d2e64d634ea88486c19a2235937a56391bd2815138674be0923bad1448064adc. Parent embeddings and centroids were not archived. This workflow reconstructs them using the unchanged parent encoder, split, corruption and KMeans protocol, and reports ARI/NMI differences from the prior run (no assumption of bitwise replication).

Predefined scope: 5 seeds, 7 scenarios, uniform and half-strength gated fusion, 64 held-out documents per seed (32 selected for corruption and 32 not selected; same indices across scenarios and fusion methods). 70 cases, 4,480 document/case instances, 22,400 row/radius instances, 156,800 method decisions across 7 methods. Repeated documents, scenarios and radii are not independent. The stratified sample is not an estimator of full-test-set prevalence. Radius 0 and .02 are fixed hypothetical embedding-space bounds; the three boundary probes use the floating-point SciPy half-gap and adjacent binary64 values (not a guarantee of straddling the exact threshold). No bound on actual text corruption is established. The strict gap certificate is sufficient, not necessary, for fixed-centroid stability; an uncertified row need not be unstable. No semantic correctness or re-fitting guarantee. 

Comparators: SciPy cdist, NumPy hypot, Python math.dist, BARG-CC approximate, rational, integer and hybrid. Independent reference implementation with exact Fraction distances and strict squared predicate; not an independently published competitor. Float adapters may disagree; exact methods must agree or the workflow fails. Hybrid interval/exact path counts are recorded. Timings are single-call descriptive only, not controlled performance speedups.

## Run
Push this directory and .github/workflows/bargcc-v36-linux.yml to branch mloss-v36-certification. Workflow uses fresh Ubuntu runner, Python 3.11, pinned parent pip freeze, verified release module Git blob SHA-1s and dataset fingerprints. It first runs a synthetic smoke, then the full audit, then validates the SHA-256 manifest and replays the reference from all stored inputs. Download BARG-CC-V36-Validated-Certification and BARG-CC-V36-Diagnostic-Logs. Retain artifacts before expiration. No change to the published package or previous benchmark results is required. The 300-minute timeout is a limit, not a runtime prediction. No cross-job recovery is implemented.

## Outputs
- metadata.json and pip_freeze.txt
- batch_comparisons.csv and summary.csv (per-radius accuracy/fallback/timing)
- row_decisions.csv (individual decisions, labels and exact reference)
- inputs/*.npz (binary64 embeddings, centroids, radii, row indices, selected flags; no raw documents)
- parent_metric_replay.csv (reconstructed ARI/NMI compared against archived parent)
- source, parent protocol metadata and parent metrics; SHA256SUMS.json

## Local verification during preparation
Python compilation; workflow YAML and shell syntax; original parent manifest and source hash; synthetic end-to-end run with local source snapshots of the four release-matched BARG-CC modules, not the installed distribution (the local environment does not have it). 4 synthetic cases, 80 row/radius instances, 560 method decisions; validator passed. Full hosted run and dependency installation have not yet been executed for V3.6. Smoke output is not research evidence.
