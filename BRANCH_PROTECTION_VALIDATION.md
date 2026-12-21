# Branch protection enforcement validation

NumFOCUS readiness V2.0 — Step 2K (21 December 2026).

This documentation-only contribution exercises the ordinary pull-request workflow on the protected main branch. It does not claim successful behavioral enforcement before observation.

## Protocol

- Record the PR head and base, timestamps, merge state and required check status before CI completion where observable.
- Verify the 20 configured required contexts and their GitHub Actions app binding (15368) using the live protection and check-run APIs.
- Record final CI conclusions and merge eligibility. Preserve missing or inconclusive observations as such.
- Do not attempt destructive pushes, deletion, bypass, or automatic merge. Personal DCO attestation and separate maintainer approval are required before any merge.
- Preserve scientific algorithms, numerical evidence, MIT licensing and package version 0.1.9.

## Evidence status

Behavioral observations pending. The maintainer's local configuration audit is distinct from this behavioral test. No independent replication, external adoption or NumFOCUS affiliation is claimed.
