<!-- SPDX-License-Identifier: MIT -->
# Security review for BARG-CC

The Security review workflow runs on pull requests, pushes to main, daily at 02:23 UTC and on manual dispatch. Jobs have read-only repository access. No release or upload step is involved.

## What fails the static job

Both scanners read regular tracked Python files from Git objects, including examples, tests and research scripts. The check compares the PR merge result against the base commit, or a main push against its previous commit. It counts each combination of tool, rule, severity, path and trimmed source line. Moving an unchanged line within one file usually preserves its identity. Renames and edits can make existing findings appear new. Identical lines can mask a replacement, so review the diff as well.

Any additional finding fails a comparison. In src/bargcc, medium or high Bandit alerts and Ruff syntax or E9, F63, F7 and F82 errors also fail the check even if already present. Daily and manual runs report the whole backlog and enforce those package checks without a comparison. Scanner errors fail the job. Logs show counts by rule and severity. Keep detailed reports and potential secrets private.

## Local review

Use Python 3.12 in a clean virtual environment with the tool versions in security-review.yml. Run from the project root on a committed checkout.

    python -m pip install bandit==1.9.4 ruff==0.17.8 pip-audit==2.10.0
    python -I .github/scripts/security_review.py static
    python -I .github/scripts/security_review.py dependencies

Set BASE_REV to the full comparison commit SHA to check for additions. To locate individual findings locally, run Ruff with check --isolated --target-version py310 --select E,F,W,B and Bandit with -r on the relevant directory. Check hidden paths such as .github/scripts explicitly. Do not post raw scanner output on public issues.

## Dependencies and triage

The dependency job resolves current runtime, build and dev requirements together on Ubuntu and Python 3.12 using wheels only. It checks the resulting exact versions, including transitive packages, with pip-audit. Known advisories and audit errors fail the job. Optional torch, other platforms and historical installations are outside this check. Review new requirement formats before expanding the resolver.

For each finding, record scope, input trust, affected versions, owner and disposition. Prioritize reachable package issues. Confirm suspected security issues privately, fix confirmed issues promptly and add regression tests. Document false positives individually. Avoid blanket suppressions and edits to archived evidence. Record exceptions and follow-up dates privately. Review daily failures even when no PR is open. A successful job does not certify the absence of vulnerabilities or establish that earlier releases were scanned before publication.
