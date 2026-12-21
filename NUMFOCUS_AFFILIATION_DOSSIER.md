<!-- SPDX-License-Identifier: MIT -->
# BARG-CC prospective NumFOCUS affiliation dossier

Audit date: 2026-12-21. Internal preparation only; not an application, endorsement or affiliation.

## Project
BARG-CC 0.1.9 is MIT-licensed research software for reliability-aware multi-view clustering and conditional numerical decision assurance. Lead maintainer: Debmalya Ray (IIIT Bangalore). [Scientific impact](RESEARCH_IMPACT.md), [ecosystem integration](ECOSYSTEM_INTEGRATION.md), [readiness assessment](NUMFOCUS_READINESS.md), [community plan](COMMUNITY_GROWTH.md).
[PyPI](https://pypi.org/project/bargcc/0.1.9/) | [Documentation](https://debmalyaray9989.github.io/BARG_CC_Research_Software/) | [NumFOCUS criteria](https://numfocus.org/projects-overview).

## Technical audit snapshot
PR #43 head eaafd37c9e7837c85ffcfb2de7ded7854ccd0251: open, non-draft, mergeable; security review, release validation, documentation build, Python tests and full cross-platform regression all successful.
PR #44 head 89e51d0a392a4779c5289d7da3fea9a2eaba67ac: open, draft, mergeable; documentation build successful, other four workflows queued. This snapshot predates this dossier commit; rerun/check CI at the final head. Required branch protection checks not independently established.
The retrieved changed-file lists are disjoint and contain no scientific Python source or historical numerical evidence. Package metadata blob 517370a6e1431b42fad07bfe36d060c42c3b36d2 and MIT LICENSE blob 51725b600235e3a30a2c64b84de4fde9026a564a match main and both branches. This is not a full file-level rights audit.

## Author-reported local verification
2026-12-21, existing Windows Miniconda base environment. User supplied console output:
```text
No broken requirements found.
[PASS] BARG-CC 0.1.9
Certified: [ True  True False]
Nearest centroid indices: [0 0 0]
Geometric certification example passed.
[PASS] LOCAL SOFTWARE VERIFICATION
Independent replication: NOT CLAIMED
PyPI publication: NOT PERFORMED
```
Commands: python -m pip check; importlib.metadata version assertion; python examples/geometric_certification.py. This is a user-reported internal smoke test, not independently executed by the auditor, not a clean-environment test or full replication.

## Eligibility gaps and outreach
Scientific orientation and ecosystem integration documented; open license and public source established. Governance, roadmap and conduct changes pending adoption in PRs #43 and #44. Independent confidential conduct reviewer and deputy not confirmed. Distributed cross-institutional leadership and active external contributor community not established by this audit. Adoption register remains header-only.
Public opportunities: [evaluation #8](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/issues/8), [starter task #45](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/issues/45), [mentorship #46](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/issues/46).
Proposed outreach: NumFOCUS, PyData, FOSS United, RSE communities and external universities. Invitations prepared; no delivery or responses verified. Record actual outreach separately from qualifying adoption evidence, with consent and source links.

## Release gate
Review PR #43 first; reconcile PR #44 against updated main, review final-head CI and licensing, and obtain maintainer approval before merging. Confirm current NumFOCUS application availability and criteria before applying. No new package release, algorithm change or affiliation claim is authorized by this dossier.
