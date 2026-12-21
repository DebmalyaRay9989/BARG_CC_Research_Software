# NumFOCUS affiliation readiness V1.0

Baseline: 2026-12-21. This is an internal readiness assessment, not affiliation, endorsement or an application. NumFOCUS currently suspends new applications. Official criteria: https://numfocus.org/projects-overview

## Evidence and gaps

| Criterion | Evidence on main | Assessment |
|---|---|---|
| Scientific purpose | [README](README.md), [research impact](RESEARCH_IMPACT.md) | Documented; external impact not established |
| Ecosystem interoperability | [Package metadata](pyproject.toml): NumPy and scikit-learn; optional PyTorch; README links Jupyter examples | Documented integration; independent workflow evaluation pending |
| Public source and open license | Public repository, [MIT license](LICENSE) | Present; separate research artifact rights not assessed here |
| Contributor orientation | [Contributing](CONTRIBUTING.md) | Present; expand newcomer guidance |
| Public participation | [Issues](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/issues) | Documented channel; activity and discussion settings not audited |
| Active contributor community | [Adoption register](community_adoption_v2/ADOPTION_EVIDENCE.csv) contains header only | Not established by this audit; contributor history requires separate verification |
| Distributed leadership | README identifies one maintainer; root governance and maintainers files absent | Not demonstrated; recruit genuine cross-institutional leadership before application |
| Inclusive community | [Code of Conduct](CODE_OF_CONDUCT.md) | Present; private reporting route, accountable contact, conflict handling and response process need confirmation |
| Sustainability | [Roadmap](ROADMAP.md) | Present but references v0.1.3; refresh for v0.1.9 |

Governance and roadmap are useful readiness evidence; NumFOCUS explicitly lists formal governance and roadmap as additional fiscal sponsorship requirements. Distributed decision-making applies to openness generally.

## Action plan (proposed)

- Days 1–15: confirm reporting contact and alternate reviewer; coordinate governance documentation with existing OpenSSF work; update contributor onboarding and roadmap.
- Days 16–30: invite real contributions through scoped documentation, reproducibility and usability tasks; record actual outcomes.
- Days 31–60: seek independent evaluations through existing [evaluation protocol](community_adoption_v2/EXTERNAL_EVALUATION_PROTOCOL.md); preserve negative and inconclusive findings.
- Days 61–90: evaluate sustained contributors for genuine shared leadership, with consent and transparent decision rights; review application eligibility again.

No target is a claimed achievement. Do not count bots, author-side tests, downloads or stars as independent adoption. Follow the [community evidence policy](community_adoption_v2/COMMUNITY_EVIDENCE_POLICY.md).

## Change control

This programme does not modify scientific algorithms, numerical results, package metadata or the published PyPI 0.1.9 distribution. Do not use NumFOCUS branding or claim affiliation before acceptance. Review all proposed governance changes with maintainers before adoption.

## Step 6 — documentation improvements (2026-12-21)

- [Research impact](RESEARCH_IMPACT.md) now summarizes v0.1.9 evidence with historical metrics and limitations.
- [Ecosystem integration](ECOSYSTEM_INTEGRATION.md) documents declared dependencies, existing example and evaluation contract.
- [Sustainability roadmap](ROADMAP.md) now covers twelve months from the v0.1.9 baseline.

These are proposed branch changes pending review. The baseline table above describes the original main-branch audit. No new tests or independent evaluations were executed. Governance, reporting contacts, external contributors and distributed leadership remain outstanding.

## Step 7 — governance coordination (2026-12-21)

[OpenSSF PR #43](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/pull/43) is open and proposes the canonical governance, maintainer register, contribution rules, DCO, security policy, continuity plan and dated roadmap. These are not yet adopted on main. PR #44 deliberately restores the original ROADMAP.md to avoid competing changes; the Step 6 roadmap proposal is superseded by the canonical PR #43 roadmap plus the complementary community milestones in [COMMUNITY_GROWTH.md](COMMUNITY_GROWTH.md).

PR #44 improves [conduct reporting and enforcement](CODE_OF_CONDUCT.md) and adds contributor onboarding, mentorship and a pathway toward genuine distributed leadership. No alternate conduct contact, deputy, independent adoption or cross-institutional leadership is confirmed. Review PR #43 first, then reconcile and validate PR #44 against main before merging. No change to existing maintainer authority is made here.

## Step 8 — public participation opportunities (2026-12-21)

Audited existing issues #4 and #8; updated #8 for the published 0.1.9 package while retaining its historical invitation. Created distinct starter task #45 and mentorship invitation #46; see [community growth](COMMUNITY_GROWTH.md). No external participants were assigned or contacted directly. The adoption register remains header-only; invitations are not adoption evidence. No scientific tests were executed or software distributions changed.

## Step 12 - Technical integration audit (2026-12-21)

PR #43 has been merged into main at commit
1d391211b26e5dbe04ebf92a1c3c95fda7158c54.

PR #44 was synchronized at commit
f85322d79d1cfc93e0d0db5b85d19b46c5e7a7e4.

All 37 CI jobs for that synchronization snapshot passed,
including regression and release validation across Windows,
Ubuntu and macOS with Python 3.10-3.13.

The six-file documentation scope, package metadata and
MIT license were verified against main.

The maintainer's personal DCO 1.1 attestation for the
synchronization commit was verified:

https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/pull/44#issuecomment-7903782162

Earlier sections are retained as historical audit snapshots.
Final documentation reconciliation requires fresh CI.
Historical contribution-rights coverage remains subject
to review.

Independent adoption, an alternate conduct reviewer,
a deputy maintainer and distributed leadership remain
unestablished. No NumFOCUS affiliation is claimed.
