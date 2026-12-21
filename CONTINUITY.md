<!-- SPDX-License-Identifier: MIT -->
# Continuity plan

**Current gap.** Debmalya Ray is the only confirmed maintainer. The project cannot yet demonstrate a seven-day handover or two people independently capable of sustaining it. The following procedure is a target, not a completed drill.

## Prepare and test a handover

1. Obtain consent from a second qualified maintainer. Record their public handle and duties in [MAINTAINERS.md](MAINTAINERS.md). Document any legal or account ownership constraints privately.
2. Verify independent, least-privilege access to issues, protected branches, workflow approvals, release management, PyPI publishing and documentation hosting. Check organization or account recovery dependencies. Use individual accounts and multifactor authentication. Never share passwords, tokens, recovery codes or signing keys.
3. Have the deputy independently triage and close a test issue, review and merge a safe documentation change through normal checks, build and validate distributions, and rehearse publication in a sandbox. Verify production permissions separately without issuing a production release. Confirm that no step requires the unavailable person.
4. Repeat with roles reversed. Record date, elapsed time, scope and gaps. Publish only the non-sensitive outcome. Retest after permission changes and at least annually.

## If a maintainer becomes unavailable

The remaining authorized maintainer records confirmation privately and starts a seven-day clock. Within the first day verify access and review pending incidents. By day three confirm issue handling and change review. By day seven verify the ability to publish a release, including approvals and legal authority. Publish a status update without personal details. If any capability is missing, contact the relevant platform support team and report the interruption. Do not bypass protections or publish an unnecessary release to test access.
