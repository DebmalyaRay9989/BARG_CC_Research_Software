<!-- SPDX-License-Identifier: MIT -->
# How BARG-CC makes decisions

BARG-CC uses a lead-maintainer model. **Debmalya Ray ([@DebmalyaRay9989](https://github.com/DebmalyaRay9989))** is the lead maintainer and final decision-maker. He also holds the project’s release management, security triage and conduct enforcement responsibilities. [Maintainer duties](MAINTAINERS.md) lists the work attached to each role.

## Proposals and review

1. Anyone may propose changes in a GitHub issue or pull request. Use the [private reporting guidance](SECURITY.md) for sensitive concerns.
2. For changes to public interfaces, numerical guarantees, licensing or governance, describe alternatives, compatibility costs and evidence in the proposal. Contributors can question assumptions and propose tests. Routine corrections may go straight to a pull request.
3. The lead maintainer checks contribution rights, scope, tests, reproducibility and documentation. Seek a second technical opinion for changes to numerical guarantees when one is available. Record unresolved limitations. Authorship or institutional affiliation alone confers no approval rights.
4. The lead maintainer decides whether to merge, request revisions, defer or decline. Record the reason on the issue or pull request. Review failures before merging. A passing test suite alone does not grant approval.

## Disputes and changes to this model

Summarize the disputed decision and supporting evidence in the original discussion. The lead maintainer seeks agreement, invites an independent reviewer when appropriate and records the final decision and rationale. A participant may request reconsideration with new evidence. If personally involved, the lead maintainer discloses the conflict and seeks independent advice before deciding. Keep personal and security matters private under the [code of conduct](CODE_OF_CONDUCT.md).

Propose changes to this model or the role register through a public pull request. Role assignments require the candidate's agreement and explicit acceptance by the lead maintainer. Record changes in the register and adjust platform permissions separately. See [continuity arrangements](CONTINUITY.md) for current limits.
