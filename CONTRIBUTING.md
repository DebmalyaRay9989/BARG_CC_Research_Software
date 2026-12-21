# Contributing to BARG-CC

Use [GitHub issues](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/issues) for bugs, reproducible examples and requests. Include the software and dependency versions, operating system, command, seed and expected and observed behaviour. Remove private data. Follow the [code of conduct](CODE_OF_CONDUCT.md) and [security reporting procedure](SECURITY.md).

## Before opening a pull request

- Review the [DCO 1.1 policy](DCO.md). Personally sign off your contributions with `git commit -s`. Confirm rights to third-party data and retain applicable licences and attribution.
- Use a focused branch and propose a pull request to main. Explain motivation, assumptions, compatibility and limitations. Follow the surrounding Python style and avoid unrelated formatting changes.
- Add automated tests for new functionality and regression tests for bug fixes. Include boundary cases for numerical changes. Update the API reference, user guidance and examples when behaviour changes.
- Use a clean virtual environment. Run the commands below from the repository root and include results and any skipped checks in the pull request.

      python -m pip install -e ".[dev]"
      python -m pytest -q
      python examples/quickstart.py

Review [security checks](.github/SECURITY_REVIEW.md) and resolve new findings. Do not commit confidential reports or overwrite historical research evidence. [Governance](GOVERNANCE.md) explains decisions and disputes. [Maintainer responsibilities](MAINTAINERS.md) identifies the current reviewer and release manager. Support is best-effort.
