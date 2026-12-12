# Community indicators and evidence policy

The [baseline CSV](metrics_baseline.csv) records the maintainer-supplied public API output on 12 December 2026 at 13:13 IST. Counts are dated observations, not unique users. The last-day, last-week and last-month PyPI windows overlap. CI, maintainer downloads and other automation may contribute. GitHub contributions are API counts for the owner, not counts of external contributors. Open issues and pull requests are combined. The two archive downloads cannot be attributed to independent users.

## Future observations

Run `python community/collect_metrics.py` from the repository root. The script prints JSON; optionally save the output to a new timestamped file. Missing values are reported as null with errors, never replaced with zero. Use one observation per date and preserve raw results and source URLs. Do not repeatedly download artifacts or solicit reciprocal stars to increase counters.

## Research adoption

Record only actual public issue/PR URLs, independent evaluation reports, consented acknowledgements or published citations. Identify the version, date, relationship to the maintainer, scope of work and outcome, including failures. A maintainer's own tests, anonymous downloads and stars are not proof of external research use. No independent evaluation is asserted by this baseline. Update claims only after checking evidence. See the [evaluation guide](INDEPENDENT_TEST_GUIDE.md).
