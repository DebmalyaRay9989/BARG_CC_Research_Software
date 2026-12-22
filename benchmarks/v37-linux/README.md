# BARG-CC V3.7: repeated GMP-backed exact comparison

Historical replay requires Linux (original environment Ubuntu 24.04/Python 3.11), BARG-CC 0.1.6.post1 and the pinned requirements. The original archive is no longer bundled in the active tree. Obtain an independently authorized local copy; do not upload it to hosted CI. Historical GitHub run 48814185485, artifact 16539126423, are provenance identifiers, not a download recommendation.

From the repository root, in an isolated Linux environment:

```bash
set -euo pipefail
PARENT=/absolute/path/to/authorized/parent_v36.zip
printf '%s  %s\n' 'b891f2c4be7b7b134b9bce3ee41319cc428a35141512d0d667bf88be02e2ad89' "$PARENT" | sha256sum -c -
python3.11 -m venv /tmp/bargcc-v37-replay-venv
source /tmp/bargcc-v37-replay-venv/bin/activate
python -m pip install --only-binary=gmpy2 -r benchmarks/v37-linux/requirements.txt
python -m pip check
python benchmarks/v37-linux/Benchmark_BARG_CC_V37.py --parent "$PARENT" --smoke --output /tmp/bargcc-v37-smoke
python benchmarks/v37-linux/Validate_BARG_CC_V37.py /tmp/bargcc-v37-smoke --parent "$PARENT" --smoke
```

For full replay omit `--smoke` from both commands and use a new output directory. Hosted V37 dispatch now reports unavailability rather than claiming a successful replay. The local transition has not yet been replayed.

The benchmark checks every parent manifest member and all 22,400 archived reference decisions (70 cases, 5 radius conditions, 64 documents). Six methods: Python Fraction, gmpy2 mpq, gmpy2 mpz, released BARG-CC rational/integer/hybrid. The first two share the same rational kernel; the GMP integer kernel uses a dyadic grid. These are custom Python-level GMP baselines, not optimized native clustering software. All methods use the same stored binary64 inputs and strict fixed-centroid predicate. Every timed output is compared to the archived exact reference; trial digests commit to the entire output arrays. Smoke checks ties, equality, adjacent radii, subnormal and large scales.

Full protocol: 3 repetitions, fixed-seed randomized method order within each case/radius/repetition, one untimed warmup per method, 6,300 timed calls, 403,200 method-row evaluations (not independent observations), 12 fresh-process Linux peak-RSS probes on the preselected clean/uniform case, zero and rounded-boundary radii. Times include conversion and decision computation; exclude I/O/checking. Summary reports sums of batch medians and median paired ratios (method / hybrid). RSS measures total process high-water mark, not allocated bytes; import and loading overhead may dominate. Only one host/run; no general speed or memory superiority claims. Scaling dimensions/batches and broader robustness are deferred to V3.8.

Validation checks the full coverage, predetermined order, exact reference digest, manifest and summary calculations. Local engineering tests used Python Fraction/int stand-ins for GMP because gmpy2 was unavailable; they are not valid scientific measurements. Hosted workflow has no stand-ins. Genuine GMP results require a successful run with the pinned real GMP environment; this transition does not establish a new result.
