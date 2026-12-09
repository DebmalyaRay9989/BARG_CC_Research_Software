# BARG-CC V5 reproducibility and release verification

## Evidence categories

- Developer-reported Windows candidate: 228 tests, 147,920 MFEAT/FUNSD decisions, no reported disagreement; complete archive was not supplied.
- Archived modules: freshly executed 162 tests, 2,412 stress rows, and 1,536 controlled timing rows. The archived v0.1.3 base with v0.1.5 numerical add-ons is NOT the full tagged v0.1.5 release. The stress code calls the three exact APIs directly; no changes to the mathematical core were made.
- Historical timing evidence: existing integer and hybrid synthetic benchmark JSON records. Do not conflate their timings with the new controlled workloads.
- Real-data reproduction and final-tag benchmark are still outstanding in this environment. No independent research adoption is claimed.

## Run from the reviewed repository

Use your existing `bargcc_joss` environment. Verify the source and tag locally; do not publish an unreviewed tag. The scripts included here are reference copies; compare them with your repository before copying. Preserve any existing evidence. The paper and new audit can be committed on a manuscript branch, separately from a software release.

```powershell
conda activate bargcc_joss
cd "E:\JOSS\BARG_CC_JOSS_Core_With_Paper_V1_REVIEW"
git status --short
git rev-parse HEAD
git rev-parse "v0.1.5^{commit}"
python -m pip install -e . --no-deps
python -m pytest -q
python -m pip check
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
python examples/audit_boundary_v015.py --output "evidence/boundary_audit_$Stamp.json"
python examples/benchmark_exact_integer_v015.py --output "evidence/integer_benchmark_$Stamp.json"
python examples/benchmark_hybrid_v015.py --output "evidence/hybrid_benchmark_$Stamp.json"
```

The new audit deliberately refuses to overwrite an existing file, records exact module and driver hashes, and exits nonzero on a decision mismatch. The timing cases have controlled fallback rates of 0%, 25%, and 100%; timings depend on hardware, software and inputs. The direct one-dimensional reference uses exact absolute distances, whereas the multidimensional rational reference and integer paths share the square-root-free predicate. This is not a proof of the entire implementation.

## Real-data protocol replay

The dataset paths below are the developer's previously used locations. Ensure the six MFEAT files are uniquely located beneath the selected directory; obtain datasets according to their source terms. FUNSD uses the official document partition. Run only if a replay is needed; existing evidence is not overwritten.

```powershell
python examples/audit_integrated_mfeat_v015.py --data-dir "E:\JOSS\datasets" --seeds 11 23 42 47 59 --radii 0 0.05 0.10 0.20 --rational-rows 8 --output "evidence/mfeat_replay_$Stamp.json"
python examples/audit_integrated_funsd_v015.py --data-dir "E:\JOSS\datasets\FUNSD\dataset" --archive "E:\JOSS\datasets\FUNSD.zip" --seeds 11 23 42 47 59 --missing-rates 0 0.2 0.4 --radii 0 0.05 0.10 0.20 --rational-rows 8 --output "evidence/funsd_replay_$Stamp.json"
```

Compare replay counts, source hashes and decisions to the archived validated reports. The original collector expects canonical filenames, so do not replace them simply to make the gate pass. Investigate mismatches, preserve history, and record the exact reviewed commit. Repeat the benchmark from an isolated checkout of the verified tag to attribute results to the release itself.

## Publication and human review

- Confirm the official GitHub release and PyPI wheel/sdist (compare SHA256 against the reviewed distributions or verified build attestations).
- Obtain the actual version-specific Zenodo DOI; no DOI is asserted here.
- Confirm authorship, affiliation, licensing, funding and actual human contributions; verify mathematics, all AI-assisted outputs and final evidence personally.
- Record authentic scientific use beyond package preparation, including research question, workflow, result and limitations. Independent feedback is welcome but must not be fabricated. No external adoption is inferred.
- JOSS eligibility requires sustained public development and genuine research use; see https://joss.readthedocs.io/en/latest/submitting.html and https://joss.readthedocs.io/en/latest/paper.html. Do not resubmit merely because the draft compiles.

## Official typesetting

Back up the paper directory and copy `paper/` into your reviewed manuscript branch. Copy the new audit and review documentation separately. Compile using your existing JOSS draft PDF GitHub Actions workflow. The accompanying preview uses Pandoc/XeLaTeX and is not official JOSS typesetting. Verify the resulting artifact before merge.


## BARG-CC v0.1.6 validation

### Windows environment

- Python: 3.11.18
- NumPy: 2.4.6
- Scikit-learn: 1.9.1
- PyTorch: 2.15.0+cpu

### Regression validation

- Tests passed: 270
- Failed tests: 0
- Statement coverage: 96.45%
- Covered statements: 516 of 535
- Broken dependencies: 0

### Boundary stress audit

- Stress cases: 2412
- Certified cases: 925
- Uncertified cases: 1487
- Exact fallback rows: 2412
- Direct rational reference checks: 1512
- Observed disagreements: 0

### Evidence files

- evidence/boundary_audit_v016_windows.json
- evidence/test_results_windows_v016.txt
- evidence/test_coverage_v016_windows.json

### Source integrity

The exact rational, dyadic integer and hybrid numerical
modules matched the SHA-256 hashes recorded in the archived
v0.1.5 Windows boundary audit. The experimental driver
also matched its recorded SHA-256 hash.

### Reproduction of regression results

    python -m pip install -e ".[dev,torch]"
    python -m pip install pytest-cov
    python -m pip check
    python -m pytest -q
    python -m pytest --cov=bargcc --cov-report=term-missing

### Limitations

Archived MFEAT and FUNSD dataset summaries contain 147920
decisions across 80 configurations. These summaries were
checked for consistency but the complete dataset experiments
have not been independently rerun for this release.

Numerical agreement and test coverage do not establish
universal correctness, semantic clustering superiority
or independent research adoption.
