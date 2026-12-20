# Historical benchmark and test evidence

This collection pairs nine original BARG-CC research records with copies for readers who prefer to omit local environment details. The originals remain at their existing paths. The copies replace 36 path prefixes and one machine hostname. File encodings, test results and warnings are preserved.

**The original files contain local paths or a machine hostname.** Choose the redacted links when sharing examples. Both versions are publicly accessible wherever this revision is public.

| ID | Record | Source | Reading copy | Replacements |
| --- | --- | --- | --- | --- |
| RC-014 | V3.6 parent metadata | [Original](../../../benchmarks/v36-linux/parent_metadata.json) | [Redacted](redacted/benchmarks/v36-linux/parent_metadata.json) | 1 path prefix |
| RC-059 | Regression coverage | [Original](../../../evidence/mloss_post1_regression/coverage_enhanced.json) | [Redacted](redacted/evidence/mloss_post1_regression/coverage_enhanced.json) | 11 path prefixes |
| RC-060 | Pytest XML report | [Original](../../../evidence/mloss_post1_regression/pytest_enhanced.xml) | [Redacted](redacted/evidence/mloss_post1_regression/pytest_enhanced.xml) | 1 hostname |
| RC-061 | Regression log | [Original](../../../evidence/mloss_post1_regression/regression_enhanced.txt) | [Redacted](redacted/evidence/mloss_post1_regression/regression_enhanced.txt) | 14 path prefixes |
| RC-075 | Public installation check | [Original](../../../evidence/public_install_validation_v016_post1.txt) | [Redacted](redacted/evidence/public_install_validation_v016_post1.txt) | 3 path prefixes |
| RC-076 | Windows release validation | [Original](../../../evidence/release_validation_v015_windows.txt) | [Redacted](redacted/evidence/release_validation_v015_windows.txt) | 2 path prefixes |
| RC-081 | v012 test log | [Original](../../../evidence/test_results_v012.txt) | [Redacted](redacted/evidence/test_results_v012.txt) | 2 path prefixes |
| RC-083 | v013 Windows test log | [Original](../../../evidence/test_results_windows_v013.txt) | [Redacted](redacted/evidence/test_results_windows_v013.txt) | 2 path prefixes |
| RC-084 | v016 Windows test log | [Original](../../../evidence/test_results_windows_v016.txt) | [Redacted](redacted/evidence/test_results_windows_v016.txt) | 1 path prefix |

## Reading the results

- **RC-014.** The V3.6 runner checks the original metadata against a pinned SHA-256. Keep the original at its current path. The redacted metadata is for display only.
- **RC-059 to RC-061.** The XML and console log list the same 303 tests in the same order. The records show 303 passes, 535 of 535 statements covered and 171 of 172 branches covered.
- **RC-075.** The installation check reports an invalid division when computing the drift ratio. The zero exit code does not validate the printed ratio of 0.0. Do not use that value as evidence of zero drift. The warning is preserved in both versions.
- **RC-076, RC-081, RC-083 and RC-084.** The logs report 228, 13, 21 and 270 passing tests respectively. These historical suites overlap. Keep the results separate.

The v0.1.9 folder groups earlier records for reference. No historical experiment was rerun to create these copies.

## Verify the files

[SHA256SUMS.txt](SHA256SUMS.txt) lists all 18 files in pairs, original first. Paths are relative to the repository root. Use the Git blobs for verification to avoid any line-ending conversion during checkout. From the root of this revision, run the following with Python 3 and Git.

~~~python
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

manifest = Path("research-evidence/v0.1.9/historical/SHA256SUMS.txt")
entries = manifest.read_text(encoding="utf-8").splitlines()
seen = set()
for line in entries:
    expected, path = line.split("  ", 1)
    contents = check_output(["git", "show", "HEAD:" + path])
    if path in seen or sha256(contents).hexdigest() != expected:
        raise SystemExit("Duplicate path or digest mismatch for " + path)
    seen.add(path)
if len(seen) != 18:
    raise SystemExit("Expected 18 unique evidence files")
print("Verified all nine pairs")
~~~

The [source revision](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/tree/f8584996db1e4d74f7cebd9079803024d4f49aa6) identifies the original bytes. The [repository annotations](../../../REUSE.toml) credit Debmalya Ray (2026) and identify [CC BY 4.0](../../../LICENSES/CC-BY-4.0.txt) for these nine records. The table identifies the changes made to each reading copy.
