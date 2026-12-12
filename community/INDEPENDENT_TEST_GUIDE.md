# Independent evaluation: BARG-CC 0.1.6.post1

This guide is an invitation, not a completed third-party evaluation. Any evaluator should record their relationship to the project and report successful and unsuccessful results. No positive endorsement is requested.

## Clean environment

With Python 3.10–3.13 installed, create a clean environment outside the repository. For Windows PowerShell:

```powershell
py -3.11 -m venv .bargcc-eval
.\.bargcc-eval\Scripts\python.exe -m pip install bargcc==0.1.6.post1
.\.bargcc-eval\Scripts\python.exe -m pip check
.\.bargcc-eval\Scripts\python.exe community/smoke_check.py
```

Run the final command from the repository root, or provide the full path to the downloaded smoke_check.py. On Linux/macOS, use `python3 -m venv .bargcc-eval` and `.bargcc-eval/bin/python` in place of the Windows executable. Adjust the Python launcher if needed. Do not install the local source over the pinned release. The script refuses an import from an uninstalled source checkout when its file is outside the installed distribution root.

## What the test covers

A one-dimensional robust case, a strict threshold equality, a nearest-centroid tie, and an adjacent-binary64 boundary case are evaluated with the hybrid filter enabled and disabled. This is a smoke test, not full regression testing or replication of the research results. A failure is useful evidence: record the actual exception and environment rather than adjusting expected values to pass.

## Evidence archive (optional)

Download the pinned V4.1 archive from https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/releases/tag/mloss-v4.1-evidence . Expected size: 7,194,353 bytes. Expected SHA-256: `b772bfa7c9697e66963626a78f0b21fd1dd2d875e774f4b5ce41b3f9a4f2cece`.

Verify with `Get-FileHash -Algorithm SHA256 <path-to-zip>` (PowerShell) or `sha256sum <path-to-zip>` (Linux). Inspect archive instructions before executing code. Integrity verification alone is not experiment replication. Report precisely which scripts and outputs were reproduced and which were not.

## Submit feedback

Use the [evaluation issue form](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/issues/new?template=reproducibility.yml). Include version, OS, Python version, commands, actual outputs and limitations. State whether you are a maintainer, collaborator, or independent evaluator. Public acknowledgement requires consent. Do not share confidential files or private information.
