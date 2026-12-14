# Reproduction and provenance

## Install the validated source

```bash
git clone https://github.com/DebmalyaRay9989/BARG_CC_Research_Software.git
cd BARG_CC_Research_Software
git checkout --detach 0cc114e8cbfa73dd0afd83867588337245ccad83
python -m pip install -e ".[dev,torch]"
python -m pip check
python -m pytest -q
python benchmarks/voronoi_audit.py --output voronoi-ci-audit.json
```

Use a fresh isolated environment; record Python, OS, NumPy, scikit-learn, PyTorch, hardware and thread settings. The reported CI suite used Python 3.10–3.13 on three operating systems. For local coverage, install `pytest-cov` separately if absent, then run `python -m pytest -q --cov=bargcc --cov-branch --cov-report=json`.

## External benchmark evidence

The local author-generated evidence archive is `BARG_CC_V017_JMLR_Corrected_20261214_143449.zip`; reported SHA256 `53AB4BD43780CCE20214420F11856EB6F2AC95FB2A6059529A3B556BFC60C7E3`. It was verified locally against its 46-entry payload manifest. The archive itself has not been independently inspected here, and no public availability link is established. Before manuscript submission, inspect nested files, compare source archive with Git, recompute all statistics, preserve executable data-preparation and FAISS scripts, verify dataset redistribution permissions, and create an immutable enhanced-source archive. Do not represent the old PyPI release or DOI as containing the enhanced code.

The supplied local benchmark runner was invoked with `--profile standard --output <directory>` and with `--profile smoke --external <embeddings.npz> --output <directory>` for the 20 Newsgroups evaluation. Preserve the exact runner, raw CSV/JSON, dataset metadata and NPZ representations in a reviewed reproduction bundle. The smoke run includes repeated small cases; only the external rows are added to standard results. The benchmark runner is separate from the core API. These commands describe the reported author workflow, not a claim that all external scripts are published in Git.

## Evidence and claims

Verify manifest hashes and lengths without self-reference. Archive integrity establishes byte consistency with the recorded manifest, not experimental validity. Record commit and source location rather than relying on the shared version string. Keep raw logs, failed runs and negative results. Invite independent replication and record it separately from author-run testing and package downloads.
