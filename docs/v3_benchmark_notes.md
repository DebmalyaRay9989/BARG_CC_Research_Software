# V3 benchmark evidence (author review)

This update preserves the existing BARG-CC 0.1.3 software code. It includes a new paper revision and research example/evidence, not a new PyPI distribution. The original results are copied verbatim. The aggregate and exploratory statistics are in `evidence/statistical_summary_v3.json`; SDs use n-1; paired t intervals are unadjusted, and Wilcoxon tests are exact two-sided. Five overlapping splits are not independent samples. The zero-radius checks and Digits platform replay must not be counted as independent new evidence.

MFEAT: obtain the six files from https://archive.ics.uci.edu/dataset/72/multiple+features (CC BY 4.0, Duin 1998, DOI 10.24432/C5HC70); the source dataset is not included.

```powershell
python examples/mfeat_research_audit.py --data-dir "E:\JOSS\datasets\MFEAT_clean" --seeds 11 23 42 47 59 --radii 0 0.05 0.1 0.2 --draws 20 --output evidence/mfeat_multiseed_replay.json
```

The published package is v0.1.3; install with `python -m pip install bargcc==0.1.3`. The new example is repository-level evidence, not a claim it was in the original release archive.

Do not cite an unverified version DOI; confirm the Zenodo archive and add the actual DOI to citation metadata. Existing author names are retained pending contribution/consent checks. No assertion of completed human review, independent external uptake or JOSS eligibility is made.
