# V3 benchmark

This update preserves the existing BARG-CC 0.1.3 software code. It includes a new paper revision and research example/evidence, not a new PyPI distribution. The original results are copied verbatim. The aggregate and exploratory statistics are in `evidence/statistical_summary_v3.json`; SDs use n-1; paired t intervals are unadjusted, and Wilcoxon tests are exact two-sided. Five overlapping splits are not independent samples. The zero-radius checks and Digits platform replay must not be counted as independent new evidence.

MFEAT: obtain the six files from https://archive.ics.uci.edu/dataset/72/multiple+features (CC BY 4.0, Duin 1998, DOI 10.24432/C5HC70); the source dataset is not included.

```powershell
python examples/mfeat_research_audit.py --data-dir "E:\JOSS\datasets\MFEAT_clean" --seeds 11 23 42 47 59 --radii 0 0.05 0.1 0.2 --draws 20 --output evidence/mfeat_multiseed_replay.json
```

The published package is v0.1.3; install with `python -m pip install bargcc==0.1.3`. The new example is repository-level evidence, not a claim it was in the original release archive.

Do not cite an unverified version DOI; confirm the Zenodo archive and add the actual DOI to citation metadata. Existing author names are retained pending contribution/consent checks. No assertion of completed human review, independent external uptake or JOSS eligibility is made.

## Experimental Benchmark Results

The following results summarize the archived V3 experiments across five seeds.

| Dataset | Metric | Uniform | Gated |
|---|---|---:|---:|
| Digits | ARI | 0.148426 | 0.151612 |
| Digits | NMI | 0.306866 | 0.310860 |
| MFEAT | ARI | 0.849989 | 0.875559 |
| MFEAT | NMI | 0.883698 | 0.894429 |

## Certification Coverage

| Perturbation radius | Digits | MFEAT |
|---:|---:|---:|
| 0.00 | 100.00% | 100.00% |
| 0.05 | 84.11% | 90.00% |
| 0.10 | 61.33% | 73.50% |
| 0.20 | 12.50% | 26.75% |

## Exploratory Statistical Analysis

| Dataset | Metric | Paired t-test p | Wilcoxon p |
|---|---|---:|---:|
| Digits | ARI | 0.6040 | 0.4375 |
| Digits | NMI | 0.6436 | 1.0000 |
| MFEAT | ARI | 0.2342 | 0.1250 |
| MFEAT | NMI | 0.1793 | 0.1250 |

The observed improvements are descriptive. Statistical superiority is not established, and overlapping experimental splits limit inferential interpretation.

## Latest Software Validation

The historical V3 results correspond to the earlier software experiments. The current repository version is BARG-CC 0.1.6.post1.

```bash
python -m pip install bargcc==0.1.6.post1
```

Additional MLOSS benchmark evidence, including exact integer certification, hybrid certification, gating sensitivity and memory benchmarks, is available in the repository under `evidence/mloss_v016_post1/`.

## Research Reproducibility

- [Archived V3 statistical evidence](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/evidence/statistical_summary_v3.json)
- [Latest MLOSS benchmark evidence](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/tree/main/evidence/mloss_v016_post1)
- [Public installation validation](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/evidence/public_install_validation_v016_post1.txt)
- [Research software repository](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software)

<!-- bargcc-figures:coverage:start -->

## Certification coverage figure

![Certification coverage versus perturbation radius](assets/benchmarks/certification_coverage.svg)

Mean ± sample standard deviation across five archived runs. Overlapping splits limit inferential interpretation; zero-radius checks are not independent new evidence.

<!-- bargcc-figures:coverage:end -->
