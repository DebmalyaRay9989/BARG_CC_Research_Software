# Enhanced-source benchmark record (provisional)

Source: `0cc114e8cbfa73dd0afd83867588337245ccad83`. These are author-reported console results, not an independent inspection or replication of the evidence ZIP. Confirm against the raw CSV/JSON files and source provenance before publication. Counts are repeated decisions across storage modes; not unique observations.

## Fixed-center embedding quantization

| Dataset | N per mode | K | D | float32 certified | float16 certified | INT8 certified |
|---|---:|---:|---:|---:|---:|---:|
| Digits held out | 540 | 10 | 64 | 540 | 540 | 539 |
| Gaussian | 1000 | 100 | 128 | 1000 | 992 | 822 |
| Gaussian | 1000 | 100 | 384 | 1000 | 984 | 658 |
| Gaussian | 1000 | 100 | 768 | 1000 | 982 | 532 |
| Constructed rounding boundary | 3 | 2 | 2 | 2 | 2 | 3 |
| 20 Newsgroups TF-IDF/SVD | 1000 | 100 | 384 | 1000 | 999 | 921 |
| Total | 4543 | — | — | 4542 | 4499 | 3475 |

Overall: 12,516/13,629 certified (91.83%); 30 observed assignment changes (1 float32, 3 float16, 26 INT8); zero certified changes. Real-world, synthetic and deliberately constructed cases must remain distinguished. Repeated smoke cases from the external benchmark run are excluded. INT8 means reconstructed values audited using actual displacement bounds, not a native INT8 certificate API. The 20 Newsgroups features are train-fitted TF-IDF/SVD, not pretrained neural embeddings. Training uses 4,000 documents; held-out testing uses 1,000, with seed 20261214.

## Joint uncertainty

The small samples total 129 decisions (43 per mode), of which 103 are certified: float32 41/43, float16 41/43, INT8 21/43. Two observed label changes, both uncertified. Do not extrapolate these samples to full-dataset joint uncertainty coverage.

## Timing

The reported matched benchmark speedups use median times over three repetitions on identical samples of up to 32 observations, pending raw runner verification. The maximum reported sample speedup is 81.79x (Gaussian D=768, float16). The three-row boundary cases show overhead instead of a speedup. These are not end-to-end application measurements.

A separate 1,000-row 20 Newsgroups float32, zero-radius experiment reported direct exact 9.0546386 s, filtered 0.1992211 s (45.45x relative to direct exact), and FAISS IndexFlatL2 search 0.0044285 s (excluding index construction). No ties, no label or flag disagreements between the exact and filtered implementations, and no FAISS label disagreements were reported. All 1,000 rows were interval-resolved. Single-run timing is descriptive only; FAISS search does not compute a robustness certificate.

## Regression evidence

[Workflow 49230883027](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/runs/49230883027) evaluated 476 tests on 12 OS/Python combinations, yielding 5,712 repeated test executions with no failures, errors or skips according to the downloaded XML summaries. Local combined coverage 98% (rounded); new numerical, unified assurance and audit CLI modules 100% in the reported Windows run. This is not independent external evaluation.
