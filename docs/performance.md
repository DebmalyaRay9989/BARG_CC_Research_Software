# Performance and Scalability

## Benchmark Environment

- Software: BARG-CC 0.1.6.post1

- Processor: Intel Core i7-13700HX

- Physical cores: 16

- Logical processors: 24

- Installed memory: approximately 16 GiB

- Python: 3.11.18

- NumPy: 2.4.6

- Platform: Windows

- Random seed: 42

## Exact Integer Certification

| Samples | Dimensions | Rational (ms) | Integer (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 100 | 24 | 43.486 | 2.500 | 17.39x |
| 300 | 64 | 358.462 | 19.488 | 18.39x |
| 1000 | 169 | 4126.046 | 177.719 | 23.22x |

Across the three tested configurations, no decision or label disagreements were recorded. The experiment used three repetitions and four centroids per configuration.

## Hybrid Certification

| Samples | Dimensions | Integer (ms) | Hybrid (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 100 | 24 | 2.708 | 0.338 | 8.01x |
| 300 | 64 | 20.205 | 2.113 | 9.56x |
| 1000 | 169 | 155.881 | 21.918 | 7.11x |

The hybrid experiments used five repetitions. No certification or label disagreements were observed. All tested rows were resolved by the interval stage without requiring exact fallback.

These results concern synthetic normal-scale workloads and do not establish universal speedup.

## Memory Consumption

Median peak Python-traced memory in MiB, across three repetitions:

| Samples | Rational | Integer | Hybrid |
|---:|---:|---:|---:|
| 100 | 0.0200 | 0.0217 | 0.3691 |
| 300 | 0.0492 | 0.0539 | 1.2740 |
| 1000 | 0.1623 | 0.1625 | 3.3317 |

Numerical agreement was recorded for all tested configurations.

The hybrid implementation trades increased traced memory consumption for lower execution time. These measurements represent Python-traced memory rather than total process resident memory.

## Limitations

The results are hardware-dependent and reflect three tested workload configurations. Sample count and dimensionality vary together, so the results do not independently establish scaling laws.

Zero observed disagreements are empirical findings, not a substitute for mathematical correctness guarantees.

## Reproducibility and Evidence

- [Exact integer benchmark](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/evidence/mloss_v016_post1/exact_integer_benchmark.json)

- [Hybrid benchmark](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/evidence/mloss_v016_post1/hybrid_benchmark.json)

- [Memory benchmark](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/evidence/mloss_v016_post1/memory_benchmark.json)

- [Complete MLOSS benchmark evidence](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/tree/main/evidence/mloss_v016_post1)

<!-- bargcc-figures:performance:start -->

## Computational performance figures

![Certification speedups](assets/benchmarks/certification_speedup.svg)

Separate benchmark runs compare integer against rational arithmetic (three repetitions), and hybrid against integer arithmetic (five repetitions). The ratios are not multiplied or treated as a single controlled comparison. Four centroids were used; rows and dimensions vary together.

![Peak Python-traced memory](assets/benchmarks/memory_consumption.svg)

Median peak Python-traced memory across three repetitions (logarithmic vertical axis). This is not total process RSS. The observed speed/memory trade-off is workload-dependent.

<!-- bargcc-figures:performance:end -->
