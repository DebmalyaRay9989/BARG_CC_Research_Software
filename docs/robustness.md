# Robustness and Baseline Evaluation

## Experimental Protocol

The BARG-CC 0.1.6.post1 robustness experiments use the Digits dataset containing 1,797 samples. The external baseline comparison evaluates concatenation, uniform fusion and reliability fusion under clean and synthetically corrupted conditions.

## Baseline Comparison

| Scenario | Method | ARI | NMI |
|---|---|---:|---:|
| Clean | Concatenation | 0.6680 | 0.7429 |
| Clean | Uniform fusion | 0.6677 | 0.7428 |
| Clean | Reliability fusion | 0.6677 | 0.7428 |
| Corrupted | Concatenation | 0.5691 | 0.6359 |
| Corrupted | Uniform fusion | 0.5689 | 0.6356 |
| Corrupted | Reliability fusion | 0.5173 | 0.6307 |

The initial reliability-fusion configuration does not consistently outperform simpler baselines.

## Gating Sensitivity

| Noise SD | Uniform | 25% gate | 50% gate | 100% gate |
|---:|---:|---:|---:|---:|
| 0.00 | 0.6680 | 0.6611 | 0.6581 | 0.5354 |
| 0.25 | 0.6553 | 0.6601 | 0.6551 | 0.5335 |
| 0.75 | 0.5554 | 0.5947 | 0.6288 | 0.5293 |
| 1.50 | 0.2615 | 0.3142 | 0.3981 | 0.4900 |

The sensitivity experiments use five seeds: 101, 103, 107, 109 and 113.

## Scientific Interpretation

Reliability gating presents a trade-off between information preservation and corruption suppression. Weak or moderate gating can be preferable under limited corruption, whereas stronger gating can improve robustness under severe corruption.

## Limitations

- The corruption process is synthetic.

- Oracle corruption flags are used instead of learned reliability estimates.

- The experiments are transductive.

- Both experiments use the same underlying Digits dataset and do not constitute independent dataset validation.

- No universal optimal gating strength is established.

- Clustering quality and numerical certification are distinct evaluation objectives.

- All investigated settings are reported; the results do not establish a prospectively validated gating-selection policy.

## Experimental Evidence

- [External baseline benchmark](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/evidence/mloss_v016_post1/external_digits_benchmark.json)

- [Gating sensitivity benchmark](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/evidence/mloss_v016_post1/gating_sensitivity_benchmark.json)

- [External baseline experiment script](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/examples/benchmark_external_digits_v016_post1.py)

- [Gating sensitivity experiment script](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/examples/benchmark_gating_sensitivity_v016_post1.py)

<!-- bargcc-figures:gating:start -->

## Gating sensitivity figure

![Gating sensitivity versus noise level](assets/benchmarks/gating_sensitivity.svg)

Mean ± sample standard deviation across five seeds. The experiments use synthetic corruption and oracle flags, not learned reliability. The zero-noise condition retains active flags as a negative control. The concatenation comparator remains in the archived evidence; this figure focuses on uniform versus gated fusion.

<!-- bargcc-figures:gating:end -->
