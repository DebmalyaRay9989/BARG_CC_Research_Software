# Certification, storage and API timing

## Scientific documents

The eight-bit SciFact-Open comparison uses 15,000 held-out documents across 15 fitted models. Both tests use scale information available after quantization.

| Region | Certified | Evaluated | Coverage |
| --- | ---: | ---: | ---: |
| Coordinate box | 198,634 | 225,000 | 88.28% |
| Enclosing ball | 185,454 | 225,000 | 82.42% |

The box certified 13,180 additional assignments, a gain of 5.86 percentage points. The box is a companion experiment. Across both scientific text workloads, frozen-input replay compared 11,174,625 result values with zero recorded mismatches. These values come from the same 2,234,925 cases. Replay reused the features and centers.

## Receipt representations

The exact fixed-center ball test certified 235,055 of 309,600 cases (75.92%). The sufficient distance-gap test certified 194,482 (62.82%). The difference of 40,573 cases gives 13.10 percentage points when calculated from the unrounded counts. The conditional merchant-grouped 95% bootstrap interval was 11.69 to 14.74 percentage points.

A separate exact arithmetic implementation compared 1,238,400 decision values over 309,600 cases. It recorded zero decision mismatches, invalid reconstruction bounds or false certificates in this comparison.

## Serialized storage

| Workload | Baseline bytes | Adaptive bytes | Saving |
| --- | ---: | ---: | ---: |
| SciFact | 797,723 | 326,699 | 59.05% |
| SciFact-Open subset | 7,695,008 | 3,150,112 | 59.06% |
| SROIE2019 | 12,330,745 | 4,530,313 | 63.26% |

The scientific text baselines store float32. The SROIE2019 baseline preserves its original stored precision. Adaptive storage includes fallback to original precision. Receipt storage counts headers, precision indicators, scales, codes, fallback data and padding. It excludes shared identifiers, models and filesystem allocation.

## Timing

On the evaluated Windows system, the ratio of aggregate gap API time to exact API time was 1.850 (paired bootstrap 95% interval 1.825 to 1.875). Six of 500 configurations showed no speed improvement. The comparison used two threads and five paired repetitions per configuration. It excludes fitting, quantization, bound construction, warm-up and I/O. The comparator was the gap API. The ratio does not describe the float64 bisector, overall retrieval latency or another machine.
