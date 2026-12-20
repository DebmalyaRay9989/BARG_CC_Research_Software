# How to check the results

The software version is [bargcc 0.1.9](https://pypi.org/project/bargcc/0.1.9/). To install it in an isolated environment, run `python -m pip install bargcc==0.1.9`. Record the interpreter, dependencies, hardware, thread settings and exact source inputs. Installation alone supplies neither the experimental inputs nor the companion experiments.

## Workload design

1. Obtain data directly from the [providers](DATA_AVAILABILITY.md) under applicable permissions. Track duplicates and splits. Fit representation transforms and centroids on the training side only.
2. For SciFact use 3,628 training and 1,555 test documents. For the selected SciFact-Open subset use 35,000 training and 15,000 test documents. The subset protocol ranked normalized text groups with a seeded hash after excluding original SciFact and overlapping texts.
3. For both text workloads use TF-IDF with a 20,000-term vocabulary, randomized SVD to 128 dimensions and L2 normalization. Cross seeds 11, 23, 37, 47 and 59 with 20, 50 and 100 centers.
4. For SROIE2019 use 612 training and 344 test receipts. Evaluate E5, ResNet-50, fused features, PCA to 128 dimensions and normalized PCA features. Five seeds and center counts of 5, 10, 20 and 50 give 100 fits across the five representations.
5. Freeze fitted centers. Evaluate bit depths 4 through 12. Distinguish measured outward displacement bounds from scale-only quantizer bounds. Compare the companion box test to the scale ball at eight bits. Compare the exact and gap receipt tests using the same measured bounds.
6. Compare decisions with the specified replay or separate arithmetic implementation. Count abstentions, disagreements and invalid bounds separately. Bootstrap paired observations at the stated grouping level while keeping fitted models fixed.

## Arithmetic checks

- Multiply test documents by fits and depths for case counts. Eight-bit comparisons use a single depth.
- Divide certified cases by evaluated cases and multiply by 100 for coverage. Subtract the underlying counts before rounding percentage-point gains.
- Compute serialized saving as 100 times one minus the adaptive-to-original byte ratio.
- Compare paired API times using the ratio of sums over the same measurements. Distinguish that statistic from the median of individual ratios.
- For combined coverage, sum covered statements and branches and divide by the sum of their totals.

The aggregate files support arithmetic checks. Exact independent reconstruction also needs the frozen inputs, split definitions and companion code. This directory supplies no private inputs or controlled-access entitlement.
