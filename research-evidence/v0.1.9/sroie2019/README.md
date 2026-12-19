# BARG-CC 0.1.9 Research Validation

Debmalya Ray
International Institute of Information Technology Bangalore

## SROIE2019 Multimodal Document Evaluation

- 973 original receipt documents
- 956 retained documents after deduplication
- 612 training and 344 held-out documents
- E5-base-v2 text embeddings: 768 dimensions
- ResNet-50 image embeddings: 2,048 dimensions
- Multimodal fusion: 2,816 dimensions
- PCA representation: 128 dimensions
- 100 fitted clustering models
- 309,600 document-model-depth evaluations

### Reported results

- Exact geometric certification coverage: 75.922%
- Gap certification coverage: 62.817%
- Certification improvement: 13.105 percentage points
- Empirical assignment preservation: 99.082%
- Observed false certificates: 0
- Adaptive storage reduction: 63.260%
- Aggregate certification API speedup: 1.850x
- Faster runtime configurations: 494 of 500
- Separate arithmetic implementation: 1,800 sampled checks
- Observed arithmetic discrepancies: 0

## BEIR SciFact Text Corpus Evaluation

- 5,183 retained document groups
- 3,628 training documents
- 1,555 held-out documents
- TF-IDF and 128-component randomized SVD
- 15 fitted clustering models
- 209,925 document-model-depth evaluations
- Reported exact-oracle mismatches: 0
- Adaptive storage reduction: 59.046%
- Storage reduction versus fixed 12-bit: 14.786%

## Research Scope

The two benchmarks comprise 519,525 repeated
document-model-depth evaluation cases.

These are not independent documents or independent samples.
Results concern fixed-centroid assignment stability under the
evaluated perturbation protocols.

The notebook includes an educational reference implementation.
Its report-analysis execution passed on 19 December 2026.

Full independent benchmark replication, arbitrary refitting
guarantees and downstream retrieval accuracy remain outside
these claims. The SciFact source report is not attached here.

## Research Materials

- [Complete SROIE report](BARG_CC_SROIE_Complete_PCA.pdf)
- [PCA visualization](PCA_Cluster_Visualization.pdf)
- [Jupyter tutorial](BARG_CC_SROIE2019_Detailed_Research_Tutorial.ipynb)

## Installation

    pip install bargcc==0.1.9

PyPI:
https://pypi.org/project/bargcc/0.1.9/

The original Python package version and distributions remain unchanged.
