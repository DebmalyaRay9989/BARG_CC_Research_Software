<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Portable SciFact-Open preparation

The public dataset preparation script removes the original
machine-specific path to the previous SciFact split.

By default, it expects:

    data/scifact_previous/split.csv

Alternatively, configure the BARGCC_PREVIOUS_SPLIT
environment variable before execution.

PowerShell example:

    $env:BARGCC_PREVIOUS_SPLIT = "data/scifact_previous/split.csv"
    python prepare_scifact_open_50k.py

The original corpus, previous split and checksum requirements
remain applicable.

The portable path modification was syntax-checked.
The modified script has not been used to rerun the experiments.

Dataset-derived inputs remain subject to upstream terms.
