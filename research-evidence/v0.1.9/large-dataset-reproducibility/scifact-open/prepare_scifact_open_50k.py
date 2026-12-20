# SPDX-License-Identifier: MIT
import csv
import os
import json
import hashlib
from pathlib import Path

import numpy as np

SEED = 20261217
TARGET = 50000
TRAIN_SIZE = 35000
TEST_SIZE = 15000

source = Path("data/corpus.jsonl")

previous_split = Path(
    os.environ.get(
        "BARGCC_PREVIOUS_SPLIT",
        "data/scifact_previous/split.csv"
    )
)

output = Path("data/subset50k")

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

def text_hash(title, text):
    normalized = " ".join(
        (title + " " + text).split()
    ).casefold()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()

def records():
    with source.open("r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

require(source.is_file(), "SciFact-Open corpus missing")

require(
    previous_split.is_file(),
    "Previous SciFact split.csv missing"
)

expected_corpus_hash = (
    "ae01ebc375974110b7e672ce1a1866ba56"
    "ec15e450f4aededfd2f263aa1b640a"
)

corpus_hash = sha256(source)

require(
    corpus_hash == expected_corpus_hash,
    "Source corpus checksum mismatch"
)

print("[PASS] Source corpus checksum")

require(
    not output.exists(),
    "Subset output directory already exists; preserve it before rerunning"
)

# ------------------------------------------------------------
# Phase 1: Load all previous SciFact document IDs and text hashes
# ------------------------------------------------------------

with previous_split.open(
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    old_rows = list(csv.DictReader(f))

require(
    len(old_rows) == 5183,
    "Unexpected original SciFact split size"
)

old_ids = {
    str(row["doc_id"]) for row in old_rows
}

old_hashes = {
    row["normalized_text_hash"].strip().lower()
    for row in old_rows
}

require(
    len(old_ids) == 5183 and len(old_hashes) == 5183,
    "Unexpected previous SciFact group count"
)

print("Previous SciFact documents:", len(old_ids))

# ------------------------------------------------------------
# Phase 2: Identify all original SciFact text groups
# ------------------------------------------------------------

original_count = 0
total_count = 0

for d in records():

    total_count += 1

    if d["scifact_orig"] is True:

        original_count += 1

        old_ids.add(str(d["doc_id"]))

        old_hashes.add(
            text_hash(
                d["title"],
                " ".join(d["abstract"])
            )
        )

require(total_count == 500000, "Unexpected corpus count")

require(original_count == 5183, "Unexpected original count")

print("Original SciFact records excluded:", original_count)

# ------------------------------------------------------------
# Phase 3: Identify eligible unique documents
# ------------------------------------------------------------

groups = {}

excluded_overlap = 0
excluded_duplicates = 0
excluded_empty = 0
new_records = 0

for d in records():

    if d["scifact_orig"]:
        continue

    new_records += 1

    doc_id = str(d["doc_id"])

    title = d["title"]
    abstract = " ".join(d["abstract"])

    if not abstract.strip():
        excluded_empty += 1
        continue

    key = text_hash(title, abstract)

    if doc_id in old_ids or key in old_hashes:
        excluded_overlap += 1
        continue

    if key in groups:

        excluded_duplicates += 1

        # Deterministic representative for duplicate groups
        if doc_id < groups[key]:
            groups[key] = doc_id

    else:
        groups[key] = doc_id

    if new_records % 50000 == 0:
        print(
            "Additional records scanned:",
            f"{new_records:,}",
            flush=True
        )

require(
    new_records == 494817,
    "Unexpected number of additional documents"
)

eligible_count = len(groups)

require(
    eligible_count >= TARGET,
    "Insufficient eligible unique documents"
)

print("Eligible unique documents:", eligible_count)

# ------------------------------------------------------------
# Phase 4: Deterministic hash-ranked sample selection
# ------------------------------------------------------------

def selection_rank(key):

    prefix = f"BARGCC-SciFactOpen50K-v1|{SEED}|"

    return hashlib.sha256(
        (prefix + key).encode("ascii")
    ).hexdigest()

ranked = sorted(
    groups,
    key=lambda key: (selection_rank(key), key)
)

selected_keys = ranked[:TARGET]

selected = {
    key: groups[key]
    for key in selected_keys
}

del groups
del ranked

require(
    len(selected) == TARGET,
    "Incorrect selected group count"
)

require(
    len(set(selected.values())) == TARGET,
    "Duplicate selected document IDs"
)

print("[PASS] Deterministic selection: 50,000 documents")

# ------------------------------------------------------------
# Phase 5: Reproducible training/test split
# ------------------------------------------------------------

ordered_keys = sorted(selected)

rng = np.random.default_rng(SEED)

permutation = rng.permutation(TARGET)

test_keys = {
    ordered_keys[int(i)]
    for i in permutation[:TEST_SIZE]
}

train_keys = set(ordered_keys) - test_keys

require(
    len(train_keys) == TRAIN_SIZE,
    "Incorrect training size"
)

require(
    len(test_keys) == TEST_SIZE,
    "Incorrect test size"
)

require(
    not train_keys.intersection(test_keys),
    "Train/test overlap detected"
)

require(
    not set(selected).intersection(old_hashes),
    "Previous dataset text overlap detected"
)

print("[PASS] Training documents:", len(train_keys))
print("[PASS] Testing documents:", len(test_keys))

# ------------------------------------------------------------
# Phase 6: Recover selected document records
# ------------------------------------------------------------

sample = {}

for d in records():

    if d["scifact_orig"]:
        continue

    doc_id = str(d["doc_id"])

    title = d["title"]
    text = " ".join(d["abstract"])

    key = text_hash(title, text)

    if selected.get(key) != doc_id:
        continue

    require(
        doc_id not in sample,
        "Duplicate selected document"
    )

    sample[doc_id] = {
        "_id": doc_id,
        "title": title,
        "text": text,
        "normalized_text_hash": key
    }

require(len(sample) == TARGET, "Sample recovery mismatch")

output.mkdir(parents=True, exist_ok=False)

corpus_file = output / "corpus.jsonl"
split_file = output / "split.csv"

with corpus_file.open(
    "w", encoding="utf-8", newline="\n"
) as corpus_out, split_file.open(
    "w", encoding="utf-8", newline=""
) as split_out:

    writer = csv.writer(
        split_out,
        lineterminator="\n"
    )

    writer.writerow([
        "doc_id",
        "partition",
        "normalized_text_hash"
    ])

    for doc_id in sorted(sample):

        d = sample[doc_id]

        key = d["normalized_text_hash"]

        partition = (
            "test" if key in test_keys else "train"
        )

        corpus_out.write(
            json.dumps(
                {
                    "_id": doc_id,
                    "title": d["title"],
                    "text": d["text"]
                },
                ensure_ascii=False,
                separators=(",", ":")
            ) + "\n"
        )

        writer.writerow([
            doc_id,
            partition,
            key
        ])

# ------------------------------------------------------------
# Phase 7: Final provenance report
# ------------------------------------------------------------

report = {
    "dataset": "SciFact-Open 50K BARG-CC subset",
    "source_corpus_sha256": corpus_hash,
    "previous_split_sha256": sha256(previous_split),
    "source_documents": total_count,
    "original_scifact_documents_excluded": original_count,
    "additional_records_scanned": new_records,
    "additional_overlap_excluded": excluded_overlap,
    "exact_duplicate_records_excluded": excluded_duplicates,
    "empty_records_excluded": excluded_empty,
    "eligible_unique_documents": eligible_count,
    "selected_documents": TARGET,
    "training_documents": len(train_keys),
    "test_documents": len(test_keys),
    "train_test_text_overlap": 0,
    "previous_scifact_text_overlap": 0,
    "seed": SEED,
    "numpy_version": np.__version__,
    "selection_method": (
        "Seeded SHA256 ranking of normalized text groups"
    ),
    "partition_method": (
        "NumPy PCG64 permutation of sorted selected text hashes"
    ),
    "subset_corpus_sha256": sha256(corpus_file),
    "split_sha256": sha256(split_file),
    "planned_fitted_models": 15,
    "planned_quantization_depths": 9,
    "planned_document_fit_depth_cases": 2025000,
    "planned_ball_policy_comparisons": 4050000,
    "status": "PASSED",
    "scope": (
        "Author-side validation on additional documents; "
        "not independent researcher adoption."
    )
}

(output / "subset_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)

print(json.dumps(report, indent=2))

print("=" * 65)

print("SCIFACT-OPEN 50K SUBSET VERIFIED")
