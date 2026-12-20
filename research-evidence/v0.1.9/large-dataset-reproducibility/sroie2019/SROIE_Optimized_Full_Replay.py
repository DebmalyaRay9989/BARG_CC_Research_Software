# SPDX-License-Identifier: MIT
import csv
import hashlib
import json
import sys
import time
import ctypes

from pathlib import Path
from datetime import datetime, timezone

import numpy as np

root = Path.cwd()
replay = root / "SROIE_Replay_Audit"
out = Path(__file__).resolve().parent

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )
    temp.replace(path)

def available_ram():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("total_phys", ctypes.c_ulonglong),
            ("avail_phys", ctypes.c_ulonglong),
            ("total_page", ctypes.c_ulonglong),
            ("avail_page", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("avail_virtual", ctypes.c_ulonglong),
            ("avail_extended", ctypes.c_ulonglong)
        ]

    state = MemoryStatus()
    state.length = ctypes.sizeof(state)

    require(
        ctypes.windll.kernel32.GlobalMemoryStatusEx(
            ctypes.byref(state)
        ),
        "Memory status unavailable"
    )

    return state.avail_phys / (1024 ** 3)

start = time.perf_counter()

print("=" * 65)
print("BARG-CC 0.1.9 EXHAUSTIVE OPTIMIZED ORACLE")
print("STEP 8H.4B.4E.4B")
print("=" * 65)

# 1. Verify oracle and previous pilot.

oracle_path = out / "SROIE_Separate_Oracle.py"

oracle_hash = (
    "418ec64bb976421c74a44d7b9278a3650"
    "d24c896d5cab02295d5278a7d3c38c6"
)

require(
    sha256(oracle_path) == oracle_hash,
    "Oracle checksum mismatch"
)

pilot_path = out / "Oracle_Pilot_Report.json"
pilot = read_json(pilot_path)

require(
    pilot["status"] == "PASS"
    and pilot["oracle_sha256"] == oracle_hash
    and pilot["configurations_passed"] == 15
    and pilot["evaluation_cases"] == 120
    and pilot["decision_values_compared"] == 480
    and pilot["decision_mismatches"] == 0
    and pilot["invalid_bounds"] == 0
    and pilot["false_certificates"] == 0
    and pilot["bargcc_imported"] is False,
    "Oracle pilot verification failed"
)

sys.path.insert(0, str(out))

from SROIE_Separate_Oracle import (
    Oracle, rational, squared, self_test
)

require(self_test() == 10, "Oracle self-test failed")

print("[PASS] ORACLE SOURCE AND PILOT VERIFIED")

previous_path = (
    replay / "SROIE_Certification_Full_Replay_Report.json"
)

previous = read_json(previous_path)

require(
    previous["status"] == "PASS"
    and previous["configurations_passed"] == 900
    and previous["evaluation_cases"] == 309600
    and previous["decision_value_mismatches"] == 0,
    "Previous scientific replay incomplete"
)

print("[PASS] PREVIOUS FULL REPLAY VERIFIED")

# 2. Verify original numerical inventory.

source = Path(
    read_json(
        replay / "SROIE_Discovery_Report.json"
    )["source_directory"]
)

require(source.is_dir(), "Original evidence missing")

inventory = replay / "SROIE_Numerical_SHA256.csv"

inventory_hash = (
    "b02f842c420bdfcb03ee82157cca781023"
    "aa34dbe833177ca5ff4bd30d6e5b62"
)

require(
    sha256(inventory) == inventory_hash,
    "Numerical inventory checksum mismatch"
)

with inventory.open(
    encoding="utf-8-sig", newline=""
) as f:

    rows = list(csv.DictReader(f))

hashes = {
    r["path"].replace("\\", "/"):
        r["sha256"].lower()
    for r in rows
}

require(
    len(rows) == len(hashes) == 1217,
    "Unexpected numerical inventory"
)

def verify_file(path):
    relative = path.relative_to(source).as_posix()

    require(
        relative in hashes,
        f"Missing checksum: {relative}"
    )

    actual = sha256(path)

    require(
        actual == hashes[relative],
        f"Checksum mismatch: {relative}"
    )

    return actual

# 3. Verify original document identities.

manifest = (
    source / "Audit_20261218_153452"
    / "Image_and_text_unique.csv"
)

centroid_report = read_json(
    replay / "SROIE_Centroid_Replay_Report.json"
)

manifest_hash = sha256(manifest)

require(
    manifest_hash ==
    centroid_report["manifest_sha256"].lower(),
    "Manifest checksum mismatch"
)

with manifest.open(
    encoding="utf-8-sig", newline=""
) as f:

    test_ids = np.asarray([
        r["DocumentID"]
        for r in csv.DictReader(f)
        if r["Split"] == "test"
    ], dtype=str)

require(
    len(test_ids) == len(set(test_ids)) == 344,
    "Testing partition mismatch"
)

print("[PASS] DOCUMENT IDENTITIES VERIFIED")

# 4. Verify original certification protocol.

original_script = source / "SROIE_Full_Certification.py"
script_hash = sha256(original_script)

require(
    script_hash ==
    previous["original_script_sha256"].lower(),
    "Original certification script mismatch"
)

# 5. Define complete experiment grid.

gpu = source / "SROIE_4B_GPU"
fusion = source / "SROIE_4F_Fusion"

models = (
    source / "SROIE_5A_Clustering" / "Models"
)

cert = source / "SROIE_6B_Full_Certification"

representations = {
    "E5": (gpu, 768),
    "ResNet50": (gpu, 2048),
    "Fused": (fusion, 2816),
    "PCA128": (fusion, 128),
    "PCA128_normalized": (fusion, 128)
}

cluster_counts = [5, 10, 20, 50]
seeds = [11, 23, 37, 47, 59]
depths = list(range(4, 13))

grid = {
    (rep, k, seed, bits)
    for rep in representations
    for k in cluster_counts
    for seed in seeds
    for bits in depths
}

require(len(grid) == 900, "Grid mismatch")




from SROIE_Optimized_Oracle import (
    OptimizedOracle,
    valid_reconstruction_bound
)

benchmark_path = out / "Oracle_Optimization_Benchmark.json"
benchmark = read_json(benchmark_path)

optimized_path = out / "SROIE_Optimized_Oracle.py"
optimized_hash = sha256(optimized_path)

require(
    benchmark["status"] == "PASS"
    and benchmark["oracle_sha256"] == optimized_hash
    and benchmark["decision_mismatches"] == 0,
    "Optimized benchmark verification failed"
)

require(
    available_ram() >= 0.75,
    "Insufficient available RAM. Close applications."
)

print("[PASS] OPTIMIZED ORACLE BENCHMARK VERIFIED")




# =========================================================
# EXHAUSTIVE OPTIMIZED ORACLE REPLAY
# =========================================================

pilot_report_path = out / "Optimized_Pilot_Report.json"
pilot_report = read_json(pilot_report_path)

require(
    pilot_report["status"] == "PASS"
    and pilot_report["optimized_sroie_pilot_completed"]
    and pilot_report["optimized_oracle_sha256"] == optimized_hash,
    "Pilot provenance verification failed"
)

import gc

cluster_counts = [5, 10, 20, 50]
seeds = [11, 23, 37, 47, 59]
bit_depths = list(range(4, 13))

expected_keys = {
    (rep, k, seed, bits)
    for rep in representations
    for k in cluster_counts
    for seed in seeds
    for bits in bit_depths
}

require(
    len(expected_keys) == 900,
    "Unexpected experiment configuration count"
)

fields = [
    "exact_flags",
    "nominal_labels",
    "decoded_labels",
    "decoded_unique"
]

progress_path = out / "Optimized_Full_Progress.json"

identity = {
    "protocol": "SROIE_OPTIMIZED_EXHAUSTIVE_V1",
    "optimized_oracle_sha256": optimized_hash,
    "rational_oracle_sha256": oracle_hash,
    "runner_sha256": sha256(Path(__file__)),
    "pilot_report_sha256": sha256(pilot_report_path),
    "inventory_sha256": inventory_hash,
    "manifest_sha256": manifest_hash,
    "previous_replay_sha256": sha256(previous_path)
}

results = []
completed = set()

def config_key(row):
    return (
        row["representation"],
        row["clusters"],
        row["seed"],
        row["bits"]
    )

def validate_record(row):

    require(
        config_key(row) in expected_keys,
        "Unexpected checkpoint configuration"
    )

    require(
        row["status"] == "PASS"
        and row["documents"] == 344
        and row["decision_values_compared"] == 1376
        and row["decision_mismatches"] == 0
        and row["reconstruction_bounds_checked"] == 344
        and row["invalid_bounds"] == 0
        and row["false_certificates"] == 0,
        "Invalid completed checkpoint"
    )

def save_state(status):

    atomic_json(
        progress_path,
        {
            "identity": identity,
            "expected_configurations": 900,
            "completed_configurations": len(results),
            "results": results,
            "status": status
        }
    )

if progress_path.exists():

    previous = read_json(progress_path)

    require(
        previous["identity"] == identity,
        "Checkpoint provenance mismatch"
    )

    require(
        previous["expected_configurations"] == 900,
        "Checkpoint target mismatch"
    )

    results = previous["results"]

    require(
        previous["completed_configurations"] == len(results),
        "Checkpoint count mismatch"
    )

    for row in results:

        validate_record(row)

        key = config_key(row)

        require(
            key not in completed,
            "Duplicate checkpoint configuration"
        )

        completed.add(key)

    print(
        f"[PASS] RECOVERED {len(completed)} CONFIGURATIONS"
    )

else:

    print("[PASS] STARTING FRESH OPTIMIZED REPLAY")
    save_state("IN_PROGRESS")

session_start = time.perf_counter()

# =========================================================
# PROCESS ALL REPRESENTATIONS AND MODELS
# =========================================================

for rep, (folder, dim) in representations.items():

    if available_ram() < 0.75:

        save_state("PAUSED_LOW_MEMORY")

        raise RuntimeError(
            "Available RAM below 0.75 GB. "
            "Close applications and resume."
        )

    feature_path = folder / f"{rep}_test.npy"
    feature_hash = verify_file(feature_path)

    X = np.load(
        feature_path,
        allow_pickle=False,
        mmap_mode="r"
    )

    require(
        X.shape == (344, dim),
        "Feature shape mismatch"
    )

    require(
        X.dtype in (np.dtype("float32"), np.dtype("float64")),
        "Unsupported feature dtype"
    )

    print("\nREPRESENTATION:", rep)

    for k in cluster_counts:

        for seed in seeds:

            model_path = models / f"{rep}_k{k}_s{seed}.npz"
            model_hash = verify_file(model_path)

            with np.load(
                model_path, allow_pickle=False
            ) as model:

                C = model["centers"]

                require(
                    np.array_equal(
                        model["test_ids"], test_ids
                    ),
                    "Model identity mismatch"
                )

            require(
                C.shape == (k, dim),
                "Centroid shape mismatch"
            )

            require(
                C.dtype in (
                    np.dtype("float32"),
                    np.dtype("float64")
                ),
                "Unsupported centroid dtype"
            )

            model_oracle = None

            for bits in bit_depths:

                key = (rep, k, seed, bits)

                if key in completed:
                    continue

                if available_ram() < 0.40:

                    save_state("PAUSED_LOW_MEMORY")

                    raise RuntimeError(
                        "Low available RAM. "
                        "Checkpoint saved. Resume later."
                    )

                t0 = time.perf_counter()

                if model_oracle is None:
                    model_oracle = OptimizedOracle(C)

                qpath = (
                    cert / "Quantization"
                    / f"{rep}_b{bits}.npz"
                )

                checkpoint = (
                    cert / "Checkpoints"
                    / f"{rep}_k{k}_s{seed}_b{bits}.npz"
                )

                qhash = verify_file(qpath)
                checkpoint_hash = verify_file(checkpoint)

                with np.load(
                    qpath, allow_pickle=False
                ) as q:

                    require(
                        str(q["source_hash"]).lower()
                        == feature_hash,
                        "Quantization source mismatch"
                    )

                    require(
                        str(q["script_hash"]).lower()
                        == script_hash,
                        "Quantization protocol mismatch"
                    )

                    require(
                        int(q["bits"]) == bits,
                        "Bit depth mismatch"
                    )

                    codes = q["codes"]
                    scale = q["scale"]
                    bounds = q["bounds"]

                decoded = codes.astype(np.float64) * scale

                require(
                    decoded.shape == (344, dim)
                    and bounds.shape == (344,),
                    "Quantization shape mismatch"
                )

                require(
                    bounds.dtype in (
                        np.dtype("float32"),
                        np.dtype("float64")
                    ),
                    "Unsupported radius dtype"
                )

                require(
                    np.isfinite(bounds).all()
                    and np.all(bounds >= 0),
                    "Invalid numerical bounds"
                )

                with np.load(
                    checkpoint, allow_pickle=False
                ) as saved:

                    require(
                        str(saved["protocol"])
                        == "SROIE_6B_FULL_V1",
                        "Checkpoint protocol mismatch"
                    )

                    require(
                        np.array_equal(
                            saved["ids"], test_ids
                        ),
                        "Checkpoint identity mismatch"
                    )

                    for field, expected in [
                        ("script_hash", script_hash),
                        ("model_hash", model_hash),
                        ("quant_hash", qhash)
                    ]:

                        require(
                            str(saved[field]).lower()
                            == expected,
                            f"Checkpoint linkage: {field}"
                        )

                    historical = {
                        field: saved[field]
                        for field in fields
                    }

                require(
                    all(
                        historical[f].shape == (344,)
                        for f in fields
                    ),
                    "Historical decision shape mismatch"
                )

                exact_certified = 0

                for i in range(344):

                    valid = valid_reconstruction_bound(
                        X[i], decoded[i], bounds[i]
                    )

                    flag, label = model_oracle.certify(
                        X[i], bounds[i]
                    )

                    unique, decoded_label = (
                        model_oracle.certify(
                            decoded[i], 0.0
                        )
                    )

                    observed = {
                        "exact_flags": bool(flag),
                        "nominal_labels": int(label),
                        "decoded_labels": int(decoded_label),
                        "decoded_unique": bool(unique)
                    }

                    expected = {
                        f: historical[f][i].item()
                        for f in fields
                    }

                    mismatches = sum(
                        observed[f] != expected[f]
                        for f in fields
                    )

                    false_certificate = bool(
                        flag and (
                            label != decoded_label
                            or not unique
                        )
                    )

                    if (
                        mismatches
                        or not valid
                        or false_certificate
                    ):

                        contradiction = {
                            "representation": rep,
                            "clusters": k,
                            "seed": seed,
                            "bits": bits,
                            "index": i,
                            "document_id": str(test_ids[i]),
                            "observed": observed,
                            "historical": expected,
                            "decision_mismatches": mismatches,
                            "valid_bound": bool(valid),
                            "false_certificate":
                                false_certificate
                        }

                        atomic_json(
                            out / "Optimized_Full_Contradiction.json",
                            contradiction
                        )

                        save_state("FAILED")

                        raise RuntimeError(
                            f"Numerical contradiction: {key}, {i}"
                        )

                    exact_certified += int(flag)

                record = {
                    "representation": rep,
                    "dimension": dim,
                    "clusters": k,
                    "seed": seed,
                    "bits": bits,
                    "documents": 344,
                    "decision_values_compared": 1376,
                    "decision_mismatches": 0,
                    "reconstruction_bounds_checked": 344,
                    "invalid_bounds": 0,
                    "false_certificates": 0,
                    "exact_certified": exact_certified,
                    "feature_sha256": feature_hash,
                    "model_sha256": model_hash,
                    "quantization_sha256": qhash,
                    "checkpoint_sha256": checkpoint_hash,
                    "elapsed_seconds":
                        time.perf_counter() - t0,
                    "status": "PASS"
                }

                validate_record(record)

                results.append(record)
                completed.add(key)

                save_state("IN_PROGRESS")

                print(
                    f"[PASS] {len(results)}/900 | "
                    f"{rep} | k={k} | seed={seed} | "
                    f"bits={bits} | "
                    f"Mismatches=0 | Invalid bounds=0 | "
                    f"Time={record['elapsed_seconds']:.2f}s | "
                    f"RAM={available_ram():.2f}GB",
                    flush=True
                )

                del codes, scale, bounds, decoded, historical

            del C, model_oracle
            gc.collect()

    del X
    gc.collect()

# =========================================================
# FINAL VERIFICATION
# =========================================================

require(
    completed == expected_keys
    and len(results) == 900,
    "Incomplete exhaustive configuration coverage"
)

def total(field):
    return sum(row[field] for row in results)

require(
    total("documents") == 309600,
    "Evaluation count mismatch"
)

require(
    total("decision_values_compared") == 1238400,
    "Decision count mismatch"
)

require(
    total("reconstruction_bounds_checked") == 309600,
    "Reconstruction bound count mismatch"
)

require(
    total("exact_certified") == 235055,
    "Exact certificate total mismatch"
)

print("[PASS] ALL EXHAUSTIVE NUMERICAL TOTALS")

# Reauthenticate all numerical artifacts, including
# those belonging to recovered configurations.

verified_paths = {}

for row in results:

    rep = row["representation"]
    folder, dim = representations[rep]

    k = row["clusters"]
    seed = row["seed"]
    bits = row["bits"]

    paths = [
        (
            folder / f"{rep}_test.npy",
            "feature_sha256"
        ),
        (
            models / f"{rep}_k{k}_s{seed}.npz",
            "model_sha256"
        ),
        (
            cert / "Quantization" / f"{rep}_b{bits}.npz",
            "quantization_sha256"
        ),
        (
            cert / "Checkpoints"
            / f"{rep}_k{k}_s{seed}_b{bits}.npz",
            "checkpoint_sha256"
        )
    ]

    for path, field in paths:

        if path not in verified_paths:
            verified_paths[path] = verify_file(path)

        require(
            verified_paths[path] == row[field],
            "Numerical artifact provenance mismatch"
        )

require(
    sha256(optimized_path) == optimized_hash,
    "Optimized implementation changed"
)

require(
    sha256(oracle_path) == oracle_hash,
    "Rational implementation changed"
)

require(
    not any(
        n == "bargcc" or n.startswith("bargcc.")
        for n in sys.modules
    ),
    "Unexpected BARG-CC import"
)

with (
    out / "Optimized_Full_Results.csv"
).open("w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

save_state("PASS")

report = {
    "package": "bargcc",
    "version": "0.1.9",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "method": "exact_dyadic_integer_voronoi",
    **identity,
    "configurations": 900,
    "configurations_passed": 900,
    "exhaustive_configurations": 900,
    "sampled_configurations": 0,
    "evaluation_cases": total("documents"),
    "decision_values_compared":
        total("decision_values_compared"),
    "decision_mismatches": total("decision_mismatches"),
    "reconstruction_bounds_checked":
        total("reconstruction_bounds_checked"),
    "invalid_bounds": total("invalid_bounds"),
    "false_certificates": total("false_certificates"),
    "exact_certified": total("exact_certified"),
    "certificate_coverage_percent":
        100 * total("exact_certified") / 309600,
    "numerical_artifacts_reauthenticated":
        len(verified_paths),
    "progress_sha256": sha256(progress_path),
    "configuration_runtime_seconds":
        total("elapsed_seconds"),
    "current_session_seconds":
        time.perf_counter() - session_start,
    "bargcc_imported": False,
    "rational_checkpoint_reused": False,
    "original_evidence_modified": False,
    "optimized_full_replay_completed": True,
    "independent_replication_verified": False,
    "status": "PASS"
}

atomic_json(
    out / "Optimized_Full_Replay_Report.json",
    report
)

print("\n" + json.dumps(report, indent=4))

print("\n" + "=" * 72)
print("[PASS] ALL 900 EXHAUSTIVE CONFIGURATIONS")
print("[PASS] ALL 309600 EVALUATION CASES")
print("[PASS] ALL 1238400 DECISION COMPARISONS")
print("[PASS] ALL 309600 RECONSTRUCTION BOUNDS")
print("[PASS] ALL 235055 EXACT CERTIFICATES")
print("[PASS] ZERO NUMERICAL CONTRADICTIONS")
print("[PASS] NUMERICAL ARTIFACTS REAUTHENTICATED")
print("[PASS] EXHAUSTIVE OPTIMIZED ORACLE VERIFIED")
print("=" * 72)
