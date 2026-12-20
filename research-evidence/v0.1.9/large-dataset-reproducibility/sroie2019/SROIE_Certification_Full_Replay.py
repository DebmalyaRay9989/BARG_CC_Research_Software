# SPDX-License-Identifier: MIT
import ast
import csv
import json
import hashlib
import time
import traceback
import sys

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

root = Path.cwd()
out = root / "SROIE_Replay_Audit"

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

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("BARG-CC SROIE FULL CERTIFICATION REPLAY")
    print("=" * 65)

    preflight = read_json(
        out / "SROIE_Certification_Preflight_Report.json"
    )

    require(
        preflight["status"] == "PASS"
        and preflight["total_artifacts_verified"] == 945
        and preflight["artifact_checksum_mismatches"] == 0,
        "Certification preflight incomplete"
    )

    centroid_report = read_json(
        out / "SROIE_Centroid_Replay_Report.json"
    )

    require(
        centroid_report["status"] == "PASS"
        and centroid_report["models_passed"] == 100,
        "Centroid replay incomplete"
    )

    # Use the rebuilt wheel installation.

    rebuilt = (
        root / "Source_Build_Audit"
        / "Rebuilt_Wheel_Installed"
    )

    installation = read_json(
        root / "Source_Build_Audit"
        / "Rebuilt_Wheel_Installation_Report.json"
    )

    require(
        installation["status"] == "PASS",
        "Rebuilt wheel installation incomplete"
    )

    require(
        rebuilt.is_dir(),
        "Rebuilt package not found"
    )

    sys.path.insert(0, str(rebuilt))

    import numpy as np
    import bargcc

    from bargcc import (
        centroid_assignment_certificate,
        filtered_voronoi_centroid_assignment_certificate,
        storage_error_bounds
    )

    from threadpoolctl import threadpool_limits

    package_path = Path(
        bargcc.__file__
    ).resolve()

    require(
        package_path.is_relative_to(
            rebuilt.resolve()
        ),
        "Wrong BARG-CC package imported"
    )

    require(
        version("bargcc") == "0.1.9",
        "Package version mismatch"
    )

    print("[PASS] BARG-CC VERSION 0.1.9")
    print("[PASS] REBUILT WHEEL IMPORT")
    print("Package:", package_path)

    discovery = read_json(
        out / "SROIE_Discovery_Report.json"
    )

    source = Path(
        discovery["source_directory"]
    )

    gpu = source / "SROIE_4B_GPU"
    fusion = source / "SROIE_4F_Fusion"

    models = (
        source / "SROIE_5A_Clustering"
        / "Models"
    )

    cert = (
        source / "SROIE_6B_Full_Certification"
    )

    checkpoints = cert / "Checkpoints"
    quantization = cert / "Quantization"

    implementations = read_json(
        out / "SROIE_Certification_Implementations.json"
    )

    implementation = next(
        r for r in implementations
        if r["filename"]
        == "SROIE_Full_Certification.py"
    )

    original_script = (
        source / implementation["filename"]
    )

    script_hash = sha256(original_script)

    require(
        script_hash
        == implementation["sha256"].lower(),
        "Original certification script changed"
    )

    original_text = original_script.read_text(
        encoding="utf-8-sig"
    )

    require(
        original_text == implementation["source"],
        "Preserved implementation mismatch"
    )

    # Extract only the original numerical functions.
    # Do not execute the original top-level script.

    tree = ast.parse(original_text)

    wanted = {
        "quantize_rowwise",
        "exact_certificate"
    }

    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in wanted
    ]

    require(
        {node.name for node in selected}
        == wanted,
        "Original functions missing"
    )

    namespace = {
        "np": np,
        "filtered_voronoi_centroid_assignment_certificate":
            filtered_voronoi_centroid_assignment_certificate
    }

    module = ast.Module(
        body=selected,
        type_ignores=[]
    )

    exec(
        compile(
            module,
            str(original_script),
            "exec"
        ),
        namespace
    )

    quantize_rowwise = namespace[
        "quantize_rowwise"
    ]

    exact_certificate = namespace[
        "exact_certificate"
    ]

    print("[PASS] ORIGINAL CERTIFICATION FUNCTIONS")

    with (
        out / "SROIE_Numerical_SHA256.csv"
    ).open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        hashes = {
            r["path"].replace("\\", "/"):
                r["sha256"].lower()
            for r in csv.DictReader(f)
        }

    def verify_file(path):

        relative = path.relative_to(
            source
        ).as_posix()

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

    manifest = (
        source / "Audit_20261218_153452"
        / "Image_and_text_unique.csv"
    )

    require(
        sha256(manifest)
        == centroid_report["manifest_sha256"].lower(),
        "Manifest checksum mismatch"
    )

    with manifest.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        test_ids = np.asarray([
            r["DocumentID"]
            for r in csv.DictReader(f)
            if r["Split"] == "test"
        ], dtype=str)

    require(
        len(test_ids) == 344,
        "Testing partition mismatch"
    )

    print("[PASS] DOCUMENT IDENTITIES")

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

    results = []

    with threadpool_limits(limits=1):

        for rep, (folder, dim) in representations.items():

            print("\n" + "=" * 60)
            print("REPRESENTATION:", rep)
            print("=" * 60)

            feature_path = (
                folder / f"{rep}_test.npy"
            )

            feature_hash = verify_file(
                feature_path
            )

            X = np.ascontiguousarray(
                np.load(
                    feature_path,
                    allow_pickle=False
                ),
                dtype=np.float64
            )

            require(
                X.shape == (344, dim),
                "Feature shape mismatch"
            )

            for k in cluster_counts:
                for seed in seeds:
                    model_path = models / (
                        f"{rep}_k{k}_s{seed}.npz"
                    )

                    model_hash = verify_file(
                        model_path
                    )

                    with np.load(
                        model_path,
                        allow_pickle=False
                    ) as model:

                        C = np.ascontiguousarray(
                            model["centers"],
                            dtype=np.float64
                        )

                        original_labels = model[
                            "test_labels"
                        ]

                        require(
                            np.array_equal(
                                model["test_ids"],
                                test_ids
                            ),
                            "Model document order mismatch"
                        )

                    require(
                        C.shape == (k, dim),
                        "Centroid shape mismatch"
                    )

                    zero = np.zeros(
                        len(X), dtype=np.float64
                    )

                    for bits in depths:

                        t0 = time.perf_counter()

                        qpath = quantization / (
                            f"{rep}_b{bits}.npz"
                        )

                        qhash = verify_file(qpath)

                        decoded, codes, scale = (
                            quantize_rowwise(X, bits)
                        )

                        bounds = np.asarray(
                            storage_error_bounds(
                                X, decoded
                            ),
                            dtype=np.float64
                        )

                        require(
                            np.isfinite(bounds).all()
                            and np.all(bounds >= 0),
                            "Invalid displacement bounds"
                        )

                        with np.load(
                            qpath,
                            allow_pickle=False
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

                            for key, computed in [
                                ("codes", codes),
                                ("scale", scale),
                                ("bounds", bounds)
                            ]:

                                require(
                                    np.array_equal(
                                        computed, q[key]
                                    ),
                                    f"Quantization mismatch: "
                                    f"{rep}/{bits}/{key}"
                                )

                        # Recompute conventional certificate.

                        gap_flags, gaps, gap_labels = (
                            centroid_assignment_certificate(
                                X, C, bounds
                            )
                        )

                        gap_flags = np.asarray(
                            gap_flags, dtype=bool
                        )

                        gap_labels = np.asarray(
                            gap_labels
                        )

                        # Recompute exact geometric certificate.

                        exact_flags, nominal_labels = (
                            exact_certificate(
                                X, C, bounds, True
                            )
                        )

                        # Recompute decoded labels.

                        decoded_unique, decoded_labels = (
                            exact_certificate(
                                decoded, C, zero, True
                            )
                        )

                        # Original direct-exact spot selection.

                        rng = np.random.default_rng(
                            100000 * k
                            + 100 * seed
                            + bits
                        )

                        spot = np.sort(
                            rng.choice(
                                len(X),
                                size=2,
                                replace=False
                            )
                        )

                        direct_flags, direct_labels = (
                            exact_certificate(
                                X[spot],
                                C,
                                bounds[spot],
                                False
                            )
                        )

                        direct_disagreements = int(
                            np.count_nonzero(
                                (
                                    direct_flags
                                    != exact_flags[spot]
                                )
                                | (
                                    direct_labels
                                    != nominal_labels[spot]
                                )
                            )
                        )

                        preserved = (
                            nominal_labels == decoded_labels
                        )

                        strict_preserved = (
                            preserved & decoded_unique
                        )

                        false_exact = int(
                            np.count_nonzero(
                                exact_flags & ~strict_preserved
                            )
                        )

                        false_gap = int(
                            np.count_nonzero(
                                gap_flags
                                & (
                                    (gap_labels != nominal_labels)
                                    | ~strict_preserved
                                )
                            )
                        )

                        gap_only = int(
                            np.count_nonzero(
                                gap_flags & ~exact_flags
                            )
                        )

                        nominal_mismatches = int(
                            np.count_nonzero(
                                nominal_labels
                                != original_labels
                            )
                        )

                        checkpoint = checkpoints / (
                            f"{rep}_k{k}_s{seed}_b{bits}.npz"
                        )

                        checkpoint_hash = verify_file(
                            checkpoint
                        )

                        comparisons = {}

                        with np.load(
                            checkpoint,
                            allow_pickle=False
                        ) as saved:

                            require(
                                str(saved["protocol"])
                                == "SROIE_6B_FULL_V1",
                                "Checkpoint protocol mismatch"
                            )

                            for key, expected in [
                                ("script_hash", script_hash),
                                ("model_hash", model_hash),
                                ("quant_hash", qhash)
                            ]:

                                require(
                                    str(saved[key]).lower()
                                    == expected,
                                    f"Checkpoint linkage: {key}"
                                )

                            require(
                                np.array_equal(
                                    saved["ids"], test_ids
                                ),
                                "Checkpoint identity mismatch"
                            )

                            require(
                                np.array_equal(
                                    saved["spot_indices"],
                                    spot
                                ),
                                "Spot indices mismatch"
                            )

                            for key, computed in [
                                ("gap_flags", gap_flags),
                                ("exact_flags", exact_flags),
                                ("nominal_labels", nominal_labels),
                                ("decoded_labels", decoded_labels),
                                ("decoded_unique", decoded_unique)
                            ]:

                                reference = saved[key]

                                require(
                                    reference.shape
                                    == computed.shape
                                    == (344,),
                                    f"Array shape mismatch: {key}"
                                )

                                comparisons[key] = int(
                                    np.count_nonzero(
                                        computed != reference
                                    )
                                )

                            historical = json.loads(
                                str(saved["record"])
                            )

                        counts = {
                            "gap_certified":
                                int(gap_flags.sum()),
                            "exact_certified":
                                int(exact_flags.sum()),
                            "preserved":
                                int(preserved.sum()),
                            "strict_preserved":
                                int(strict_preserved.sum()),
                            "changed":
                                int((~preserved).sum()),
                            "false_exact": false_exact,
                            "false_gap": false_gap,
                            "gap_only": gap_only,
                            "nominal_mismatches":
                                nominal_mismatches,
                            "decoded_ties":
                                int((~decoded_unique).sum()),
                            "direct_spot_checks":
                                len(spot),
                            "direct_disagreements":
                                direct_disagreements
                        }

                        record_mismatches = [
                            key for key, value in counts.items()
                            if value != historical[key]
                        ]

                        total_mismatches = sum(
                            comparisons.values()
                        )

                        passed = (
                            total_mismatches == 0
                            and not record_mismatches
                            and false_exact == 0
                            and false_gap == 0
                            and gap_only == 0
                            and nominal_mismatches == 0
                            and direct_disagreements == 0
                        )

                        result = {
                            "representation": rep,
                            "dimension": dim,
                            "clusters": k,
                            "seed": seed,
                            "bits": bits,
                            "documents": 344,
                            "feature_sha256": feature_hash,
                            "model_sha256": model_hash,
                            "quantization_sha256": qhash,
                            "checkpoint_sha256": checkpoint_hash,
                            "quantization_exact_match": True,
                            "decision_values_compared": 1720,
                            "decision_value_mismatches":
                                total_mismatches,
                            "array_mismatches": comparisons,
                            "historical_record_mismatches":
                                record_mismatches,
                            **counts,
                            "elapsed_seconds":
                                time.perf_counter() - t0,
                            "status":
                                "PASS" if passed else "REVIEW"
                        }

                        results.append(result)

                        progress = out / "SROIE_Full_Replay_Progress.json"
                        temporary = progress.with_suffix(".tmp")
                        temporary.write_text(
                            json.dumps({
                                "completed_configurations": len(results),
                                "expected_configurations": 900,
                                "results": results,
                                "status": "IN_PROGRESS"
                            }, indent=2),
                            encoding="utf-8"
                        )
                        temporary.replace(progress)

                        print(
                            f"[{result['status']}] "
                            f"{len(results)}/900 | "
                            f"{rep} | bits={bits} | "
                            f"Gap={counts['gap_certified']}/344 | "
                            f"Exact={counts['exact_certified']}/344 | "
                            f"Mismatches={total_mismatches} | "
                            f"Time={result['elapsed_seconds']:.2f}s",
                            flush=True
                        )

            del X, C, decoded, codes, scale, bounds

    # Verify all imported BARG-CC modules.

    for name, module in list(sys.modules.items()):

        if name == "bargcc" or name.startswith(
            "bargcc."
        ):

            location = getattr(
                module, "__file__", None
            )

            if location:

                require(
                    Path(location).resolve()
                    .is_relative_to(rebuilt.resolve()),
                    f"Unexpected package module: {name}"
                )

    require(
        len(results) == 900,
        "Incomplete full replay"
    )


    expected_grid = {
        (rep, k, seed, bits)
        for rep in representations
        for k in cluster_counts
        for seed in seeds
        for bits in depths
    }

    actual_grid = {
        (
            r["representation"],
            r["clusters"],
            r["seed"],
            r["bits"]
        )
        for r in results
    }

    require(
        actual_grid == expected_grid
        and len(results) == 900,
        "Incomplete or duplicated experiment grid"
    )

    require(
        sum(r["documents"] for r in results) == 309600,
        "Evaluation case count mismatch"
    )

    require(
        sum(
            r["decision_values_compared"]
            for r in results
        ) == 1548000,
        "Decision value count mismatch"
    )

    require(
        sum(
            r["direct_spot_checks"]
            for r in results
        ) == 1800,
        "Exact spot check count mismatch"
    )

    print("[PASS] COMPLETE 900-CONFIGURATION GRID")

    passed_count = sum(
        r["status"] == "PASS"
        for r in results
    )

    report = {
        "package": "bargcc",
        "version": version("bargcc"),
        "timestamp_utc":
            datetime.now(timezone.utc).isoformat(),
        "numpy": np.__version__,
        "package_path": str(package_path),
        "original_script_sha256": script_hash,
        "representations": list(representations),
        "cluster_counts": cluster_counts,
        "seeds": seeds,
        "bit_depths": depths,
        "configurations": len(results),
        "configurations_passed": passed_count,
        "evaluation_cases": sum(
            r["documents"] for r in results
        ),
        "decision_arrays_compared": len(results) * 5,
        "decision_values_compared": sum(
            r["decision_values_compared"]
            for r in results
        ),
        "decision_value_mismatches": sum(
            r["decision_value_mismatches"]
            for r in results
        ),
        "gap_certified": sum(
            r["gap_certified"] for r in results
        ),
        "exact_certified": sum(
            r["exact_certified"] for r in results
        ),
        "false_exact_certificates": sum(
            r["false_exact"] for r in results
        ),
        "false_gap_certificates": sum(
            r["false_gap"] for r in results
        ),
        "gap_only_flags": sum(
            r["gap_only"] for r in results
        ),
        "nominal_label_mismatches": sum(
            r["nominal_mismatches"]
            for r in results
        ),
        "direct_exact_spot_checks": sum(
            r["direct_spot_checks"]
            for r in results
        ),
        "direct_exact_disagreements": sum(
            r["direct_disagreements"]
            for r in results
        ),
        "historical_record_mismatches": sum(
            len(r["historical_record_mismatches"])
            for r in results
        ),
        "original_functions_used": True,
        "original_frozen_features_used": True,
        "rebuilt_wheel_used": True,
        "original_evidence_modified": False,
        "full_certification_replay_verified": passed_count == 900,
        "separate_oracle_replay_verified": False,
        "independent_replication_verified": False,
        "elapsed_seconds":
            time.perf_counter() - start,
        "status":
            "PASS" if passed_count == 900
            else "REVIEW"
    }

    report_path = (
        out / "SROIE_Certification_Full_Replay_Report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    (
        out / "SROIE_Certification_Full_Replay_Results.json"
    ).write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FULL CERTIFICATION REPLAY SUMMARY")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    print("\nReport:", report_path)

    require(
        passed_count == 900,
        "Full replay requires numerical review"
    )

    print("\n[PASS] ALL 900 CERTIFICATION CONFIGURATIONS")
    print("[PASS] ALL 309600 EVALUATION CASES")
    print("[PASS] ALL 1548000 DECISION VALUES")
    print("[PASS] ZERO DECISION MISMATCHES")
    print("[PASS] ZERO CERTIFICATE CONTRADICTIONS")
    print("[PASS] ALL 1800 DIRECT EXACT SPOT CHECKS")
    print("[PASS] REBUILT WHEEL VERIFIED")
    print("[PASS] READY FOR SEPARATE NUMERICAL ORACLE REPLAY")

try:

    main()

except Exception:

    print("\nCOMPLETE PYTHON TRACEBACK")
    traceback.print_exc(file=sys.stdout)
    sys.exit(1)
