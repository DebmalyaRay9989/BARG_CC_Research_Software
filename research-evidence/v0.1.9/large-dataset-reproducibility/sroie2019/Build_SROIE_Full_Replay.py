# SPDX-License-Identifier: MIT
import ast
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

root = Path.cwd()
out = root / "SROIE_Replay_Audit"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

print("=" * 65)
print("BARG-CC FULL CERTIFICATION REPLAY BUILDER")
print("=" * 65)

pilot = out / "SROIE_Certification_Pilot.py"

report = json.loads(
    (
        out / "SROIE_Certification_Pilot_Report.json"
    ).read_text(encoding="utf-8-sig")
)

require(
    report["status"] == "PASS"
    and report["version"] == "0.1.9"
    and report["configurations_passed"] == 15
    and report["evaluation_cases"] == 5160
    and report["decision_value_mismatches"] == 0
    and report["direct_exact_disagreements"] == 0,
    "Pilot validation incomplete"
)

print("[PASS] ORIGINAL PILOT VALIDATION")

pilot_hash = sha256(pilot)

text = pilot.read_text(encoding="utf-8-sig")

ast.parse(text)

def replace_once(old, new):

    global text

    require(
        text.count(old) == 1,
        f"Unexpected source structure: {old[:120]}"
    )

    text = text.replace(old, new, 1)

replace_once(
    "    k = 20\n    seed = 11",
    "    cluster_counts = [5, 10, 20, 50]\n"
    "    seeds = [11, 23, 37, 47, 59]"
)

replace_once(
    "    depths = [4, 8, 12]",
    "    depths = list(range(4, 13))"
)

start_marker = "            model_path = models / ("

end_marker = (
    "            del X, C, decoded, codes, scale, bounds"
)

require(
    text.count(start_marker) == 1
    and text.count(end_marker) == 1,
    "Model loop structure not identified"
)

begin = text.index(start_marker)
end = text.index(end_marker, begin)

block = text[begin:end]

expanded = (
    "            for k in cluster_counts:\n"
    "                for seed in seeds:\n"
    + "".join(
        "        " + line if line.strip() else line
        for line in block.splitlines(keepends=True)
    )
)

text = text[:begin] + expanded + text[end:]

print("[PASS] EXPANDED MODEL AND SEED LOOPS")

changes = [
    (
        "{len(results)}/15 | ",
        "{len(results)}/900 | "
    ),
    (
        "len(results) == 15,",
        "len(results) == 900,"
    ),
    (
        "passed_count == 15\n",
        "passed_count == 900\n"
    ),
    (
        "passed_count == 15,",
        "passed_count == 900,"
    ),
    (
        '        "clusters": k,\n'
        '        "seed": seed,\n'
        '        "bit_depths": depths,',
        '        "cluster_counts": cluster_counts,\n'
        '        "seeds": seeds,\n'
        '        "bit_depths": depths,'
    ),
    (
        '"full_certification_replay_verified": False,',
        '"full_certification_replay_verified": '
        'passed_count == 900,'
    ),
    (
        "SROIE_Certification_Pilot_Report.json",
        "SROIE_Certification_Full_Replay_Report.json"
    ),
    (
        "SROIE_Certification_Pilot_Results.json",
        "SROIE_Certification_Full_Replay_Results.json"
    ),
    (
        "BARG-CC SROIE CERTIFICATION PILOT",
        "BARG-CC SROIE FULL CERTIFICATION REPLAY"
    ),
    (
        "CERTIFICATION PILOT SUMMARY",
        "FULL CERTIFICATION REPLAY SUMMARY"
    ),
    (
        "Incomplete pilot",
        "Incomplete full replay"
    ),
    (
        "Pilot requires numerical review",
        "Full replay requires numerical review"
    ),
    (
        "ALL 15 PILOT CONFIGURATIONS",
        "ALL 900 CERTIFICATION CONFIGURATIONS"
    ),
    (
        "ALL 5160 EVALUATION CASES",
        "ALL 309600 EVALUATION CASES"
    ),
    (
        "ALL 25800 DECISION VALUES",
        "ALL 1548000 DECISION VALUES"
    ),
    (
        "ALL 30 DIRECT EXACT SPOT CHECKS",
        "ALL 1800 DIRECT EXACT SPOT CHECKS"
    ),
    (
        "READY FOR FULL CERTIFICATION REPLAY",
        "READY FOR SEPARATE NUMERICAL ORACLE REPLAY"
    )
]

for old, new in changes:
    replace_once(old, new)

print("[PASS] FULL REPLAY REPORTING CONFIGURATION")

# Save progressive execution results.

matching = [
    line for line in text.splitlines()
    if line.strip() == "results.append(result)"
]

require(
    len(matching) == 1,
    "Result checkpoint location missing"
)

marker = matching[0]

indent = marker[:len(marker) - len(marker.lstrip())]

progress_lines = [
    "",
    'progress = out / "SROIE_Full_Replay_Progress.json"',
    'temporary = progress.with_suffix(".tmp")',
    "temporary.write_text(",
    "    json.dumps({",
    '        "completed_configurations": len(results),',
    '        "expected_configurations": 900,',
    '        "results": results,',
    '        "status": "IN_PROGRESS"',
    "    }, indent=2),",
    '    encoding="utf-8"',
    ")",
    "temporary.replace(progress)"
]

insertion = "\n".join(
    indent + line if line else ""
    for line in progress_lines
)

replace_once(
    marker,
    marker + "\n" + insertion
)

print("[PASS] PROGRESS CHECKPOINTING ENABLED")

# Verify the complete experiment grid before
# producing the final scientific report.

marker = "    passed_count = sum(\n"

extra = '''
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

'''

replace_once(marker, extra + marker)

# Validate syntax without executing the experiment.

ast.parse(text)

compile(
    text,
    "SROIE_Certification_Full_Replay.py",
    "exec"
)

full = out / "SROIE_Certification_Full_Replay.py"

full.write_text(text, encoding="utf-8")

require(
    sha256(pilot) == pilot_hash,
    "Original pilot was modified"
)

build_report = {
    "package": "bargcc",
    "version": "0.1.9",
    "timestamp_utc":
        datetime.now(timezone.utc).isoformat(),
    "pilot_script_sha256": pilot_hash,
    "full_script_sha256": sha256(full),
    "pilot_validation_verified": True,
    "representations": 5,
    "cluster_counts": [5, 10, 20, 50],
    "seeds": [11, 23, 37, 47, 59],
    "bit_depths": list(range(4, 13)),
    "planned_configurations": 900,
    "planned_evaluation_cases": 309600,
    "planned_decision_values": 1548000,
    "planned_direct_spot_checks": 1800,
    "syntax_validation": "PASS",
    "progress_checkpointing_enabled": True,
    "automatic_resume_enabled": False,
    "pilot_script_modified": False,
    "full_replay_completed": False,
    "status": "PASS"
}

(
    out / "SROIE_Full_Replay_Build_Report.json"
).write_text(
    json.dumps(build_report, indent=4),
    encoding="utf-8"
)

print(json.dumps(build_report, indent=4))

print("\n[PASS] ORIGINAL PILOT PRESERVED")
print("[PASS] PYTHON SYNTAX VALIDATION")
print("[PASS] FULL REPLAY SCRIPT GENERATED")
print("[PASS] BUILD REPORT GENERATED")

print("\nGenerated script:", full)
