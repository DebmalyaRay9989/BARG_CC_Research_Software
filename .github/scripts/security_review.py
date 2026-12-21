# SPDX-License-Identifier: MIT
"""Read-only CI checks. Run from the repository root using Python 3.12."""

import json
import os
import re
import subprocess  # nosec B404 # fixed executables and argument lists below
import sys
import tempfile
import tomllib
from collections import Counter
from pathlib import Path

PYTHON = [sys.executable, "-I", "-m"]


def git(*args):
    # Only Git plumbing commands with fixed options and validated object IDs.
    return subprocess.check_output(["git", *args])  # nosec B603, B607


def scan(rev):
    if not re.fullmatch(r"HEAD|[0-9a-f]{40}", rev):
        raise ValueError("Expected a Git commit")
    findings = Counter()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        files = []
        for item in git("ls-tree", "-rz", rev).split(b"\0"):
            if not item:
                continue
            meta, name = item.split(b"\t", 1)
            if not name.endswith(b".py"):
                continue
            mode, _, oid = meta.split()
            if mode not in (b"100644", b"100755"):
                raise ValueError("Non-regular Python file")
            path = Path(os.fsdecode(name))
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unexpected path")
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git("cat-file", "blob", oid.decode()))
            files.append("./" + path.as_posix())
        if not files:
            raise ValueError("No tracked Python files")

        # Bandit's default .git exclusion also matches .github scripts.
        for tool, flags in [
            (
                "ruff",
                [
                    "check",
                    "--isolated",
                    "--no-cache",
                    "--target-version",
                    "py310",
                    "--select",
                    "E,F,W,B",
                    "--output-format",
                    "json",
                ],
            ),
            ("bandit", ["-q", "-x", ".git/", "-f", "json"]),
        ]:
            proc = subprocess.run(  # nosec B603 # fixed modules and options
                [*PYTHON, tool, *flags, "--", *files],
                cwd=root,
                capture_output=True,
                timeout=300,
            )
            if proc.returncode not in (0, 1):
                raise RuntimeError(f"{tool} failed with status {proc.returncode}")
            data = json.loads(proc.stdout)
            if tool == "bandit":
                if data["errors"] or data["metrics"]["_totals"]["loc"] < 1:
                    raise RuntimeError("Bandit reported scan errors or no code")
                scanned = {Path(k) for k in data["metrics"] if k != "_totals"}
                if scanned != {Path(f) for f in files}:
                    raise RuntimeError("Bandit did not cover all tracked Python files")
                data = data["results"]
            if bool(data) != bool(proc.returncode):
                raise RuntimeError(f"Inconsistent {tool} result")
            for row in data:
                path = Path(row["filename"])
                if path.is_absolute():
                    path = path.relative_to(root)
                if "./" + path.as_posix() not in files:
                    raise ValueError("Unexpected scanner path")
                if tool == "bandit":
                    rule, severity = row["test_id"], row["issue_severity"]
                    number = row["line_number"]
                else:
                    rule, severity = row.get("code") or "syntax", "lint"
                    number = row["location"]["row"]
                lines = (root / path).read_bytes().splitlines()
                line = lines[number - 1].strip() if 0 < number <= len(lines) else b""
                findings[tool, rule, severity, path.as_posix(), line] += 1
        print(f"Scanned {len(files)} files at {rev}")
    return findings


def report(label, findings):
    counts = Counter()
    for (tool, rule, severity, _, _), count in findings.items():
        counts[tool, rule, severity] += count
    print(label, sum(counts.values()))
    for key, count in sorted(counts.items()):
        print(*key, count)


def static():
    current = scan("HEAD")
    report("Current findings", current)
    base = os.environ.get("BASE_REV", "")
    failed = False
    if base and base != "0" * 40:
        added = current - scan(base)
        report("Added findings", added)
        failed = bool(added)
    for tool, rule, severity, path, _ in current:
        if path.startswith("src/bargcc/") and (
            severity in ("MEDIUM", "HIGH")
            or (
                tool == "ruff" and rule.startswith(("E9", "F63", "F7", "F82", "syntax"))
            )
        ):
            failed = True
    if failed:
        raise SystemExit("Review new findings or package errors locally")


def dependencies():
    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    project = config["project"]
    specs = [
        *project["dependencies"],
        *config["build-system"]["requires"],
        *project["optional-dependencies"]["dev"],
    ]
    allowed = r"[A-Za-z0-9][A-Za-z0-9._-]*(?:>=\d+(?:\.\d+)*)?"
    if not specs or any(not re.fullmatch(allowed, s) for s in specs):
        raise ValueError("Review dependency format before resolving")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result = root / "resolution.json"
        subprocess.run(  # nosec B603 # validated wheel requirements
            [
                *PYTHON,
                "pip",
                "install",
                "--dry-run",
                "--ignore-installed",
                "--only-binary=:all:",
                "--report",
                str(result),
                *specs,
            ],
            cwd=root,
            check=True,
            timeout=360,
        )
        packages = [x["metadata"] for x in json.loads(result.read_bytes())["install"]]
        if not packages:
            raise RuntimeError("Empty dependency resolution")
        requirements = root / "resolved.txt"
        requirements.write_text(
            "".join(f"{p['name']}=={p['version']}\n" for p in packages),
            encoding="utf-8",
        )
        subprocess.run(  # nosec B603 # fixed audit arguments
            [
                *PYTHON,
                "pip_audit",
                "--strict",
                "--no-deps",
                "--disable-pip",
                "-r",
                str(requirements),
            ],
            cwd=root,
            check=True,
            timeout=300,
        )


if __name__ == "__main__":
    {"static": static, "dependencies": dependencies}[sys.argv[1]]()
