# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import os
import sys
import json
import hashlib
import zipfile
import tarfile
import shutil
import subprocess
import xml.etree.ElementTree as ET

from pathlib import Path
from importlib.metadata import distribution

root = Path.cwd()

manifest = json.loads(
    (root / "RELEASE_SOURCE_V018.json").read_text()
)

expected = manifest["package_hashes"]

evidence = root / "release_ci_evidence"
evidence.mkdir(exist_ok=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(*args, **kwargs):
    subprocess.run(
        [sys.executable, *args],
        check=True,
        **kwargs
    )


def package_hashes(contents):

    roots = [
        n[:-len("__init__.py")]
        for n in contents
        if n == "bargcc/__init__.py"
        or n.endswith("/bargcc/__init__.py")
    ]

    assert len(roots) == 1, roots

    prefix = roots[0]

    return {
        n[len(prefix):]: sha(data)
        for n, data in contents.items()
        if n.startswith(prefix)
    }


# Build distributions

run("-m", "pip", "install", "build", "twine")

run("-m", "build")

wheel, = (root / "dist").glob("*.whl")
sdist, = (root / "dist").glob("*.tar.gz")

run(
    "-m", "twine", "check", "--strict",
    str(wheel), str(sdist)
)

# Verify actual wheel

with zipfile.ZipFile(wheel) as z:

    files = {
        n: z.read(n)
        for n in z.namelist()
        if not n.endswith("/")
    }

    assert package_hashes(files) == expected

# Verify actual source distribution

with tarfile.open(sdist, "r:gz") as t:

    files = {
        m.name: t.extractfile(m).read()
        for m in t.getmembers()
        if m.isfile()
    }

    assert package_hashes(files) == expected

print("PASS: Both distributions contain exact package source")

# Install actual built wheel

run(
    "-m", "pip", "install",
    "bargcc[dev,torch] @ " + wheel.as_uri(),
    "faiss-cpu", "pytest"
)

run("-m", "pip", "check")

import bargcc
import torch
import faiss

package = Path(bargcc.__file__).resolve().parent

assert package.is_relative_to(Path(sys.prefix).resolve())
assert bargcc.__version__ == "0.1.8"

actual = {
    p.relative_to(package).as_posix(): sha(p.read_bytes())
    for p in package.rglob("*")
    if p.is_file()
    and "__pycache__" not in p.parts
    and p.suffix not in (".pyc", ".pyo")
}

assert actual == expected

provenance = json.loads(
    distribution("bargcc").read_text("direct_url.json")
)

assert (
    provenance["archive_info"]["hashes"]["sha256"]
    == sha(wheel.read_bytes())
)

print("PASS: Installed wheel provenance and all 18 files")

# Test outside the package source tree

workspace = (
    Path(os.environ["RUNNER_TEMP"]) / "bargcc-v018-tests"
)

shutil.copytree(
    root,
    workspace,
    ignore=shutil.ignore_patterns(
        ".git", ".github", "src", "dist", "build",
        "__pycache__", ".pytest_cache", "*.egg-info",
        "release_ci_evidence"
    )
)

assert not (workspace / "src").exists()

junit = evidence / "regression.xml"

run(
    "-m", "pytest", "tests", "-ra",
    "--import-mode=importlib",
    "--junitxml=" + str(junit),
    cwd=workspace
)

cases = list(ET.parse(junit).iter("testcase"))

assert len(cases) == 485

assert all(
    c.find("failure") is None
    and c.find("error") is None
    and c.find("skipped") is None
    for c in cases
)

cli = shutil.which("bargcc")
assert cli

subprocess.run(
    [cli, "--help"],
    cwd=workspace,
    check=True
)

# Verify package integrity after execution

after = {
    p.relative_to(package).as_posix(): sha(p.read_bytes())
    for p in package.rglob("*")
    if p.is_file()
    and "__pycache__" not in p.parts
    and p.suffix not in (".pyc", ".pyo")
}

assert after == expected

report = {
    "version": "0.1.8",
    "github_commit": os.environ.get("GITHUB_SHA"),
    "reviewed_commit": manifest["reviewed_commit"],
    "python": sys.version,
    "platform": sys.platform,
    "package_files": len(actual),
    "tests_passed": len(cases),
    "tests_failed": 0,
    "tests_skipped": 0,
    "torch": torch.__version__,
    "faiss": faiss.__version__,
    "wheel_sha256": sha(wheel.read_bytes()),
    "sdist_sha256": sha(sdist.read_bytes()),
    "independent_adoption_verified": False,
    "status": "PASS"
}

(evidence / "validation.json").write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8"
)

with (evidence / "requirements.txt").open(
    "w", encoding="utf-8"
) as f:
    run("-m", "pip", "freeze", stdout=f)

print(json.dumps(report, indent=2))

print("PASS: All 485 scientific regression tests")
