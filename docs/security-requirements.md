<!-- SPDX-License-Identifier: MIT -->
# Security requirements and limits

BARG-CC 0.1.9 is a local numerical library and command-line tool. It runs with the permissions of the calling process. Use a dedicated working directory and an environment with only the access needed for the job.

## What users can expect

- The core command-line operations work locally without requiring a network service or user account. Installing packages and downloading research datasets are separate operations.
- The `audit` and `fuse` commands load NPZ arrays with pickle disabled. Supply numeric arrays and the documented fields. The numerical routines check constraints such as shapes and valid bounds where required.
- The `audit` command requires a distinct, new NPZ output file and uses exclusive creation. The `fuse` command can overwrite an existing output. Use a fresh destination and keep backups.
- A certificate concerns a specified numerical decision under stated assumptions. It does not verify the identity or integrity of the data supplier, the quality of the model or the validity of the supplied error bounds.

## What users must protect

- Restrict file sizes and memory use. Compressed, malformed or oversized inputs can exhaust resources. There is no sandbox or guarantee of safe processing of arbitrary hostile files.
- Protect input files, outputs, paths and logs with operating-system permissions. The library supplies no encryption at rest, account access controls or automatic personal-data redaction.
- Treat scripts, notebooks, downloaded models and replay inputs as trusted code or data only after verifying their provenance. Review them before execution and isolate research environments. A checksum from the same untrusted source cannot establish authenticity.
- Check the [release files](https://pypi.org/project/bargcc/0.1.9/#files) and use maintained dependencies. Automated checks cover a limited set of environments and cannot establish security for every installation.

[Report security concerns privately](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/SECURITY.md) and consult the [numerical scope](scope.md) before relying on results.
