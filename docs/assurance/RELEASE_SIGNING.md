# Release signing policy

Future releases should use cryptographically signed
distribution artifacts and authorized signed Git tags.

Recommended mechanisms:

- SSH signatures for Git version tags.
- Sigstore identity-based signatures for distribution files.
- Documented verification of the expected signing identity.
- Preservation of artifact hashes and verification bundles.

The signing identity must be authorized by the maintainer.

Historical version tags must not be rewritten.

Existing PyPI version 0.1.9 artifacts must not be replaced.

A signing experiment is not a published signed release.

Actual signing and verification evidence is required before
claiming compliance with release-signing requirements.
