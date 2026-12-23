# Reproducible build procedure

Use an authenticated source commit and two isolated
environments with matching Python and build-tool versions.

Set SOURCE_DATE_EPOCH to the authenticated commit time.

Build wheels and source distributions using the standard
Python build frontend.

Compare SHA256 digests and package member inventories.

The tools/reproducible_sdist.py utility can normalize
timestamps and archive ordering in local experimental
source distributions while checking file contents and modes.

Example:

    python tools/reproducible_sdist.py input.tar.gz output.tar.gz --epoch COMMIT_TIMESTAMP

Do not normalize or overwrite an already published artifact.

Historical experiments produced byte-identical wheels and
byte-identical normalized source distributions.

The standard setuptools backend did not independently
produce byte-identical source distributions.

External independent reproduction remains unverified.
