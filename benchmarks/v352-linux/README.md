# BARG-CC V3.5.2: independent GitHub-hosted Linux execution

Extract at the root of a clean Git checkout. Commit the workflow and this
folder to branch `mloss-v352-linux-benchmark` and push it. That push triggers
an Ubuntu 24.04 job. The workflow uses a fresh Python 3.11 virtual environment
and the published BARG-CC release. The core numerical package versions are
copied from the Windows log; Linux wheel availability has not been tested.
The original runner records exact installed versions and dataset fingerprints.

The unchanged runner verifies sources, runs synthetic smoke/resume tests,
executes the 210 real evaluations, validates and archives them. Analysis runs
only after validation. Download the nested results ZIP from the Results
artifact and the analysis files from the Analysis artifact. Diagnostic logs
are uploaded on failure where possible. No Windows checkpoints, dataset
cache, or pickled models are uploaded. This is a fresh independent run;
there is no cross-job checkpoint persistence. A failed job can be rerun from
scratch. The 300-minute timeout is a resource limit, not an estimated duration.
No scientific results are included or fabricated. Internal validation is not
independent reproduction. Review logs before interpreting any output.
Public repository artifacts/logs can be visible to readers of the repository.
