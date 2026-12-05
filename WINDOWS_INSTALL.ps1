# Run from the extracted package directory in PowerShell.
# Example: conda activate barg_cc
$ErrorActionPreference = "Stop"
python --version
python -m pip install .
python -c "import bargcc; print('BARG-CC version', bargcc.__version__)"
python -m bargcc.cli certify --rho 0.1 --views 3
python .\examples\quickstart.py
Write-Host 'BARG-CC local pip installation and smoke test complete.'
