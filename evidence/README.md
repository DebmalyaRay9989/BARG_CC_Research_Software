# Local reproducibility audit

Run from the repository root after `python -m pip install -e ".[dev]"`:

```
python -m pytest -q
python examples/digits_stability_audit.py
```

Local run: Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0, PyTorch 2.10.0+cpu, Linux; BLAS/OpenMP threads set to one. Exact clustering outputs can vary across numerical environments. The script loads data from the installed scikit-learn distribution; no data are redistributed here. It uses derived pixel views, artificial availability and scores, and fixed centers. Its random draws are diagnostic checks, not formal floating-point certification or independent external research adoption. The script and audit were prepared with AI assistance; human verification remains outstanding.
