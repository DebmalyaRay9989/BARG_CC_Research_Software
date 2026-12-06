# Local reproducibility audit

Run from the repository root after `python -m pip install -e ".[dev]"`:

```
python -m pytest -q
python examples/digits_stability_audit.py
```

Local run: Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0, PyTorch 2.10.0+cpu, Linux; BLAS/OpenMP threads set to one. Exact clustering outputs can vary across numerical environments. The script loads data from the installed scikit-learn distribution; no data are redistributed here. It uses derived pixel views, artificial availability and scores, and fixed centers. Its random draws are diagnostic checks, not formal floating-point certification or independent external research adoption. The script and audit were prepared with AI assistance; human verification remains outstanding.

## 0.1.3 candidate
`digits_multiseed_v013.json` is a new executed five-seed audit; `test_results_v013.txt` records 21 passing tests. `digits_multiseed_summary_v013.txt` is the console summary. Older evidence remains historical and is not asserted to be from the new candidate. See `docs/research_audit.md` for replay.
