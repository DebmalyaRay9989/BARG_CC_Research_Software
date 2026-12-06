# Publish the `bargcc` package on PyPI (only after author review)

1. Verify ownership, package name availability on PyPI, authorship and licensing.
2. Run automated tests and review the wheel contents. Keep private data, credentials, pretrained checkpoints and license-incompatible source out of the distribution.
3. Set up PyPI trusted publishing or a scoped PyPI token on your own computer/account. **Never send tokens in chat.**
4. In a clean Python >=3.10 environment: `python -m pip install build twine`, then `python -m build` and `python -m twine check dist/*`.
5. Test on TestPyPI first: `python -m twine upload --repository testpypi dist/*` (if configured).
6. Publish: `python -m twine upload dist/*` (requires your explicit approval and authentication).
7. Verify index listing and installation `python -m pip install bargcc`.

Version 0.1.2 was previously published; 0.1.3 is an unreleased candidate. Confirm version availability and review the candidate before any upload.
