# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Run from BARG-CC repository root. No install, git commit, push or release."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import subprocess
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

SEEDS = (11, 23, 42, 47, 59)
RADII = (0, .05, .10, .20)
MODULES = ('core.py', 'exact.py', 'exact_integer.py', 'hybrid.py', 'conservative_bounds.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_report(root, kind):
    report_path = root / 'evidence' / f'integrated_{kind}_v015.json'
    driver = root / 'examples' / f'audit_integrated_{kind}_v015.py'
    if not report_path.is_file():
        return {'status': 'MISSING', 'file': str(report_path.relative_to(root))}
    errors = []
    try:
        data = json.loads(report_path.read_text(encoding='utf-8-sig'))
        runs = data['runs']
        if kind == 'mfeat':
            expected = set(itertools.product(SEEDS, RADII))
            keys = [(r['seed'], r['radius']) for r in runs]
            rows = 400
        else:
            expected = set(itertools.product(SEEDS, (0, .2, .4), RADII))
            keys = [(r['seed'], r['missing_rate'], r['radius']) for r in runs]
            rows = 2332
        if len(keys) != len(expected) or set(keys) != expected:
            errors.append('Missing, repeated or unexpected configurations')
        if any(r['rows'] != rows or r['rational_subset_rows'] != 8 for r in runs):
            errors.append('Unexpected held-out or rational subset counts')
        totals = {}
        for key in ('hybrid_vs_integer', 'integer_vs_rational_subset', 'float_vs_integer'):
            values = [v for r in runs for v in r[key].values()]
            if any(type(v) is not int or v < 0 for v in values) or any(not r[key] for r in runs):
                errors.append(f'Invalid comparison counters: {key}')
            totals[key] = sum(values)
        if totals['hybrid_vs_integer'] or totals['integer_vs_rational_subset']:
            errors.append('Exact-path disagreement detected')
        hashes = data['source_sha256']
        if not set(MODULES) <= set(hashes):
            errors.append('Missing core module hashes')
        base = (root / 'src/bargcc').resolve()
        for name, digest in hashes.items():
            p = (base / name).resolve()
            if base not in p.parents or not p.is_file() or sha(p) != digest:
                errors.append(f'Source hash mismatch: {name}')
        if not driver.is_file() or sha(driver) != data['script_sha256']:
            errors.append('Driver missing or hash mismatch')
        return {'status': 'FAIL' if errors else 'PASS', 'errors': errors,
                'configurations': len(runs), 'decisions': sum(r['rows'] for r in runs),
                'comparisons': totals,
                'exact_fallback_rows': sum(r['hybrid_diagnostics']['exact_rows'] for r in runs)}
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        return {'status': 'FAIL', 'errors': [f'Malformed or unreadable report: {exc}']}


def run(cmd, root, log):
    with log.open('w', encoding='utf-8') as f:
        try:
            proc = subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            for line in proc.stdout:
                print(line, end='', flush=True)
                f.write(line)
            return proc.wait()
        except OSError as exc:
            f.write(str(exc))
            return 127


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New ZIP output path; existing archives are never overwritten.')
    a = parser.parse_args()
    root = Path.cwd().resolve()
    if not (root/'pyproject.toml').is_file() or not (root/'src/bargcc/core.py').is_file():
        raise SystemExit('Run from the BARG-CC repository root.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = (a.output or root.parent / f'BARG_CC_V015_Validation_{stamp}.zip').resolve()
    if output.exists() or not output.parent.is_dir():
        raise SystemExit('Output already exists or parent directory does not exist.')
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        spec = importlib.util.find_spec('bargcc')
        origin = Path(spec.origin).resolve() if spec and spec.origin else None
        expected = (root/'src/bargcc/__init__.py').resolve()
        local_import = origin == expected
        missing = [n for n in MODULES if not (root/'src/bargcc'/n).is_file()]
        report = {'utc':stamp, 'python':sys.version, 'local_import':local_import,
                  'missing_modules':missing, 'expected_tests':228, 'commands':{}}
        if local_import and not missing:
            report['commands']['pytest'] = run([sys.executable,'-m','pytest','-q','--cov=bargcc','--cov-branch','--cov-report=term-missing',f'--cov-report=json:{work / "coverage.json"}',f'--junitxml={work / "pytest.xml"}'],root,work/'pytest.txt')
            report['commands']['pip_check'] = run([sys.executable,'-m','pip','check'],root,work/'pip_check.txt')
        else:
            print('Tests skipped: missing modules or package not imported from the local source.')
        for key, args in [('git_status',['git','status','--short']),('git_head',['git','rev-parse','HEAD']),('git_diff_check',['git','diff','--check'])]:
            report['commands'][key] = run(args,root,work/f'{key}.txt')
        report['pytest_counts'] = None
        if (work/'pytest.xml').is_file():
            try:
                suites = ET.parse(work/'pytest.xml').getroot()
                suites = [suites] if suites.tag == 'testsuite' else suites.findall('testsuite')
                counts = {k:sum(int(s.get(k, '0')) for s in suites) for k in ('tests','failures','errors','skipped')}
                counts['passed'] = counts['tests'] - counts['failures'] - counts['errors'] - counts['skipped']
                report['pytest_counts'] = counts
            except (ET.ParseError, ValueError):
                pass
        counts = report['pytest_counts'] or {}
        test_count_ok = counts.get('passed', 0) >= 228 and not any(counts.get(k, 1) for k in ('failures','errors','skipped'))
        report['expected_test_count_met'] = test_count_ok
        report['experiments'] = {k:inspect_report(root,k) for k in ('mfeat','funsd')}
        report['source_sha256'] = {p.relative_to(root).as_posix():sha(p) for p in sorted((root/'src/bargcc').rglob('*.py'))}
        report['status'] = 'CHECKS_PASSED_REVIEW_REQUIRED' if local_import and not missing and test_count_ok and all(v==0 for v in report['commands'].values()) and all(r['status']=='PASS' for r in report['experiments'].values()) else 'INCOMPLETE_OR_FAILED'
        report['scope'] = 'Checks selected reports and current source identity; does not prove the analytical bound, dataset identity, human verification, or JOSS eligibility.'
        (work/'validation_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(work.iterdir()):
                z.write(p,'validation/'+p.name)
            for name in ('integrated_mfeat_v015.json','integrated_funsd_v015.json','integrated_digits_v015.json'):
                p=root/'evidence'/name
                if p.is_file(): z.write(p,'evidence/'+name)
        print(json.dumps(report,indent=2))
        print('Review archive before sharing:',output)
        return 0 if report['status']=='CHECKS_PASSED_REVIEW_REQUIRED' else 1

if __name__=='__main__':
    raise SystemExit(main())
