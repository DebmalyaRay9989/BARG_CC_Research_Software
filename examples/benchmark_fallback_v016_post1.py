# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT
"""Controlled exact-fallback workload. Not a full-package or external-library test."""
import argparse, hashlib, importlib, importlib.metadata, json, platform, statistics, sys, time, tracemalloc, gc
from pathlib import Path
import numpy as np
EXPECTED = {'exact':'7f2716c9f850e5b0baa4e1cc3a807b81ea5765a1', 'exact_integer':'e3ee10bbd0ec5b6d441e4dc4e73e8160aa342999', 'hybrid':'1c697a9ab5d68417c6b3281d51841b24881270e5'}
def blob(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--snapshot',action='store_true',help='Use three bundled source files verified against v0.1.6.post1, not installed package'); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    if a.snapshot: sys.path.insert(0,str(Path(__file__).parent/'verified_modules'))
    else:
        if importlib.metadata.version('bargcc')!='0.1.6.post1': raise RuntimeError('Install bargcc==0.1.6.post1')
    mods={k:importlib.import_module('bargcc.'+k) for k in EXPECTED}
    raw={k:Path(v.__file__).read_bytes() for k,v in mods.items()}
    raw_hashes={k:blob(b) for k,b in raw.items()}
    hashes={k:blob(b.replace(b'\r\n',b'\n')) for k,b in raw.items()}
    # Verify the Git blob after line-ending normalization, accepting only LF
    # or uniform CRLF. No other source differences are accepted.
    endings={}
    for k,b in raw.items():
        lf=b.replace(b'\r\n',b'\n')
        endings[k]='LF' if b==lf else 'CRLF' if b==lf.replace(b'\n',b'\r\n') else 'mixed/other'
        if hashes[k]!=EXPECTED[k] or endings[k]=='mixed/other' or (a.snapshot and raw_hashes[k]!=EXPECTED[k]):
            raise RuntimeError(f'Unexpected module content: {k}, raw={raw_hashes[k]}, LF={hashes[k]}, endings={endings[k]}')
    print(f'PASS: all three module hashes verified after line-ending normalization: {endings}',flush=True)
    rat=mods['exact'].exact_centroid_assignment_certificate; integer=mods['exact_integer'].exact_integer_centroid_assignment_certificate; hybrid=mods['hybrid'].hybrid_centroid_assignment_certificate
    funcs={'rational':rat,'integer':integer,'hybrid':hybrid,'hybrid_filter_off':lambda x,c,e: hybrid(x,c,e,use_filter=False)}
    rng=np.random.default_rng(20261210); rows=[]
    for d in (1,24,64):
        n=256; c=np.zeros((2,d)); c[:,0]=[-1,1]
        for fraction in (0,.25,.5,.75,1):
            x=np.zeros((n,d)); x[:,0]=rng.choice([-.75,.75],size=n); e=np.zeros(n); k=int(n*fraction)
            # Tie and one-ULP offsets from zero all require fallback; exact sign still matters.
            x[:k,0]=np.resize([0.,np.nextafter(0.,1.),np.nextafter(0.,-1.)],k)
            idx=rng.permutation(n); x=x[idx]; e=e[idx]
            expected=rat(x,c,e); expected_labels=(x[:,0]>0).astype(int); expected_ok=x[:,0]!=0
            np.testing.assert_array_equal(expected[0],expected_ok); np.testing.assert_array_equal(expected[1],expected_labels)
            h=hybrid(x,c,e,return_diagnostics=True); assert h[2]['exact_rows']==k,(d,fraction,h[2])
            times={key:[] for key in funcs}; peaks={key:[] for key in funcs}
            for rep in range(5):
                keys=list(funcs); keys=keys[rep%4:]+keys[:rep%4]
                for key in keys:
                    fn=funcs[key]; start=time.perf_counter_ns(); out=fn(x,c,e); times[key].append((time.perf_counter_ns()-start)/1e6)
                    for i in (0,1): np.testing.assert_array_equal(out[i],expected[i])
            for key,fn in funcs.items():
                for _ in range(3):
                    gc.collect(); tracemalloc.start()
                    try: out=fn(x,c,e); _,peak=tracemalloc.get_traced_memory()
                    finally: tracemalloc.stop()
                    peaks[key].append(peak/2**20)
                    for i in (0,1): np.testing.assert_array_equal(out[i],expected[i])
            rows.append(dict(n=n,d=d,requested_fallback_fraction=fraction,**h[2],certified=int(expected[0].sum()),raw_ms=times,median_ms={k:statistics.median(v) for k,v in times.items()},raw_peak_traced_mib=peaks,median_peak_traced_mib={k:statistics.median(v) for k,v in peaks.items()},decision_and_label_agreement=True))
    # Exact strict threshold: c=(0,4), x=1, gap=2 and radius=1.
    x=np.ones((3,1)); c=np.array([[0.],[4.]]); e=np.array([np.nextafter(1.,0.),1.,np.nextafter(1.,2.)]); ref=rat(x,c,e)
    np.testing.assert_array_equal(ref[0],[True,False,False]); np.testing.assert_array_equal(ref[1],[0,0,0])
    for fn in funcs.values():
        out=fn(x,c,e)
        for i in (0,1): np.testing.assert_array_equal(out[i],ref[i])
    report=dict(mode='three tag-matched source modules' if a.snapshot else 'installed pinned distribution',tag='v0.1.6.post1',module_git_blob_sha1=hashes,module_raw_git_blob_sha1=raw_hashes,module_raw_sha256={k:hashlib.sha256(b).hexdigest() for k,b in raw.items()},module_line_endings=endings,python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),processor=platform.processor(),seed=20261210,timing_repeats=5,memory_repeats=3,memory_metric='Python tracemalloc, not RSS',scope='Artificial two-centroid workload; timing specific to this host; near-zero and exact-tie rows stress dyadic exponent range; not a general speedup claim.',threshold_checks=3,results=rows)
    with a.output.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2)
    print(f'PASS: {len(rows)} configurations, {sum(r["n"] for r in rows)} rows, plus 3 strict-threshold cases; all decisions and labels agree')
if __name__=='__main__': main()
