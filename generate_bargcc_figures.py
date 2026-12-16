# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Generate BARG-CC documentation figures from archived evidence, not new experiments.
Run from repository root: python generate_bargcc_figures.py
"""
from pathlib import Path
import json
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd()
E = ROOT / 'evidence'
M = E / 'mloss_v016_post1'
D = ROOT / 'docs'
OUT = D / 'assets' / 'benchmarks'

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def finish(fig, ax, name):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', alpha=.20, linewidth=.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ('svg','png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def insert_figure_section(path, key, body):
    s = path.read_text(encoding='utf-8-sig')
    # Repair escaped headings, bullets and Markdown links introduced by copy/paste.
    s = re.sub(r'^\\(?=[#\-])', '', s, flags=re.M)
    s = s.replace(r'\[','[').replace(r'\_', '_')
    # Blank lines between adjacent table rows prevent Markdown table rendering.
    s = re.sub(r'(?m)(^\|[^\n]*\|)[ \t]*\n(?:[ \t]*\n)+(?=\|)', r'\1\n', s)
    s = re.sub(r'\n{3,}', '\n\n', s).rstrip()
    start = f'<!-- bargcc-figures:{key}:start -->'
    end = f'<!-- bargcc-figures:{key}:end -->'
    section = f'{start}\n\n{body.strip()}\n\n{end}'
    if start in s:
        s = re.sub(re.escape(start)+r'.*?'+re.escape(end), lambda _:section, s, flags=re.S)
    else:
        s += '\n\n'+section
    path.write_text(s+'\n', encoding='utf-8')


def main():
    coverage = load(E/'statistical_summary_v3.json')
    exact = load(M/'exact_integer_benchmark.json')['results']
    hybrid = load(M/'hybrid_benchmark.json')['results']
    memory = load(M/'memory_benchmark.json')['results']
    gating = load(M/'gating_sensitivity_benchmark.json')['summary']
    pages = [D/'v3_benchmark_notes.md',D/'performance.md',D/'robustness.md']
    for p in pages:
        if not p.is_file(): raise FileNotFoundError(p)
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.labelsize':10,'legend.fontsize':9,'svg.fonttype':'none','figure.figsize':(6.6,3.8)})
    fig,ax=plt.subplots()
    for ds, marker, line in [('Digits','o','-'),('MFEAT','s','--')]:
        rows=sorted(coverage[ds]['coverage'],key=lambda x:x['radius'])
        ax.errorbar([x['radius'] for x in rows],[100*x['mean'] for x in rows],yerr=[100*x['sd'] for x in rows],label=ds,marker=marker,linestyle=line,capsize=3)
    ax.set(xlabel='Perturbation radius',ylabel='Certified rows (%)',ylim=(0,105));ax.set_xticks([0,.05,.10,.20]);ax.legend(frameon=False)
    finish(fig,ax,'certification_coverage')
    exact=sorted(exact,key=lambda r:r['n']);hybrid=sorted(hybrid,key=lambda r:r['samples'])
    assert [(r['n'],r['d'],r['k']) for r in exact]==[(r['samples'],r['dimensions'],r['centroids']) for r in hybrid], 'Workload configurations differ'
    labels=[f"{r['n']:,} × {r['d']}" for r in exact];x=np.arange(len(labels));w=.34
    fig,ax=plt.subplots();ax.bar(x-w/2,[r['speedup'] for r in exact],w,label='Integer over rational');ax.bar(x+w/2,[r['speedup'] for r in hybrid],w,label='Hybrid over integer',hatch='//');ax.set_xticks(x,labels);ax.set(xlabel='Rows × dimensions',ylabel='Speedup (×)');ax.legend(frameon=False);finish(fig,ax,'certification_speedup')
    fig,ax=plt.subplots();w=.24
    for i,method in enumerate(('rational','integer','hybrid')):
        rows=sorted((r for r in memory if r['method']==method),key=lambda r:r['samples'])
        assert [(r['samples'],r['dimensions']) for r in rows]==[(r['n'],r['d']) for r in exact]
        ax.bar(x+(i-1)*w,[r['median_peak_traced_mib'] for r in rows],w,label=method.capitalize(),hatch=['','//','..'][i])
    ax.set_xticks(x,labels);ax.set(xlabel='Rows × dimensions',ylabel='Peak Python-traced memory (MiB)',yscale='log');ax.legend(frameon=False);finish(fig,ax,'memory_consumption')
    fig,ax=plt.subplots()
    for method,label,marker,line in [('uniform_fusion','Uniform','o','-'),('gating_0.25','25% gate','s','--'),('gating_0.5','50% gate','^','-.'),('gating_1','100% gate','D',':')]:
        rows=sorted((r for r in gating if r['method']==method),key=lambda r:r['noise_sd'])
        ax.errorbar([r['noise_sd'] for r in rows],[r['mean_ari'] for r in rows],yerr=[r['sd_ari'] for r in rows],label=label,marker=marker,linestyle=line,capsize=3)
    ax.set(xlabel='Noise standard deviation',ylabel='Adjusted Rand index',ylim=(0,.8));ax.set_xticks([0,.25,.75,1.5]);ax.legend(frameon=False,ncol=2);finish(fig,ax,'gating_sensitivity')
    insert_figure_section(pages[0],'coverage','''## Certification coverage figure

![Certification coverage versus perturbation radius](assets/benchmarks/certification_coverage.svg)

Mean ± sample standard deviation across five archived runs. Overlapping splits limit inferential interpretation; zero-radius checks are not independent new evidence.''')
    insert_figure_section(pages[1],'performance','''## Computational performance figures

![Certification speedups](assets/benchmarks/certification_speedup.svg)

Separate benchmark runs compare integer against rational arithmetic (three repetitions), and hybrid against integer arithmetic (five repetitions). The ratios are not multiplied or treated as a single controlled comparison. Four centroids were used; rows and dimensions vary together.

![Peak Python-traced memory](assets/benchmarks/memory_consumption.svg)

Median peak Python-traced memory across three repetitions (logarithmic vertical axis). This is not total process RSS. The observed speed/memory trade-off is workload-dependent.''')
    insert_figure_section(pages[2],'gating','''## Gating sensitivity figure

![Gating sensitivity versus noise level](assets/benchmarks/gating_sensitivity.svg)

Mean ± sample standard deviation across five seeds. The experiments use synthetic corruption and oracle flags, not learned reliability. The zero-noise condition retains active flags as a negative control. The concatenation comparator remains in the archived evidence; this figure focuses on uniform versus gated fusion.''')
    print('Generated 4 SVG and 4 PNG figures; updated 3 documentation pages.')

if __name__=='__main__': main()
