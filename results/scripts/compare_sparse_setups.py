"""Sparse naming: the main learner (original graph) against logit_adjust (shuffled graph).

Main learner, holding off: runs_sparse/studyB (no_holding) at 100, 30 and 3%.
logit_adjust, shuffled graph: runs_sparse/logit_shuffle (sg_logit_adjust) at 100% and
runs_sparse/studyB_logit_shuffle (sg_logit_adjust_noholding) at 30 and 3%.
Same seeds 100-119, so differences are paired. Values from summary.csv, in %; in context and
alone count every object equally.
Usage: .venv/bin/python -I results/scripts/compare_sparse_setups.py
"""
import csv
import numpy as np
from scipy import stats

pct = lambda v: float(v) * 100 if abs(float(v)) <= 1 else float(v)
SETS = {'main': [('runs_sparse/studyB', 'no_holding')],
        'logit_sg': [('runs_sparse/logit_shuffle', 'sg_logit_adjust'),
                     ('runs_sparse/studyB_logit_shuffle', 'sg_logit_adjust_noholding')]}
val = {}
for name, srcs in SETS.items():
    for folder, variant in srcs:
        for r in csv.DictReader(open(f'{folder}/summary.csv')):
            if r['variant'] == variant:
                val[(name, r['condition'], round(float(r['naming_rate']), 2), int(r['seed']))] = r
seeds = list(range(100, 120))
M = [('zipfsw_rare_macro', 'rare in context'), ('isolated_rare', 'rare alone'),
     ('context_gain_rare', 'context gain, rare'), ('zipfsw_frequent_macro', 'frequent in context'),
     ('share_frequent', 'lean')]


def ci(x):
    x = np.asarray(x, float); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f'{x.mean():+.1f} [{x.mean() - h:+.1f}, {x.mean() + h:+.1f}]'


print('Source: summary.csv of runs_sparse/studyB, runs_sparse/logit_shuffle, runs_sparse/studyB_logit_shuffle.')
print(f'Seeds 100-119 (n = 20). Main = today\'s learner, original graph; logit_sg = logit_adjust, shuffled graph.\n')
for rate in (1.0, 0.3, 0.03):
    print(f'=== naming {rate:.0%}')
    for cond in ('zipf_sw', 'uniform'):
        print(f'  {cond} training')
        for key, lab in M:
            a = [pct(val[('main', cond, rate, s)][key]) for s in seeds]
            b = [pct(val[('logit_sg', cond, rate, s)][key]) for s in seeds]
            print(f'    {lab:20} main {np.mean(a):6.1f}   logit_sg {np.mean(b):6.1f}   logit_sg - main {ci(np.subtract(b, a))}')
    for name in ('main', 'logit_sg'):
        d = [pct(val[(name, 'zipf_sw', rate, s)]['context_gain_rare']) - pct(val[(name, 'uniform', rate, s)]['context_gain_rare'])
             for s in seeds]
        print(f'  context gain for rare objects, Zipf-SW minus Uniform, {name}: {ci(d)}')
    print()
