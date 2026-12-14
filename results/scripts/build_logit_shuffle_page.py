"""Bar graphs for the logit_adjust / shuffled-graph set-up (test seeds 100-119).

Set 1, every token named, by training condition (Uniform, Zipf, small-world, Zipf + SW):
  runs_sparse/logit_shuffle (sg_logit_adjust). Conditions without runs are shown as not run.
Set 2, naming 100%, 30% and 3%, Uniform against Zipf + SW:
  100% from runs_sparse/logit_shuffle, 30% and 3% from runs_sparse/studyB_logit_shuffle.
Rare and frequent objects, alone (each test image by itself) and in context (new Zipf + SW
test episodes on the run's own graph), every object counted equally; means with 95% intervals.
Writes results/logit_shuffle_results.html.
"""
import csv, json, os
import numpy as np
from scipy import stats

ROOT = os.getcwd()
pct = lambda v: float(v) * 100 if abs(float(v)) <= 1 else float(v)
KEYS = [('isolated_rare', 'rare', 'alone'), ('zipfsw_rare_macro', 'rare', 'in context'),
        ('isolated_frequent', 'frequent', 'alone'), ('zipfsw_frequent_macro', 'frequent', 'in context')]
SRC = [('runs_sparse/logit_shuffle', 'sg_logit_adjust'),
       ('runs_sparse/studyB_logit_shuffle', 'sg_logit_adjust_noholding')]


def ci(xs):
    x = np.asarray(xs, float); m = float(x.mean())
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return [round(m, 2), round(m - h, 2), round(m + h, 2), len(x)]


cells = {}
for folder, variant in SRC:
    for r in csv.DictReader(open(os.path.join(ROOT, folder, 'summary.csv'))):
        if r['variant'] == variant:
            cells.setdefault((r['condition'], round(float(r['naming_rate']), 2)), []).append(r)
flag = {}
for path in ('results/logit_shuffle/tables/logitshuffle_tables.txt', 'results/studyB_logit/tables/studyB_logit_tables.txt'):
    line = open(os.path.join(ROOT, path)).readline()
    flag[path] = line.split('->', 1)[1].strip() if '->' in line else 'none'


def cell(cond, rate):
    rs = cells.get((cond, rate))
    if not rs:
        return None
    out = {k: ci([pct(r[k]) for r in rs]) for k, _, _ in KEYS}
    out['context_gain_rare'] = ci([pct(r['context_gain_rare']) for r in rs])
    out['seeds'] = sorted(int(r['seed']) for r in rs)
    return out


data = {'keys': [{'key': k, 'group': g, 'test': t} for k, g, t in KEYS],
        'set1': {c: cell(c, 1.0) for c in ('uniform', 'zipf', 'sw', 'zipf_sw')},
        'set2': {c: {str(rate): cell(c, rate) for rate in (1.0, 0.3, 0.03)} for c in ('uniform', 'zipf_sw')},
        'flagged': flag}
tpl = open(os.path.join(ROOT, 'results', 'scripts', 'logit_shuffle_results_template.html')).read()
out = os.path.join(ROOT, 'results', 'logit_shuffle_results.html')
open(out, 'w').write(tpl.replace('/*DATA*/null', json.dumps(data, separators=(',', ':'))))
print('wrote', out)
for c, v in data['set1'].items():
    print('set1', c, 'not run' if v is None else f"rare alone {v['isolated_rare'][0]} in ctx {v['zipfsw_rare_macro'][0]} n={v['isolated_rare'][3]}")
for c, d in data['set2'].items():
    for r, v in d.items():
        print('set2', c, r, f"rare alone {v['isolated_rare'][0]} in ctx {v['zipfsw_rare_macro'][0]} n={v['isolated_rare'][3]}")
