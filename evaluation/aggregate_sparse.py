"""Collect the results of many runs into one table and test the planned contrasts.

    python -m evaluation.aggregate_sparse runs_sparse/main
    python -m evaluation.aggregate_sparse runs_sparse/main --drop_flagged

A run is flagged when it ends more than 10 points below its own best validation accuracy
(it stopped in the middle of a collapse). Flagged runs are listed first. The tables include
them unless --drop_flagged is given; report the results both ways.

Writes <folder>/summary.csv (one row per run) and prints
    1. mean accuracy by naming rate x version of the learner x condition
    2. Zipf-SW minus Uniform, paired by seed            (the main question)
    3. the full learner minus each other version, paired by seed, within a condition
    4. validation accuracy during training (held-out training images). Use this table,
       not the test tables, when you choose settings such as the number of epochs.
    5. in context versus alone: the same test images inside Zipf + small-world episodes
       and one at a time
    6. depth, measured: does the learner lean toward frequent objects, and do they sit
       in tighter clusters?

Runs are paired by seed because runs with the same seed share the small-world graph.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

# column in summary.csv -> where it lives in results.json
MEASURES = {
    'zipfsw_rare': ('test_zipfsw', 'acc_rare'),
    'zipfsw_frequent': ('test_zipfsw', 'acc_frequent'),
    'zipfsw_all': ('test_zipfsw', 'acc_all'),
    'zipfsw_rare_macro': ('test_zipfsw', 'acc_rare_macro'),
    'uniform_rare': ('test_uniform', 'acc_rare'),
    'uniform_frequent': ('test_uniform', 'acc_frequent'),
    'uniform_all': ('test_uniform', 'acc_all'),
    'own_all': ('test_own', 'acc_all'),
    'isolated_rare': ('test_isolated', 'classifier', 'acc_rare'),
    'isolated_frequent': ('test_isolated', 'classifier', 'acc_frequent'),
    'prototype_rare': ('test_isolated', 'nearest_prototype', 'acc_rare'),
    'prototype_frequent': ('test_isolated', 'nearest_prototype', 'acc_frequent'),
    'separation': ('test_isolated', 'representation', 'separation'),
    'eff_dim': ('test_isolated', 'representation', 'eff_dim'),
    'inh_precision': ('holding_report', 'precision'),
    'inh_coverage': ('holding_report', 'coverage'),
    'transition_error': ('statistics', 'transition_error'),
    'freq_error': ('statistics', 'freq_error'),
    'val_all': ('val', 'acc_all'),
    'val_frequent': ('val', 'acc_frequent'),
    'val_rare': ('val', 'acc_rare'),
    'zipfsw_frequent_macro': ('test_zipfsw', 'acc_frequent_macro'),
    'evidence_rare': ('test_isolated', 'evidence', 'acc_rare'),
    'evidence_frequent': ('test_isolated', 'evidence', 'acc_frequent'),
    'share_frequent': ('test_isolated', 'classifier', 'share_frequent'),
    'share_frequent_evidence': ('test_isolated', 'evidence', 'share_frequent'),
    'spread_corr_output': ('test_isolated', 'representation_output', 'spread_rank_corr'),
    'spread_corr_item': ('test_isolated', 'representation', 'spread_rank_corr'),
}
COMPUTED = ['inh_coverage_rare', 'context_gain_rare', 'context_gain_frequent']
KEYS = ['run_name', 'condition', 'naming_rate', 'variant', 'seed', 'epochs', 'n_named',
        'ended_in_collapse']
CONTRAST_MEASURES = ['zipfsw_rare', 'zipfsw_frequent', 'uniform_rare', 'isolated_rare',
                     'context_gain_rare']


def _dig(d, path):
    for key in path:
        if not isinstance(d, dict) or d.get(key) is None:
            return float('nan')
        d = d[key]
    return float(d)


def load_runs(folder: str) -> list:
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, '*', 'results.json'))):
        with open(path) as f:
            r = json.load(f)
        row = {k: r.get(k) for k in KEYS}
        row.update({name: _dig(r, where) for name, where in MEASURES.items()})
        rare = r.get('rare_rank_threshold', 9)
        cov = (r.get('holding_report') or {}).get('coverage_per_class')
        vals = [v for v in (cov or [])[rare:] if v is not None]
        row['inh_coverage_rare'] = float(np.mean(vals)) if vals else float('nan')
        # In context minus alone, every object counted equally in both
        row['context_gain_rare'] = row['zipfsw_rare_macro'] - row['isolated_rare']
        row['context_gain_frequent'] = row['zipfsw_frequent_macro'] - row['isolated_frequent']
        rows.append(row)
    return rows


def validation_curve(folder: str, run_name: str, column: str, points: int = 5) -> list:
    """Validation accuracy of one run at `points` evenly spaced moments of training."""
    path = os.path.join(folder, run_name, 'metrics.csv')
    if not os.path.exists(path):
        return []
    with open(path) as f:
        log = [(int(r['epoch']), float(r[column])) for r in csv.DictReader(f)]
    if not log:
        return []
    last = log[-1][0]
    return [min(log, key=lambda e: abs(e[0] - last * (i + 1) / points))[1]
            for i in range(points)]


def _mean(cell: list, key: str, scale: float = 1.0) -> float:
    values = [r[key] for r in cell if np.isfinite(r[key])]
    return scale * float(np.mean(values)) if values else float('nan')


def paired(rows: list, measure: str, fixed: dict, factor: str, a: str, b: str):
    """a minus b on `measure`, paired by seed, among rows matching `fixed`.

    Returns None with fewer than two pairs, else a dict with n, mean_a, mean_b, diff,
    ci_low, ci_high (95%), t, p (two-sided) and dz (mean difference / SD of differences).
    """
    def pick(level):
        return {r['seed']: r[measure] for r in rows
                if r[factor] == level and all(r[k] == v for k, v in fixed.items())
                and np.isfinite(r[measure])}
    xa, xb = pick(a), pick(b)
    seeds = sorted(set(xa) & set(xb))
    if len(seeds) < 2:
        return None
    va, vb = np.array([xa[s] for s in seeds]), np.array([xb[s] for s in seeds])
    d = va - vb
    n, sd = len(d), d.std(ddof=1)
    if sd == 0:
        t, p_value, half = float('inf') if d.mean() else 0.0, float(d.mean() == 0), 0.0
    else:
        t = d.mean() / (sd / np.sqrt(n))
        p_value = 2 * stats.t.sf(abs(t), n - 1)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return {'n': n, 'mean_a': va.mean(), 'mean_b': vb.mean(), 'diff': d.mean(),
            'ci_low': d.mean() - half, 'ci_high': d.mean() + half, 't': t, 'p': p_value,
            'dz': d.mean() / sd if sd else float('nan')}


def _line(label, c):
    return (f"  {label:<44} {100 * c['mean_a']:5.1f} vs {100 * c['mean_b']:5.1f}   "
            f"diff {100 * c['diff']:+5.1f} [{100 * c['ci_low']:+5.1f}, {100 * c['ci_high']:+5.1f}]   "
            f"t({c['n'] - 1}) = {c['t']:5.2f}, p = {c['p']:.4f}, dz = {c['dz']:.2f}")


def main(argv=None) -> list:
    argv = sys.argv[1:] if argv is None else list(argv)
    drop_flagged = '--drop_flagged' in argv
    argv = [a for a in argv if not a.startswith('--')]
    folder = argv[0] if argv else 'runs_sparse/main'
    rows = load_runs(folder)
    if not rows:
        print(f"No results.json found under {folder}/")
        return rows
    flagged = [r['run_name'] for r in rows if r['ended_in_collapse']]
    print(f"Flagged runs (ended more than 10 points below their own best): {len(flagged)}"
          + (f" -> {', '.join(flagged)}" if flagged else ''))
    if drop_flagged:
        rows = [r for r in rows if not r['ended_in_collapse']]
        print("The tables below leave the flagged runs out.")
    columns = KEYS + list(MEASURES) + COMPUTED
    with open(os.path.join(folder, 'summary.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs -> {os.path.join(folder, 'summary.csv')}\n")

    rates = sorted({r['naming_rate'] for r in rows}, reverse=True)
    variants = sorted({r['variant'] for r in rows})
    conditions = [c for c in ('uniform', 'zipf', 'sw', 'zipf_sw')
                  if any(r['condition'] == c for r in rows)]

    print("1. Mean accuracy in % (n runs). Tests are new episodes made from test images.")
    print(f"  {'naming':>6} {'learner':<13} {'condition':<9} {'n':>3}  "
          f"{'ZipfSW test: rare':>18} {'frequent':>9}  {'Uniform test: rare':>19} "
          f"{'frequent':>9}  {'alone: rare':>12}  {'inherited':>10} {'correct':>8}")
    for rate in rates:
        for variant in variants:
            for condition in conditions:
                cell = [r for r in rows if r['naming_rate'] == rate
                        and r['variant'] == variant and r['condition'] == condition]
                if not cell:
                    continue
                m = {k: 100 * np.nanmean([r[k] for r in cell]) if np.isfinite(
                    [r[k] for r in cell]).any() else float('nan')
                    for k in ('zipfsw_rare', 'zipfsw_frequent', 'uniform_rare',
                              'uniform_frequent', 'isolated_rare', 'inh_coverage',
                              'inh_precision')}
                print(f"  {100 * rate:5.0f}% {variant:<13} {condition:<9} {len(cell):>3}  "
                      f"{m['zipfsw_rare']:18.1f} {m['zipfsw_frequent']:9.1f}  "
                      f"{m['uniform_rare']:19.1f} {m['uniform_frequent']:9.1f}  "
                      f"{m['isolated_rare']:12.1f}  {m['inh_coverage']:10.1f} "
                      f"{m['inh_precision']:8.1f}")

    print("\n2. Zipf-SW minus Uniform, paired by seed (accuracy in %, 95% CI)")
    for rate in rates:
        for variant in variants:
            for measure in CONTRAST_MEASURES:
                c = paired(rows, measure, {'naming_rate': rate, 'variant': variant},
                           'condition', 'zipf_sw', 'uniform')
                if c:
                    print(_line(f"{100 * rate:.0f}% {variant} | {measure}", c))

    print("\n3. Full learner minus another version, paired by seed, same condition")
    for rate in rates:
        for condition in conditions:
            for variant in variants:
                if variant == 'full':
                    continue
                for measure in ('zipfsw_rare', 'zipfsw_frequent', 'context_gain_rare'):
                    c = paired(rows, measure, {'naming_rate': rate, 'condition': condition},
                               'variant', 'full', variant)
                    if c:
                        print(_line(f"{100 * rate:.0f}% {condition} | full - {variant} | "
                                    f"{measure}", c))

    print("\n4. Validation accuracy in % during training (at 20, 40, 60, 80, 100% of the epochs)")
    print("   If the last two numbers still differ by more than a point or two, train longer.")
    for rate in rates:
        for variant in variants:
            for condition in conditions:
                cell = [r for r in rows if r['naming_rate'] == rate
                        and r['variant'] == variant and r['condition'] == condition]
                for label, column in (('all', 'val_acc_all'), ('rare', 'val_acc_rare')):
                    curves = [c for c in (validation_curve(folder, r['run_name'], column)
                                          for r in cell) if c]
                    if curves:
                        mean = 100 * np.mean(curves, axis=0)
                        print(f"  {100 * rate:5.0f}% {variant:<13} {condition:<9} {label:<5}"
                              + ''.join(f"{v:7.1f}" for v in mean))

    cells = [(rate, variant, condition,
              [r for r in rows if r['naming_rate'] == rate and r['variant'] == variant
               and r['condition'] == condition])
             for rate in rates for variant in variants for condition in conditions]
    cells = [c for c in cells if c[3]]

    print("\n5. In context versus alone, accuracy in % (every object counts equally)")
    print("   Alone = each test image by itself. In context = inside Zipf + small-world episodes.")
    print(f"  {'naming':>6} {'learner':<13} {'condition':<9} {'n':>3}  "
          f"{'rare: alone':>12} {'in context':>11} {'gain':>6}   "
          f"{'frequent: alone':>15} {'in context':>11} {'gain':>6}   {'rare, image only':>16}")
    for rate, variant, condition, cell in cells:
        print(f"  {100 * rate:5.0f}% {variant:<13} {condition:<9} {len(cell):>3}  "
              f"{_mean(cell, 'isolated_rare', 100):12.1f} {_mean(cell, 'zipfsw_rare_macro', 100):11.1f} "
              f"{_mean(cell, 'context_gain_rare', 100):+6.1f}   "
              f"{_mean(cell, 'isolated_frequent', 100):15.1f} "
              f"{_mean(cell, 'zipfsw_frequent_macro', 100):11.1f} "
              f"{_mean(cell, 'context_gain_frequent', 100):+6.1f}   "
              f"{_mean(cell, 'evidence_rare', 100):16.1f}")

    print("\n6. Depth, measured on single test images (the same number per object)")
    print("   Lean: % of all answers that name a frequent object. With no lean it is the fair share.")
    print("   Tighter: rank correlation of an object's spread with its place in the list;")
    print("   above 0 means frequent objects sit in tighter clusters than rare ones.")
    fair = 100 * 9 / 32
    print(f"  {'naming':>6} {'learner':<13} {'condition':<9} {'n':>3}  {'lean':>6} "
          f"{'lean, image only':>17} {'(fair)':>7}   {'tighter: output space':>21} "
          f"{'image-alone space':>18}")
    for rate, variant, condition, cell in cells:
        print(f"  {100 * rate:5.0f}% {variant:<13} {condition:<9} {len(cell):>3}  "
              f"{_mean(cell, 'share_frequent', 100):6.1f} "
              f"{_mean(cell, 'share_frequent_evidence', 100):17.1f} {fair:7.1f}   "
              f"{_mean(cell, 'spread_corr_output'):21.2f} {_mean(cell, 'spread_corr_item'):18.2f}")
    return rows


if __name__ == '__main__':
    main()
