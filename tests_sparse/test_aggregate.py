"""Tests for evaluation/aggregate_sparse.py and training/run_grid.py (no torch needed)."""

import json

import numpy as np
import pytest
from scipy import stats

from evaluation.aggregate_sparse import load_runs, main, paired
from training.run_grid import GRIDS, VARIANTS, build_runs, parse_seeds


def write_run(folder, condition, variant, seed, rare, rate=0.1, collapsed=False):
    run = folder / f"{condition}_r{int(100 * rate):03d}_{variant}_s{seed}"
    run.mkdir(parents=True)
    acc = {'acc_all': 0.5, 'acc_frequent': 0.6, 'acc_rare': rare, 'acc_rare_macro': rare,
           'acc_frequent_macro': 0.6, 'share_frequent': 0.3}
    (run / 'results.json').write_text(json.dumps({
        'run_name': run.name, 'condition': condition, 'naming_rate': rate, 'variant': variant,
        'seed': seed, 'epochs': 3, 'n_named': 10, 'rare_rank_threshold': 9,
        'ended_in_collapse': collapsed,
        'test_zipfsw': acc, 'test_uniform': acc, 'test_own': acc, 'val': acc,
        'test_isolated': {'classifier': dict(acc, acc_rare=rare - 0.2), 'evidence': acc,
                          'nearest_prototype': acc,
                          'representation': {'separation': 1.0, 'eff_dim': 5.0,
                                             'spread_rank_corr': 0.4},
                          'representation_output': {'spread_rank_corr': 0.2}},
        'holding_report': None, 'statistics': {'transition_error': 0.1, 'freq_error': 0.1}}))


def test_paired_contrast_matches_a_paired_t_test(tmp_path):
    rng = np.random.RandomState(0)
    a, b = 0.6 + 0.05 * rng.randn(8), 0.5 + 0.05 * rng.randn(8)
    for seed in range(8):
        write_run(tmp_path, 'zipf_sw', 'full', seed, a[seed])
        write_run(tmp_path, 'uniform', 'full', seed, b[seed])
    write_run(tmp_path, 'zipf_sw', 'full', 99, 0.9)          # no partner: must be ignored
    write_run(tmp_path, 'uniform', 'full', 98, 0.0, collapsed=True)   # ended in a collapse
    rows = load_runs(str(tmp_path))
    c = paired(rows, 'zipfsw_rare', {'naming_rate': 0.1, 'variant': 'full'},
               'condition', 'zipf_sw', 'uniform')
    t, p = stats.ttest_rel(a, b)
    assert c['n'] == 8 and c['diff'] == pytest.approx((a - b).mean())
    assert c['t'] == pytest.approx(t) and c['p'] == pytest.approx(p)
    assert c['ci_low'] < c['diff'] < c['ci_high']
    assert all(r['context_gain_rare'] == pytest.approx(0.2) for r in rows)   # in context - alone
    assert len(main([str(tmp_path)])) == 18 and (tmp_path / 'summary.csv').exists()
    assert len(main([str(tmp_path), '--drop_flagged'])) == 17      # the flagged run is left out
    header = (tmp_path / 'summary.csv').read_text().splitlines()[0]
    assert 'context_gain_rare' in header and 'spread_corr_output' in header


def test_grids_are_well_formed():
    assert parse_seeds('0-3') == [0, 1, 2, 3] and parse_seeds('0,5') == [0, 5]
    for grid, (_, cells, _) in GRIDS.items():
        for _, _, variants in cells:
            assert all(v in VARIANTS for v in variants), grid
        names = [name for name, _, _ in build_runs(grid, [0, 1])]
        assert len(names) == len(set(names))
    sim1 = build_runs('sim1', list(range(12)))
    assert len(sim1) == 4 * 4 * 12                           # 4 conditions x (3 rates + dense)
    dense = [cmd for name, _, cmd in sim1 if '_r100_' in name]
    assert all(cmd[cmd.index('--holding') + 1] == 'off' for cmd in dense)
    shared = {n for n, _, _ in sim1} & {n for n, _, _ in build_runs('sim2', list(range(12)))}
    assert len(shared) == 2 * 12                             # done once, used by both
    base = build_runs('base', list(range(20)))
    assert len(base) == 4 * 6 * 20
    assert len({n for n, _, _ in base} & {n for n, _, _ in build_runs('sim1', list(range(20)))}) == 4 * 20
    assert len(build_runs('baseline', [0, 1, 2, 3])) == 4 * 5 * 4
