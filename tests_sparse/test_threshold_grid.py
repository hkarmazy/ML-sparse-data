"""The 'threshold' grid: the holding threshold as a reported variable (step 8 follow-up).

Three versions of the full learner that differ only in --hold_threshold, at 10% and 3%
naming, Uniform and Zipf-SW, written to their own folder. Existing grids are unchanged.
"""
from training.run_grid import GRIDS, VARIANTS, build_runs


def _threshold(cmd):
    return float(cmd[cmd.index('--hold_threshold') + 1]) if '--hold_threshold' in cmd else None


def test_threshold_grid_has_the_planned_runs():
    runs = build_runs('threshold', [0, 1, 2, 3])
    assert len(runs) == 48
    assert {d.split('/')[1] for _, d, _ in runs} == {'pilot_threshold'}
    names = {n for n, _, _ in runs}
    for cond in ('uniform', 'zipf_sw'):
        for rate in ('r010', 'r003'):
            for var in ('full', 'thr040', 'thr080'):
                for seed in range(4):
                    assert f'{cond}_{rate}_{var}_s{seed}' in names


def test_only_the_threshold_differs_between_the_three_versions():
    runs = {n: cmd for n, _, cmd in build_runs('threshold', [0])}
    for cond in ('uniform', 'zipf_sw'):
        for rate in ('r010', 'r003'):
            full = runs[f'{cond}_{rate}_full_s0']
            assert _threshold(full) is None          # 0.9 from config_sparse.yaml
            assert '--holding' not in full           # holding stays on (prototype)
            for var, value in (('thr040', 0.4), ('thr080', 0.8)):
                cmd = runs[f'{cond}_{rate}_{var}_s0']
                assert _threshold(cmd) == value
                rest = [a for i, a in enumerate(cmd)
                        if a != '--hold_threshold' and (i == 0 or cmd[i - 1] != '--hold_threshold')]
                base = [a for a in full]
                # same command apart from the threshold, the variant label and the run name
                strip = lambda c: [a for a in c if var not in a and 'full' not in a]
                assert strip(rest) == strip(base)


def test_existing_grids_and_versions_are_unchanged():
    assert VARIANTS['full'] == []
    assert GRIDS['pilot'][0] == 'runs_sparse/pilot'
    assert len(build_runs('pilot', [0, 1, 2, 3])) == 48
    assert len(build_runs('base', list(range(100, 120)))) == 480
