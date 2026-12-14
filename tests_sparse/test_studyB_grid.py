"""The 'studyB' grid: Study B as decided on 30 November 2026.

Holding off (the no_holding version), Uniform and Zipf-SW, naming at 100%, 30% and 3%,
300 epochs from config_sparse.yaml, test seeds 100-119, in its own folder.
Existing grids are unchanged.
"""
from training.run_grid import GRIDS, VARIANTS, build_runs

SEEDS = list(range(100, 120))


def test_studyB_grid_has_the_planned_runs():
    runs = build_runs('studyB', SEEDS)
    assert len(runs) == 2 * 3 * 20
    assert {d.split('/')[1] for _, d, _ in runs} == {'studyB'}
    names = {n for n, _, _ in runs}
    for cond in ('uniform', 'zipf_sw'):
        for rate in ('r100', 'r030', 'r003'):
            for seed in SEEDS:
                assert f'{cond}_{rate}_no_holding_s{seed}' in names


def test_every_studyB_run_has_holding_off_and_no_other_change():
    for _, _, cmd in build_runs('studyB', SEEDS):
        assert cmd[cmd.index('--holding') + 1] == 'off'
        assert cmd.count('--holding') == 1
        assert cmd[cmd.index('--condition') + 1] in ('uniform', 'zipf_sw')
        assert float(cmd[cmd.index('--naming_rate') + 1]) in (1.0, 0.3, 0.03)
        # nothing else is overridden: epochs, threshold, prior and loss come from the config
        for flag in ('--epochs', '--hold_threshold', '--prior_mode', '--lambda2', '--compensation'):
            assert flag not in cmd


def test_existing_grids_are_unchanged_by_studyB():
    assert VARIANTS['no_holding'] == ['--holding', 'off']
    assert VARIANTS['full'] == []
    assert GRIDS['pilot'][0] == 'runs_sparse/pilot'
    assert len(build_runs('pilot', [0, 1, 2, 3])) == 48
    assert len(build_runs('threshold', [0, 1, 2, 3])) == 48
    assert len(build_runs('base', SEEDS)) == 480
