"""Study B extension: logit_adjust on the shuffled graph under sparse naming.

Holding off (below 100% naming run_grid does not add it by itself), compensation logit,
shuffled graph; Uniform and Zipf-SW; naming 30% and 3%; test seeds 100-119; own folder.
"""
from training.run_grid import VARIANTS, build_runs


def test_studyB_logit_grid():
    assert VARIANTS['sg_logit_adjust_noholding'] == ['--compensation', 'logit', '--shuffle_graph', '--holding', 'off']
    runs = build_runs('studyB_logit', list(range(100, 120)))
    assert len(runs) == 2 * 2 * 20
    assert {d.split('/')[1] for _, d, _ in runs} == {'studyB_logit_shuffle'}
    for name, _, cmd in runs:
        assert cmd[cmd.index('--holding') + 1] == 'off' and cmd.count('--holding') == 1
        assert '--shuffle_graph' in cmd and cmd[cmd.index('--compensation') + 1] == 'logit'
        assert float(cmd[cmd.index('--naming_rate') + 1]) in (0.3, 0.03)
        assert cmd[cmd.index('--condition') + 1] in ('uniform', 'zipf_sw')
        assert '--epochs' not in cmd
    assert len(build_runs('studyB', list(range(100, 120)))) == 120
    assert len(build_runs('logitshuffle', list(range(100, 120)))) == 40
