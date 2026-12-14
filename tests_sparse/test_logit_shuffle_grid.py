"""logit_adjust on the shuffled graph: the missing cell of the learner x graph comparison.

Same learner as Study A's logit_adjust (--compensation logit), on the shuffled small-world
graph (--shuffle_graph), every token named, Uniform and Zipf-SW, test seeds 100-119, in its
own folder. Existing grids are unchanged.
"""
from training.run_grid import VARIANTS, build_runs


def test_logitshuffle_grid():
    assert VARIANTS['sg_logit_adjust'] == ['--compensation', 'logit', '--shuffle_graph']
    assert VARIANTS['logit_adjust'] == ['--compensation', 'logit']
    runs = build_runs('logitshuffle', list(range(100, 120)))
    assert len(runs) == 40
    assert {d.split('/')[1] for _, d, _ in runs} == {'logit_shuffle'}
    for name, _, cmd in runs:
        assert '--shuffle_graph' in cmd and cmd[cmd.index('--compensation') + 1] == 'logit'
        assert cmd[cmd.index('--naming_rate') + 1] == '1.0' and cmd[cmd.index('--holding') + 1] == 'off'
        assert cmd[cmd.index('--condition') + 1] in ('uniform', 'zipf_sw')
    assert len(build_runs('graphshuffle', list(range(100, 120)))) == 40
    assert len(build_runs('base', list(range(100, 120)))) == 480
