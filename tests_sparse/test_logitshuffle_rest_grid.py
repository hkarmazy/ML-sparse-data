"""Set 1 completed: logit_adjust on the shuffled graph, every token named, Zipf and small-world.

Writes into the same folder as the logitshuffle grid (Uniform and Zipf-SW), so one table
covers all four training conditions. Test seeds 100-119.
"""
from training.run_grid import build_runs


def test_logitshuffle_rest_grid():
    runs = build_runs('logitshuffle_rest', list(range(100, 120)))
    assert len(runs) == 40
    assert {d.split('/')[1] for _, d, _ in runs} == {'logit_shuffle'}
    for name, _, cmd in runs:
        assert cmd[cmd.index('--condition') + 1] in ('zipf', 'sw')
        assert '--shuffle_graph' in cmd and cmd[cmd.index('--compensation') + 1] == 'logit'
        assert cmd[cmd.index('--naming_rate') + 1] == '1.0' and cmd[cmd.index('--holding') + 1] == 'off'
    both = {n for n, _, _ in build_runs('logitshuffle', list(range(100, 120)))}
    assert not both & {n for n, _, _ in runs}                     # no run is repeated
