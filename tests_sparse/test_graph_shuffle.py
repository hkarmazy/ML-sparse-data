"""Shuffled small-world graph: a control that separates who-follows-whom from look-alikeness.

The default graph links objects with neighbouring numbers, and neighbouring numbers are
often similar-looking CIFAR classes. With shuffle_nodes the graph's node labels are
permuted once per graph seed, so links fall between arbitrary objects. Object k stays the
same class with the same frequency everywhere; every dataset and condition of a run
shares the one shuffled graph.
"""
import json

import numpy as np

from data.episode_sequences import (balanced_transition_matrix, class_frequencies,
                                    generate_class_sequences)
from data.transition_graph import build_sw_graph
from training.run_grid import GRIDS, VARIANTS, build_runs


def links(P):
    return ((P > 0) | (P.T > 0)) & ~np.eye(len(P), dtype=bool)


def near_number_share(L):
    n = len(L)
    i, j = np.nonzero(np.triu(L, 1))
    d = np.minimum(np.abs(i - j), n - np.abs(i - j))
    return float((d <= 2).mean())


def test_default_graph_is_unchanged():
    out = generate_class_sequences('zipf_sw', 4, graph_seed=0, sample_seed=0)
    freq = class_frequencies('zipf_sw', 32, 1.8)
    P, _ = balanced_transition_matrix(build_sw_graph(32, k=4, beta=0.15, seed=out['graph_seed_used']), freq)
    assert np.allclose(out['transition'], P)
    assert near_number_share(links(out['transition'])) > 0.7       # ring: mostly neighbouring numbers


def test_shuffled_graph_links_arbitrary_numbers():
    for seed in range(4):
        out = generate_class_sequences('zipf_sw', 4, graph_seed=seed, sample_seed=0, shuffle_nodes=True)
        assert near_number_share(links(out['transition'])) < 0.4


def test_one_shuffled_graph_per_run_across_datasets_and_conditions():
    a = generate_class_sequences('zipf_sw', 4, graph_seed=2, sample_seed=2, shuffle_nodes=True)
    b = generate_class_sequences('zipf_sw', 4, graph_seed=2, sample_seed=2004, shuffle_nodes=True)
    c = generate_class_sequences('sw', 4, graph_seed=2, sample_seed=1002, shuffle_nodes=True)
    assert a['graph_seed_used'] == b['graph_seed_used'] == c['graph_seed_used']
    assert np.array_equal(a['transition'], b['transition'])
    assert np.array_equal(links(a['transition']), links(c['transition']))
    again = generate_class_sequences('zipf_sw', 4, graph_seed=2, sample_seed=7, shuffle_nodes=True)
    assert np.array_equal(again['transition'], a['transition'])     # deterministic


def test_shuffled_graph_keeps_the_frequencies_and_object_identity():
    out = generate_class_sequences('zipf_sw', 4, graph_seed=1, sample_seed=0, shuffle_nodes=True)
    freq = class_frequencies('zipf_sw', 32, 1.8)
    assert np.allclose(out['freq'], freq)                            # object k keeps its frequency
    assert np.allclose(freq @ out['transition'], freq, atol=1e-8)    # and the episodes carry it
    plain = generate_class_sequences('uniform', 4, graph_seed=1, sample_seed=0)
    shuf = generate_class_sequences('uniform', 4, graph_seed=1, sample_seed=0, shuffle_nodes=True)
    assert np.array_equal(plain['sequences'], shuf['sequences'])     # random order: no graph, no change


def test_graphshuffle_grid_and_existing_grids():
    assert VARIANTS['shuffled_graph'] == ['--shuffle_graph']
    runs = build_runs('graphshuffle', list(range(100, 120)))
    assert len(runs) == 40
    assert {d.split('/')[1] for _, d, _ in runs} == {'graph_shuffle'}
    for name, _, cmd in runs:
        assert '--shuffle_graph' in cmd and cmd[cmd.index('--naming_rate') + 1] == '1.0'
        assert cmd[cmd.index('--condition') + 1] in ('uniform', 'zipf_sw')
    assert len(build_runs('base', list(range(100, 120)))) == 480
    assert len(build_runs('studyB', list(range(100, 120)))) == 120


def test_a_small_run_with_a_shuffled_graph(tmp_path, fake_cache):
    from training.sparse_trainer import main
    from tests_sparse.test_learner import small_config
    out = tmp_path / 'runs'
    main(['--condition', 'zipf_sw', '--seed', '1', '--naming_rate', '1.0', '--holding', 'off',
          '--shuffle_graph', '--config', small_config(tmp_path, fake_cache),
          '--output_dir', str(out), '--run_name', 'run'])
    saved = json.loads((out / 'run' / 'results.json').read_text())
    assert saved['shuffle_graph'] is True
    plain = tmp_path / 'plain'
    main(['--condition', 'zipf_sw', '--seed', '1', '--naming_rate', '1.0', '--holding', 'off',
          '--config', small_config(tmp_path, fake_cache), '--output_dir', str(plain), '--run_name', 'run'])
    assert json.loads((plain / 'run' / 'results.json').read_text())['shuffle_graph'] is False
