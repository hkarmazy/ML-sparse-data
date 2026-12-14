"""Tests for data/episode_sequences.py (no torch needed)."""

import networkx as nx
import numpy as np
import pytest

from data.episode_sequences import (CONDITIONS, balanced_transition_matrix, class_frequencies,
                                    condition_transition_matrix, generate_class_sequences,
                                    resolve_graph_seed)
from data.transition_graph import build_sw_graph


def test_zipf_frequencies_follow_the_code_convention():
    f = class_frequencies('zipf', 32, zipf_alpha=1.8)
    assert f.sum() == pytest.approx(1.0)
    assert f[0] / f[31] == pytest.approx(32 ** (1 / 1.8))       # 6.86
    assert f[:9].sum() == pytest.approx(0.498, abs=0.002)        # ranks 1-9 hold half the tokens
    assert np.allclose(class_frequencies('sw', 32), 1 / 32)


@pytest.mark.parametrize('condition', ['sw', 'zipf_sw'])
def test_small_world_walk_has_exactly_the_target_frequencies(condition):
    freq = class_frequencies(condition)
    seed = resolve_graph_seed(3)
    graph = build_sw_graph(32, k=4, beta=0.15, seed=seed)
    P, error = balanced_transition_matrix(graph, freq)
    assert error < 1e-8
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.allclose(freq @ P, freq, atol=1e-10)               # long-run frequencies = target
    assert np.allclose(np.diag(P), 0.3)                          # same chance of staying, every object
    A = nx.to_numpy_array(graph, nodelist=range(32))
    off_diagonal = P - np.diag(np.diag(P))
    assert np.all(off_diagonal[A == 0] == 0)                     # moves only along graph edges


def test_sw_and_zipf_sw_use_the_same_graph():
    seed = resolve_graph_seed(5)
    edges = []
    for condition in ('sw', 'zipf_sw'):
        P = condition_transition_matrix(condition, class_frequencies(condition), graph_seed=seed)
        edges.append((P - np.diag(np.diag(P))) > 0)
    assert np.array_equal(edges[0], edges[1])


@pytest.mark.parametrize('condition', ['uniform', 'zipf'])
def test_random_order_conditions_have_no_sequence_structure(condition):
    out = generate_class_sequences(condition, 20, graph_seed=0, sample_seed=0)
    assert np.allclose(out['transition'], out['freq'][None, :])


@pytest.mark.parametrize('condition', CONDITIONS)
def test_generated_episodes_match_their_statistics(condition):
    out = generate_class_sequences(condition, 400, graph_seed=1, sample_seed=1)
    seqs = out['sequences']
    assert seqs.shape == (400, 180) and seqs.min() >= 0 and seqs.max() <= 31
    share = np.bincount(seqs.ravel(), minlength=32) / seqs.size
    assert np.abs(share - out['freq']).max() < 0.012
    same_next = (seqs[:, 1:] == seqs[:, :-1]).mean()
    if condition in ('sw', 'zipf_sw'):
        assert same_next == pytest.approx(0.30, abs=0.015)
    else:
        assert same_next < 0.06


def test_same_seeds_same_episodes_and_shared_graph_across_datasets():
    a = generate_class_sequences('zipf_sw', 30, graph_seed=2, sample_seed=7)
    b = generate_class_sequences('zipf_sw', 30, graph_seed=2, sample_seed=7)
    c = generate_class_sequences('zipf_sw', 30, graph_seed=2, sample_seed=8)
    assert np.array_equal(a['sequences'], b['sequences'])
    assert not np.array_equal(a['sequences'], c['sequences'])
    assert np.array_equal(a['transition'], c['transition'])     # train and test share the graph


def test_unusable_graphs_are_replaced_the_same_way_every_time():
    freq = class_frequencies('zipf_sw')
    unusable = None
    for seed in range(200):
        try:
            balanced_transition_matrix(build_sw_graph(32, k=4, beta=0.15, seed=seed), freq)
        except ValueError:
            unusable = seed
            break
    assert unusable is not None, "expected at least one unusable graph among 200"
    used = resolve_graph_seed(unusable)
    assert used != unusable and (used - unusable) % 1000 == 0
    assert resolve_graph_seed(unusable) == used
    out = generate_class_sequences('uniform', 5, graph_seed=unusable)
    assert out['graph_seed_used'] == used                       # recorded in every condition
