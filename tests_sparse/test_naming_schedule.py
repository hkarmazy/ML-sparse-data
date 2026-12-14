"""Tests for data/naming_schedule.py (no torch needed)."""

import numpy as np
import pytest

from data.episode_sequences import generate_class_sequences
from data.naming_schedule import make_naming_mask, naming_summary


def episodes(condition, n=200, seed=0):
    return generate_class_sequences(condition, n, graph_seed=seed, sample_seed=seed)['sequences']


@pytest.mark.parametrize('rate,per_episode', [(0.30, 54), (0.10, 18), (0.03, 5)])
def test_every_episode_gets_the_same_number_of_names(rate, per_episode):
    seqs = episodes('zipf_sw', 50)
    named = make_naming_mask(seqs, rate, seed=0)
    assert named.dtype == bool and named.shape == seqs.shape
    assert np.all(named.sum(axis=1) == per_episode)


def test_rate_one_names_everything_and_rate_zero_nothing():
    seqs = episodes('uniform', 10)
    assert make_naming_mask(seqs, 1.0).all()
    assert not make_naming_mask(seqs, 0.0).any()


def test_names_follow_handling_and_cluster_like_toy_play():
    seqs = episodes('zipf_sw')
    s = naming_summary(seqs, make_naming_mask(seqs, 0.10, seed=0))
    assert 0.50 < s['share_on_topics'] < 0.72        # about 62% of names on the top five objects
    assert 0.08 < s['naming_continuity'] < 0.20      # reported: 0.12
    assert 7 < s['objects_named_per_episode'] < 13
    assert s['never_named'] == []
    counts = s['names_per_class']
    assert counts[0] > 4 * counts[-1]                # frequent objects are named far more often


def test_random_order_has_almost_no_naming_continuity():
    seqs = episodes('uniform')
    s = naming_summary(seqs, make_naming_mask(seqs, 0.10, seed=0))
    assert s['naming_continuity'] < 0.05


def test_equal_rule_gives_every_object_about_the_same_number_of_names():
    seqs = episodes('zipf_sw')
    named = make_naming_mask(seqs, 0.10, seed=0, rule='equal')
    counts = naming_summary(seqs, named)['names_per_class']
    assert named.sum() == 3600
    assert counts.max() - counts.min() <= 1


def test_same_seed_same_mask():
    seqs = episodes('sw', 40)
    assert np.array_equal(make_naming_mask(seqs, 0.1, seed=3), make_naming_mask(seqs, 0.1, seed=3))
    assert not np.array_equal(make_naming_mask(seqs, 0.1, seed=3), make_naming_mask(seqs, 0.1, seed=4))
