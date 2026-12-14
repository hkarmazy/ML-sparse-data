"""Tests for holding/consolidation.py (no torch needed)."""

import numpy as np
import pytest

from data.episode_sequences import generate_class_sequences
from data.naming_schedule import make_naming_mask
from holding import consolidation as H

C, D = 32, 64


def world(condition='zipf_sw', separation=0.45, seed=0, episodes=200, rate=0.10):
    """Episodes with a made-up embedding: each object is a cloud around its own centre."""
    out = generate_class_sequences(condition, episodes, graph_seed=seed, sample_seed=seed)
    seqs = out['sequences']
    rng = np.random.RandomState(seed + 1)
    centres = separation * rng.standard_normal((C, D))
    emb = (centres[seqs] + rng.standard_normal(seqs.shape + (D,))).astype(np.float32)
    named = make_naming_mask(seqs, rate, seed=seed)
    return seqs, emb, named, out


def known(seqs, named):
    """Labels as the learner has them: the name where named, -1 elsewhere."""
    return np.where(named, seqs, -1)


def test_named_tokens_are_never_relabelled_and_held_truth_is_never_read():
    seqs, emb, named, _ = world()
    a = H.run_consolidation(emb, named, known(seqs, named))
    scrambled = np.where(named, seqs, np.random.RandomState(0).randint(0, C, seqs.shape))
    b = H.run_consolidation(emb, named, scrambled)
    assert not (a['inherited'] & named).any()
    assert np.array_equal(a['pseudo'], b['pseudo'])              # held labels changed nothing
    assert np.array_equal(a['pseudo'] >= 0, a['inherited'])


def test_inherited_labels_are_precise_and_the_report_adds_up():
    seqs, emb, named, _ = world()
    res = H.run_consolidation(emb, named, known(seqs, named))
    rep = H.inheritance_report(res, seqs, named)
    assert rep['precision'] > 0.97 and rep['coverage'] > 0.6
    assert rep['n_named'] == named.sum() and rep['n_held'] == (~named).sum()
    assert rep['n_inherited'] == res['inherited'].sum() == rep['n_forward'] + rep['n_backward']


def test_sequence_context_helps_only_when_there_is_sequence_structure():
    gain = {}
    for condition in ('zipf_sw', 'uniform'):
        seqs, emb, named, _ = world(condition, separation=0.35)
        cover = [H.inheritance_report(H.run_consolidation(emb, named, known(seqs, named),
                                                          context_power=p), seqs, named)['coverage']
                 for p in (0.0, 1.0)]
        gain[condition] = cover[1] - cover[0]
    assert gain['zipf_sw'] > 0.08
    assert abs(gain['uniform']) < 0.03


def test_stricter_threshold_inherits_less():
    seqs, emb, named, _ = world(separation=0.35)
    n = [H.run_consolidation(emb, named, known(seqs, named), threshold=t)['inherited'].sum()
         for t in (0.7, 0.9, 0.99)]
    assert n[0] > n[1] > n[2] > 0


@pytest.mark.parametrize('mode,sign', [('backward', -1), ('forward', 1)])
def test_backward_and_forward_use_only_names_from_one_side(mode, sign):
    seqs, emb, named, _ = world(episodes=60)
    res = H.run_consolidation(emb, named, known(seqs, named), mode=mode)
    assert res['inherited'].sum() > 0
    assert np.all(res['direction'][res['inherited']] == sign)
    # a held token with no name on the permitted side cannot inherit
    first, last = np.flatnonzero(named.ravel())[[0, -1]]
    flat = res['inherited'].ravel()
    assert not (flat[:first].any() if mode == 'forward' else flat[last + 1:].any())


def test_with_every_token_named_the_statistics_are_exact():
    seqs, emb, _, out = world('zipf_sw', episodes=100)
    named = np.ones(seqs.shape, dtype=bool)
    res = H.run_consolidation(emb, named, seqs, assign=True)
    assert not res['inherited'].any()                            # nothing left to assign
    freq = np.bincount(seqs.ravel(), minlength=C) / seqs.size
    counts = np.zeros((C, C))
    np.add.at(counts, (seqs[:, :-1].ravel(), seqs[:, 1:].ravel()), 1)
    assert np.allclose(res['freq_hat'], freq)
    assert np.abs(res['transition_hat'] - counts / counts.sum(1, keepdims=True)).max() < 0.01


def test_assign_false_gives_statistics_but_no_labels():
    seqs, emb, named, _ = world(episodes=40)
    res = H.run_consolidation(emb, named, known(seqs, named), assign=False)
    assert not res['inherited'].any() and (res['pseudo'] == -1).all()
    assert res['centroids'].shape == (C, D) and res['transition_hat'].shape == (C, C)
    assert np.allclose(res['transition_hat'].sum(axis=1), 1.0)


def test_result_does_not_depend_on_the_scale_of_the_embedding():
    seqs, emb, named, _ = world(episodes=60)
    a = H.run_consolidation(emb, named, known(seqs, named))
    b = H.run_consolidation(10.0 * emb, named, known(seqs, named))
    assert b['temperature'] == pytest.approx(10.0 * a['temperature'], rel=1e-4)
    assert np.array_equal(a['pseudo'], b['pseudo'])


def test_calibration_names_correct_overconfidence():
    """Names that are trained on end up better separated than held tokens. Setting the
    temperature on them is then too confident. Calibration names (never trained on) sit
    in the space the way held tokens do, so they give a more careful temperature."""
    seqs, _, named, _ = world('uniform')
    rng = np.random.RandomState(1)
    centres = 0.3 * rng.standard_normal((C, D))
    calib = named & (rng.random_sample(named.shape) < 0.15)
    trained = named & ~calib
    emb = centres[seqs] + rng.standard_normal(seqs.shape + (D,))
    emb[trained] += centres[seqs[trained]]            # trained names: class signal doubled
    emb, labels = emb.astype(np.float32), known(seqs, named)
    naive = H.run_consolidation(emb, named, labels)
    careful = H.run_consolidation(emb, named, labels, calib=calib)
    assert careful['temperature'] > naive['temperature']
    precision = [H.inheritance_report(r, seqs, named)['precision'] for r in (naive, careful)]
    assert precision[1] > precision[0] + 0.02


def test_anchor_vote_rule_and_classifier_control_run():
    seqs, emb, named, _ = world(episodes=60)
    vote = H.run_consolidation(emb, named, known(seqs, named), rule='anchors', threshold=0.7)
    assert not (vote['inherited'] & named).any()
    probs = np.full(seqs.shape + (C,), 0.01 / (C - 1))
    np.put_along_axis(probs, seqs[..., None], 0.99, axis=-1)
    res = H.classifier_pseudo_labels(probs, named, threshold=0.95)
    assert np.array_equal(res['inherited'], ~named)
    assert np.array_equal(res['pseudo'][~named], seqs[~named])
