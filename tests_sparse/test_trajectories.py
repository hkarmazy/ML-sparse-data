"""Tests for evaluation/trajectories.py (no torch needed)."""

import csv
import json

import numpy as np
import pytest

from evaluation.trajectories import find_collapses, main


def curve(first_climb=40, collapse_at=None, recover_in=5, length=200, low=0.3):
    """Accuracy that climbs from 0.1 to 0.9, stays there, and may collapse once."""
    acc = np.minimum(0.1 + 0.8 * np.arange(length) / first_climb, 0.9)
    if collapse_at is not None:
        acc[collapse_at] = low
        for k in range(1, recover_in):
            acc[collapse_at + k] = low + (0.9 - low) * k / recover_in
    return np.arange(1, length + 1), acc


def test_a_smooth_curve_has_no_collapse():
    assert find_collapses(*curve()) == []
    epochs, acc = curve()
    acc[100] -= 0.05                                    # a small dip is not a collapse
    assert find_collapses(epochs, acc) == []


def test_a_collapse_is_measured():
    epochs, acc = curve(first_climb=40, collapse_at=100, recover_in=5)
    (event,) = find_collapses(epochs, acc)
    assert event['epoch_before'] == 100 and event['epoch_lowest'] == 101
    assert event['depth'] == pytest.approx(0.6)
    assert event['recovered'] and event['recovery_epochs'] == 5
    assert event['first_climb_epochs'] == pytest.approx(29, abs=2)   # 0.3 -> 0.88 the first time
    assert event['savings_ratio'] < 0.25                              # relearning was faster
    assert event['gain'] == pytest.approx(0.0, abs=1e-9)             # back to the same level


def test_a_run_that_ends_in_a_collapse_is_not_recovered():
    epochs, acc = curve(collapse_at=198, recover_in=1)
    acc[198:] = 0.3
    (event,) = find_collapses(epochs, acc)
    assert not event['recovered'] and np.isnan(event['recovery_epochs'])


def test_two_collapses_are_found_in_order():
    epochs, acc = curve(collapse_at=80, recover_in=5)
    acc[150] = 0.6                                      # a second, shallower one
    events = find_collapses(epochs, acc)
    assert [e['epoch_lowest'] for e in events] == [81, 151]
    assert events[1]['depth'] < events[0]['depth']


def test_main_writes_the_collapse_file(tmp_path):
    epochs, acc = curve(collapse_at=100)
    for name, a in (('zipf_sw_r100_full_s0', acc), ('uniform_r100_full_s0', curve()[1])):
        run = tmp_path / name
        run.mkdir()
        (run / 'results.json').write_text(json.dumps({
            'run_name': name, 'condition': name.split('_r100')[0], 'variant': 'full',
            'seed': 0, 'naming_rate': 1.0, 'ended_in_collapse': False}))
        with open(run / 'metrics.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'val_acc_all', 'val_acc_rare', 'train_acc',
                             'out_total_var', 'out_separation', 'out_eff_dim'])
            for e, v in zip(epochs, a):
                writer.writerow([e, v, v, v, 5.0 + v, 2.0, 6.0])
    events = main([str(tmp_path), '--no_plot'])
    assert len(events) == 1 and events[0]['run_name'] == 'zipf_sw_r100_full_s0'
    rows = list(csv.DictReader(open(tmp_path / 'collapses.csv')))
    assert len(rows) == 1 and float(rows[0]['depth']) == pytest.approx(0.6)
    assert float(rows[0]['total_var_lowest']) == pytest.approx(5.3)
