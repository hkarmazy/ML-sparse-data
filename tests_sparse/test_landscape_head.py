"""Study C: the landscape as the classifier, and drops that flow on it.

head='landscape' replaces the final linear layer (64 -> 32) with 32 valleys in the same
space: a centre, a width and a depth per object. The score of an object is the log of
depth x Gaussian valley, so the landscape is E(z) = -logsumexp(scores). Every depth starts
equal and is learned; no frequency is handed in. With flow_steps > 0 the representation
first slides downhill on that landscape (noise only while training). The default model is
unchanged.
"""
import json

import pytest
import torch

from model.holding_model import HoldingPlayEmbedder, LandscapeHead
from training.run_grid import GRIDS, VARIANTS, build_runs

SIZES = dict(n_classes=32, embed_dim=64, hidden=256, feature_dim=512, projection_hidden=128,
             context_window=2, use_prior=False, prior_mode='none', prior_floor=0.1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_default_model_is_unchanged():
    m = HoldingPlayEmbedder(**SIZES)
    assert n_params(m) == 446_496
    assert isinstance(m.classifier, torch.nn.Linear)


def test_landscape_head_size_and_start():
    m = HoldingPlayEmbedder(**SIZES, head='landscape')
    assert isinstance(m.classifier, LandscapeHead)
    assert n_params(m) == 446_496 - 2080 + 32 * 64 + 32 + 32
    assert torch.equal(m.classifier.depth, torch.zeros(32))          # every valley starts equally deep
    logits, emb = m(torch.randn(2, 5, 512))
    assert logits.shape == (2, 5, 32) and emb.shape == (2, 5, 64)


def test_flow_goes_downhill_and_is_deterministic_when_evaluating():
    torch.manual_seed(0)
    head = LandscapeHead(64, 32, flow_steps=5)
    head.eval()
    z = torch.randn(50, 64) * 3
    e0 = head.energy(z)
    z1 = head.flow(z)
    assert (head.energy(z1) <= e0 + 1e-5).all()
    assert torch.equal(head(z), head(z))                              # no noise while evaluating
    still = LandscapeHead(64, 32, flow_steps=0)
    assert torch.equal(still.flow(z), z)


def test_flow_noise_only_while_training():
    torch.manual_seed(1)
    head = LandscapeHead(64, 32, flow_steps=3, flow_noise=0.1)
    z = torch.randn(10, 64)
    head.train()
    a, b = head(z), head(z)
    assert not torch.equal(a, b)
    head.eval()
    assert torch.equal(head(z), head(z))


def test_studyC_pilot_grid():
    assert VARIANTS['landscape'] == ['--head', 'landscape']
    assert VARIANTS['landscape_flow'] == ['--head', 'landscape', '--flow_steps', '5']
    runs = build_runs('studyC_pilot', [0, 1, 2, 3])
    assert len(runs) == 2 * 3 * 4
    assert {d.split('/')[1] for _, d, _ in runs} == {'studyC_pilot'}
    for name, _, cmd in runs:
        assert cmd[cmd.index('--condition') + 1] in ('uniform', 'zipf_sw')
        assert cmd[cmd.index('--naming_rate') + 1] == '1.0'
    assert len(build_runs('base', list(range(100, 120)))) == 480


def test_a_small_run_with_the_landscape_head(tmp_path, fake_cache):
    from training.sparse_trainer import main
    from tests_sparse.test_learner import small_config
    out = tmp_path / 'runs'
    main(['--condition', 'zipf_sw', '--seed', '1', '--naming_rate', '1.0', '--holding', 'off',
          '--head', 'landscape', '--flow_steps', '2', '--config', small_config(tmp_path, fake_cache),
          '--output_dir', str(out), '--run_name', 'run'])
    saved = json.loads((out / 'run' / 'results.json').read_text())
    assert saved['head'] == 'landscape' and saved['flow_steps'] == 2
    assert saved['n_parameters'] == 446_496 - 2080 + 32 * 64 + 64
    assert 0.0 <= saved['val_final_all'] <= 1.0


# ---- Study C, second pilot: fixed scale and the shuffled graph -----------------------------

def test_normalised_landscape_ignores_the_scale_of_its_input():
    torch.manual_seed(2)
    head = LandscapeHead(64, 32, flow_steps=3, normalise=True)
    head.eval()
    z = torch.randn(20, 64)
    assert torch.allclose(head(z), head(3.0 * z), atol=1e-5)          # scale cannot do the work
    plain = LandscapeHead(64, 32)
    assert not torch.allclose(plain(z), plain(3.0 * z))


def test_default_landscape_head_is_unchanged_by_the_new_option():
    m = HoldingPlayEmbedder(**SIZES, head='landscape')
    assert m.classifier.normalise is False
    m2 = HoldingPlayEmbedder(**SIZES, head='landscape', normalise_out=True)
    assert m2.classifier.normalise is True and n_params(m2) == n_params(m)


def test_studyC_pilot2_grid_uses_the_shuffled_graph():
    expect = {'sg_full': ['--shuffle_graph'],
              'sg_landscape': ['--shuffle_graph', '--head', 'landscape'],
              'sg_landscape_norm': ['--shuffle_graph', '--head', 'landscape', '--normalise_out'],
              'sg_landscape_norm_flow': ['--shuffle_graph', '--head', 'landscape', '--normalise_out',
                                         '--flow_steps', '5']}
    for k, v in expect.items():
        assert VARIANTS[k] == v
    runs = build_runs('studyC_pilot2', [0, 1, 2, 3])
    assert len(runs) == 2 * 4 * 4
    assert {d.split('/')[1] for _, d, _ in runs} == {'studyC_pilot2'}
    assert all('--shuffle_graph' in cmd for _, _, cmd in runs)
    assert len(build_runs('studyC_pilot', [0, 1, 2, 3])) == 24


# ---- Study C, third pilot: depth tied to the learner's own frequency estimate --------------

def test_tied_depth_follows_the_learners_own_frequency_estimate():
    import numpy as np
    m = HoldingPlayEmbedder(**SIZES, head='landscape', depth_mode='tied')
    head = m.classifier
    assert 'depth' not in dict(head.named_parameters())               # not a trained weight
    assert n_params(m) == 446_496                                     # 2,048 centres + 32 widths = 2,080
    assert torch.equal(head.depth, torch.zeros(32))                   # equal before any estimate
    freq = np.linspace(2.0, 1.0, 32); freq /= freq.sum()
    m.set_statistics(np.zeros((32, 64)), np.ones(32, bool), np.full((32, 32), 1 / 32), freq, 1.0)
    d = head.depth.numpy()
    assert np.allclose(d - d.mean(), np.log(freq) - np.log(freq).mean(), atol=1e-5)
    learned = HoldingPlayEmbedder(**SIZES, head='landscape')
    learned.set_statistics(np.zeros((32, 64)), np.ones(32, bool), np.full((32, 32), 1 / 32), freq, 1.0)
    assert torch.equal(learned.classifier.depth.detach(), torch.zeros(32))   # learned depth is not touched


def test_studyC_pilot3_grid():
    assert VARIANTS['sg_landscape_tied'] == ['--shuffle_graph', '--head', 'landscape', '--depth', 'tied']
    runs = build_runs('studyC_pilot3', [0, 1, 2, 3])
    assert len(runs) == 8 and {d.split('/')[1] for _, d, _ in runs} == {'studyC_pilot3'}


def test_a_small_run_with_tied_depth(tmp_path, fake_cache):
    from training.sparse_trainer import main
    from tests_sparse.test_learner import small_config
    out = tmp_path / 'runs'
    main(['--condition', 'zipf_sw', '--seed', '1', '--naming_rate', '1.0', '--holding', 'off',
          '--head', 'landscape', '--depth', 'tied', '--config', small_config(tmp_path, fake_cache),
          '--output_dir', str(out), '--run_name', 'run'])
    saved = json.loads((out / 'run' / 'results.json').read_text())
    assert saved['depth_mode'] == 'tied' and saved['n_parameters'] == 446_496
