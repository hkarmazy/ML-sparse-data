"""Tests for the model, the loss, the dataset and the trainer (need torch).

They use small made-up features (the fake_cache fixture), so they run in about a minute
and say nothing about results. Run:  python -m pytest -q tests_sparse/test_learner.py
"""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip('torch')
import yaml  # noqa: E402

from data.episode_sequences import generate_class_sequences  # noqa: E402
from data.sparse_play_dataset import SparsePlayDataset  # noqa: E402
from model.holding_loss import HoldingAttractorLoss  # noqa: E402
from model.holding_model import HoldingPlayEmbedder  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMALL = dict(images_per_class=50, val_images=5)


def dataset(cache, condition='zipf_sw', n=20, **kwargs):
    return SparsePlayDataset(condition, n, feature_cache_dir=cache, **SMALL, **kwargs)


# ------------------------------------------------------------------------- model

def test_model_has_the_same_number_of_parameters_as_the_icdl_model():
    model = HoldingPlayEmbedder()
    assert sum(p.numel() for p in model.parameters()) == 446_496


def test_emb_is_the_image_on_its_own_and_out_depends_on_the_episode():
    torch.manual_seed(0)
    model = HoldingPlayEmbedder().eval()
    x = torch.randn(2, 12, 512)
    order = torch.randperm(12)
    logits, emb, out = model(x, return_output=True)
    _, emb_shuffled, out_shuffled = model(x[:, order], return_output=True)
    assert logits.shape == (2, 12, 32) and emb.shape == out.shape == (2, 12, 64)
    assert torch.allclose(emb[:, order], emb_shuffled, atol=1e-5)       # order does not matter
    assert not torch.allclose(out[:, order], out_shuffled, atol=1e-3)   # order matters
    assert torch.allclose(model.embed_items(x), emb, atol=1e-6)


def test_prior_is_uniform_before_statistics_then_uses_them():
    torch.manual_seed(0)
    model = HoldingPlayEmbedder().eval()
    emb = torch.randn(3, 6, 64)
    assert torch.allclose(model.sequence_prior(emb), torch.full((3, 6, 32), 1 / 32))

    freq = torch.tensor(generate_class_sequences('zipf', 1)['freq'], dtype=torch.float32)
    transition = torch.eye(32).roll(1, dims=1)                # object k is followed by k + 1
    centroids = 5.0 * torch.randn(32, 64)
    model.set_statistics(centroids, torch.ones(32, dtype=torch.bool), transition, freq, 0.5)
    emb[:, 2] = centroids[7]                                  # token 2 looks exactly like object 7
    prior = model.sequence_prior(emb)
    assert torch.allclose(prior.sum(-1), torch.ones(3, 6), atol=1e-5)
    assert torch.allclose(prior[:, 0], freq.expand(3, 32))    # first token: class frequencies
    assert (prior[:, 3].argmax(-1) == 8).all()                # after object 7 expect object 8
    model.use_prior = False
    assert torch.allclose(model.sequence_prior(emb), torch.full((3, 6, 32), 1 / 32))


def test_bayes_prior_is_evidence_times_prior_with_the_same_parameters():
    torch.manual_seed(0)
    model = HoldingPlayEmbedder(prior_mode='bayes', prior_floor=0.1).eval()
    assert sum(p.numel() for p in model.parameters()) == 446_496
    x = torch.randn(2, 6, 512)
    logits, emb, out = model(x, return_output=True)
    shift = logits - model.classifier(out)
    assert (shift.max(-1).values - shift.min(-1).values).abs().max() < 1e-4   # no statistics yet: no lean

    centroids = 5.0 * torch.randn(32, 64)
    transition = torch.eye(32).roll(1, dims=1)                # object k is followed by k + 1
    model.set_statistics(centroids, torch.ones(32, dtype=torch.bool), transition,
                         torch.full((32,), 1 / 32), 0.5)
    logits, emb, out = model(x, return_output=True)
    shift = logits - model.classifier(out)                    # what the prior adds to the scores
    prior = model.sequence_prior(emb)
    assert torch.allclose(shift, model.log_prior(prior), atol=1e-4)
    first = shift[:, 0]
    assert (first.max(-1).values - first.min(-1).values).abs().max() < 1e-4   # flat frequencies: no lean
    likely = prior[:, 1:].argmax(-1, keepdim=True)
    gap = shift[:, 1:].gather(-1, likely) - shift[:, 1:].min(-1, keepdim=True).values
    assert (gap > 3.0).all()                                  # followers start far ahead
    assert torch.isfinite(shift).all()                        # the floor rules nothing out


def test_prior_mode_none_means_no_explicit_prior():
    model = HoldingPlayEmbedder(prior_mode='none').eval()
    assert sum(p.numel() for p in model.parameters()) == 446_496
    model.set_statistics(5.0 * torch.randn(32, 64), torch.ones(32, dtype=torch.bool),
                         torch.eye(32).roll(1, dims=1), torch.full((32,), 1 / 32), 0.5)
    emb = torch.randn(2, 5, 64)
    assert torch.allclose(model.sequence_prior(emb), torch.full((2, 5, 32), 1 / 32))


def test_space_measures_separate_scale_from_shape():
    from training.sparse_trainer import space_measures
    g = torch.Generator().manual_seed(0)
    labels = torch.arange(8).repeat_interleave(50)
    x = 3.0 * torch.randn(8, 16, generator=g)[labels] + torch.randn(400, 16, generator=g)
    a, b = space_measures(x, labels, 8), space_measures(10.0 * x, labels, 8)
    assert b['total_var'] == pytest.approx(100.0 * a['total_var'], rel=1e-6)   # scale changes it
    assert b['separation'] == pytest.approx(a['separation'], rel=1e-6)         # shape does not
    assert b['eff_dim'] == pytest.approx(a['eff_dim'], rel=1e-6)
    assert a['separation'] > 5 and 1 <= a['eff_dim'] <= 16
    # every object counts equally: seeing one object five times as often changes nothing
    more = torch.cat([x] + [x[labels == 0]] * 4)
    more_labels = torch.cat([labels] + [labels[labels == 0]] * 4)
    c = space_measures(more, more_labels, 8)
    for key in a:
        assert c[key] == pytest.approx(a[key], rel=1e-6), key


def test_statistics_are_saved_with_the_model(tmp_path):
    model = HoldingPlayEmbedder()
    model.set_statistics(torch.randn(32, 64), torch.ones(32, dtype=torch.bool),
                         torch.full((32, 32), 1 / 32), torch.full((32,), 1 / 32), 0.25)
    torch.save(model.state_dict(), tmp_path / 'm.pt')
    other = HoldingPlayEmbedder()
    other.load_state_dict(torch.load(tmp_path / 'm.pt', weights_only=True))
    assert torch.equal(other.centroids, model.centroids) and float(other.temperature) == 0.25


# -------------------------------------------------------------------------- loss

def batch(n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, 32, generator=g, requires_grad=True)
    emb = torch.randn(n, 64, generator=g, requires_grad=True)
    truth = torch.randint(0, 32, (n,), generator=g)
    named = torch.rand(n, generator=g) < 0.2
    targets = torch.where(named, truth, torch.full_like(truth, -1))
    return logits, emb, targets, named.float(), named


def sw_statistics():
    out = generate_class_sequences('zipf_sw', 1, graph_seed=0)
    return out['transition'], out['freq']


@pytest.mark.parametrize('compensation', ['none', 'pull', 'weight', 'logit'])
def test_held_tokens_are_strictly_loss_free(compensation):
    logits, emb, targets, weights, named = batch()
    results = []
    for held_target in (-1, 5):                    # whatever a held token's target says
        loss_fn = HoldingAttractorLoss(compensation=compensation)
        loss_fn.set_statistics(*sw_statistics())
        t = torch.where(named, targets, torch.full_like(targets, held_target))
        loss, _ = loss_fn(logits, emb, t, weights)
        g_logits, g_emb = torch.autograd.grad(loss, [logits, emb])
        assert torch.all(g_logits[~named] == 0) and torch.all(g_emb[~named] == 0)
        assert g_logits[named].abs().sum() > 0
        results.append(float(loss.detach()))
    assert results[0] == results[1]


def test_no_named_token_means_zero_loss():
    logits, emb, targets, weights, _ = batch()
    loss, parts = HoldingAttractorLoss()(logits, emb, targets, torch.zeros_like(weights))
    assert float(loss.detach()) == 0.0 and parts['loss_cls'] == 0.0


def test_links_come_from_the_learned_transitions_not_from_the_condition():
    loss_fn = HoldingAttractorLoss()
    assert loss_fn.n_links() == 0
    for condition in ('uniform', 'zipf'):          # random order: nothing follows above chance
        out = generate_class_sequences(condition, 1, graph_seed=0)
        loss_fn.set_statistics(out['transition'], out['freq'])
        assert loss_fn.n_links() == 0
    loss_fn.set_statistics(*sw_statistics())
    assert 40 <= loss_fn.n_links() <= 64           # the graph has 64 edges


def test_attraction_has_a_gradient():
    logits, emb, targets, weights, named = batch()
    loss_fn = HoldingAttractorLoss(lambda1=0.0, lambda2=1.0)
    loss_fn.set_statistics(*sw_statistics())
    loss_fn(logits, emb, targets, weights)         # first call sets the running centres
    _, parts = loss_fn(logits, emb, targets, weights)
    assert parts['loss_attract'] > 0
    only_attract = HoldingAttractorLoss(lambda1=0.0, lambda2=1.0)
    only_attract.set_statistics(*sw_statistics())
    loss, _ = only_attract(logits.detach(), emb, targets, weights)
    assert torch.autograd.grad(loss, emb)[0][named].abs().sum() > 0


def test_compensation_changes_nothing_when_frequencies_are_equal():
    logits, emb, targets, weights, _ = batch()
    out = generate_class_sequences('uniform', 1)
    values = []
    for mode in ('none', 'weight', 'logit'):
        loss_fn = HoldingAttractorLoss(compensation=mode, lambda2=0.0)
        loss_fn.set_statistics(out['transition'], out['freq'])
        values.append(loss_fn(logits, emb, targets, weights)[1]['loss_cls'])
    assert values[0] == pytest.approx(values[1], rel=1e-5) == pytest.approx(values[2], rel=1e-5)


def test_only_the_icdl_pull_has_a_depth_term_and_logit_adjustment_adds_log_frequency():
    logits, emb, targets, weights, named = batch()
    transition, freq = sw_statistics()
    parts = {}
    for mode in ('none', 'pull', 'weight', 'logit'):
        loss_fn = HoldingAttractorLoss(compensation=mode, lambda2=0.0)
        loss_fn.set_statistics(transition, freq)
        loss_fn(logits, emb, targets, weights)             # first call sets the centres
        parts[mode] = loss_fn(logits, emb, targets, weights)[1]
    assert parts['pull']['loss_depth'] > 0
    assert all(parts[m]['loss_depth'] == 0 for m in ('none', 'weight', 'logit'))
    shifted = logits[named] + torch.log(torch.tensor(freq, dtype=torch.float32))
    by_hand = torch.nn.functional.cross_entropy(shifted, targets[named])
    assert parts['logit']['loss_cls'] == pytest.approx(float(by_hand), rel=1e-4)
    assert parts['weight']['loss_cls'] != pytest.approx(parts['none']['loss_cls'], rel=1e-3)


# ----------------------------------------------------------------------- dataset

def test_naming_rate_changes_the_names_and_nothing_else(fake_cache):
    a = dataset(fake_cache, naming_rate=0.10, sample_seed=3, graph_seed=3)
    b = dataset(fake_cache, naming_rate=0.30, sample_seed=3, graph_seed=3)
    assert torch.equal(a.class_seq, b.class_seq) and torch.equal(a.feat_row, b.feat_row)
    assert int(a.named.sum()) == 20 * 18 and int(b.named.sum()) == 20 * 54
    assert a.features().shape == (20, 180, 512)


def test_training_validation_and_test_images_do_not_overlap(fake_cache):
    train = dataset(fake_cache, images='train')
    val = dataset(fake_cache, images='val', sample_seed=1000)
    test = dataset(fake_cache, images='test', sample_seed=2000)
    train_images = set((train.feat_row % 50).unique().tolist())
    val_images = set((val.feat_row % 50).unique().tolist())
    assert train_images <= set(range(45)) and val_images <= set(range(45, 50))
    assert test.pool.shape[1] == 20 and train.pool.shape[1] == 300
    assert np.array_equal(train.transition, test.transition)        # same graph


def test_targets_weights_calibration_names_and_inheritance(fake_cache):
    ds = dataset(fake_cache, naming_rate=0.10, calibration_share=0.15, inherit_weight=0.5)
    targets, weights = ds.targets_and_weights()
    trained = ds.named & ~ds.calib
    assert ds.calib.sum() > 0 and not (ds.calib & ~ds.named).any()
    assert torch.equal(weights, trained.float())
    assert torch.equal(targets[trained], ds.class_seq[trained]) and (targets[~trained] == -1).all()
    assert (ds.named_labels()[~ds.named.numpy()] == -1).all()
    assert (ds.named_labels()[ds.calib.numpy()] >= 0).all()         # calibration names are known

    ds.set_inherited(np.full(ds.class_seq.shape, 4))                # try to relabel everything
    targets, weights = ds.targets_and_weights()
    assert torch.equal(targets[trained], ds.class_seq[trained])     # names win
    assert (targets[~ds.named] == 4).all() and (weights[~ds.named] == 0.5).all()
    assert (weights[ds.calib] == 0).all()                           # never trained on
    ds.clear_inherited()
    assert torch.equal(ds.targets_and_weights()[1], trained.float())


# ----------------------------------------------------------------------- trainer

def small_config(tmp_path, cache):
    with open(os.path.join(ROOT, 'config_sparse.yaml')) as f:
        cfg = yaml.safe_load(f)
    cfg['data'].update(n_train_episodes=24, n_val_episodes=8, n_test_episodes=8,
                       feature_cache_dir=cache, **SMALL)
    cfg['training'].update(epochs=6, batch_size=8, eval_every=2)
    cfg['holding'].update(warmup=2, consolidate_every=2)
    path = tmp_path / 'config_small.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


@pytest.mark.parametrize('extra', [[], ['--holding', 'off'], ['--holding', 'classifier'],
                                   ['--holding', 'anchors', '--hold_threshold', '0.7'],
                                   ['--naming_rate', '1.0', '--holding', 'off'],
                                   ['--hold_mode', 'backward', '--compensation', 'weight'],
                                   ['--prior_mode', 'bayes', '--compensation', 'logit'],
                                   ['--stats', 'oracle', '--no_prior', '--loss_space', 'item',
                                    '--compensation', 'pull']])
def test_a_small_run_finishes_and_writes_its_files(tmp_path, fake_cache, extra):
    from training.sparse_trainer import main
    out = tmp_path / 'runs'
    results = main(['--condition', 'zipf_sw', '--seed', '1', '--naming_rate', '0.3',
                    '--config', small_config(tmp_path, fake_cache),
                    '--output_dir', str(out), '--run_name', 'run'] + extra)
    for name in ('results.json', 'metrics.csv', 'model_final.pt', 'learned_stats.npz'):
        assert (out / 'run' / name).exists()
    saved = json.loads((out / 'run' / 'results.json').read_text())
    assert saved['n_parameters'] == 446_496
    for test in ('test_own', 'test_uniform', 'test_zipfsw'):
        assert 0.0 <= saved[test]['acc_all'] <= 1.0 and len(saved[test]['per_class_acc']) == 32
    assert saved['n_named'] == results['n_named']
    assert saved['ended_in_collapse'] in (True, False)
    assert 0.0 <= saved['val_final_all'] <= saved['val_best_all'] <= 1.0
    import csv as _csv
    log = list(_csv.DictReader(open(out / 'run' / 'metrics.csv')))
    assert [int(r['epoch']) for r in log] == [1, 2, 4, 6]            # eval_every = 2 here
    for column in ('train_acc', 'out_total_var', 'out_separation', 'out_eff_dim',
                   'emb_total_var', 'emb_separation', 'emb_eff_dim',
                   'alone_acc_all', 'alone_acc_frequent', 'alone_acc_rare'):
        assert all(float(r[column]) >= 0 for r in log), column
    for name in ('per_class_val.csv', 'per_class_alone.csv'):
        table = list(_csv.reader(open(out / 'run' / name)))
        assert len(table) == 5 and all(len(row) == 33 for row in table)   # header + 4 checks
    alone = saved['test_isolated']
    for reading in ('classifier', 'evidence', 'nearest_prototype'):
        assert 0.0 <= alone[reading]['share_frequent'] <= 1.0
        assert sum(alone[reading]['share_per_class']) == pytest.approx(1.0)
    for space in ('representation', 'representation_output'):
        assert -1.0 <= alone[space]['spread_rank_corr'] <= 1.0
        assert len(alone[space]['spread_per_class']) == 32
    if '--prior_mode' not in extra:
        assert alone['classifier']['per_class_acc'] == alone['evidence']['per_class_acc']
    if '--holding' not in extra:
        assert saved['n_calibration'] > 0 and saved['holding_report'] is not None
    if extra[:2] == ['--holding', 'off']:
        assert saved['n_calibration'] == 0 and saved['holding_report'] is None


def test_same_seed_gives_the_same_result(tmp_path, fake_cache):
    from training.sparse_trainer import main
    cfg = small_config(tmp_path, fake_cache)
    runs = [main(['--condition', 'uniform', '--seed', '2', '--config', cfg,
                  '--output_dir', str(tmp_path / f'r{i}'), '--run_name', 'run'])
            for i in range(2)]
    assert runs[0]['test_zipfsw']['per_class_acc'] == runs[1]['test_zipfsw']['per_class_acc']


def test_the_learner_never_looks_at_the_condition():
    """One identical learner: the model, the loss and the holding step must not branch
    on the training condition, and the trainer must only pass it to the datasets."""
    for path in ('model/holding_model.py', 'model/holding_loss.py', 'holding/consolidation.py'):
        code = open(os.path.join(ROOT, path)).read()
        assert 'condition ==' not in code and 'condition in' not in code, path
    trainer = open(os.path.join(ROOT, 'training/sparse_trainer.py')).read()
    assert 'condition ==' not in trainer and 'condition in' not in trainer
    uses = [line for line in trainer.splitlines() if 'args.condition' in line]
    allowed = ('SparsePlayDataset(', 'run_name', "'condition':", 'results')
    assert all(any(a in line for a in allowed) for line in uses), uses
