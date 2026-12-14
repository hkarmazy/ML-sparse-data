"""Trainer for sparse, delayed naming. One identical learner in every condition.

    python -m training.sparse_trainer --condition zipf_sw --seed 0
    python -m training.sparse_trainer --condition uniform --seed 0 --naming_rate 0.03
    python -m training.sparse_trainer --condition zipf_sw --seed 0 --holding off

What one run does
    1. Builds the episodes for the condition and marks which tokens are named.
    2. Each epoch: trains on named tokens (weight 1) and inherited tokens (weight
       inherit_weight). Held tokens are seen by the model but add nothing to the loss.
    3. After each epoch: recomputes the prototypes, the class frequencies and the
       transition matrix from what the learner has (names + its own embedding).
    4. Every `consolidate_every` epochs after the warm-up: held tokens that are close
       enough to a prototype, given the sequence, inherit that object's name.
    5. Trains for a fixed number of epochs. No early stopping and no choosing the best
       epoch, so no test or validation label influences which model is reported.
    6. Tests on new episodes made from the CIFAR test images.

The only things that differ between conditions are the episodes. The model, the loss
and the holding step never look at which condition they are in; this file only passes
the condition to the datasets.

Outputs in <output_dir>/<run_name>/: results.json, metrics.csv, model_final.pt,
learned_stats.npz.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sparse_play_dataset import SparsePlayDataset
from holding.consolidation import (classifier_pseudo_labels, inheritance_report,
                                   run_consolidation)
from model.holding_loss import HoldingAttractorLoss
from model.holding_model import HoldingPlayEmbedder

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLLAPSE_DROP = 0.10        # a fall of 10 points below the run's own best counts as a collapse
HOLDING_METHODS = ('prototype', 'anchors', 'classifier', 'off')


# ----------------------------------------------------------------------- arguments

def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Sparse-naming trainer (one learner, all conditions)')
    p.add_argument('--condition', required=True, choices=['uniform', 'zipf', 'sw', 'zipf_sw'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--config', default='config_sparse.yaml')
    p.add_argument('--output_dir', default='runs_sparse')
    p.add_argument('--run_name', default=None)
    p.add_argument('--variant', default=None,
                   help='label for this version of the learner, saved in results.json')
    p.add_argument('--feature_cache_dir', default=None)
    p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'auto'])
    p.add_argument('--threads', type=int, default=1, help='CPU threads for this run')
    # Everything below overrides config_sparse.yaml when given.
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--naming_rate', type=float, default=None, help='1.0 = every token named')
    p.add_argument('--naming_rule', choices=['handling', 'equal'], default=None)
    p.add_argument('--holding', choices=HOLDING_METHODS, default=None)
    p.add_argument('--hold_mode', choices=['both', 'backward', 'forward'], default=None)
    p.add_argument('--hold_threshold', type=float, default=None)
    p.add_argument('--context_power', type=float, default=None,
                   help='0 = held tokens are assigned without the sequence')
    p.add_argument('--consolidate_every', type=int, default=None)
    p.add_argument('--hold_warmup', type=int, default=None)
    p.add_argument('--inherit_weight', type=float, default=None)
    p.add_argument('--lambda1', type=float, default=None)
    p.add_argument('--lambda2', type=float, default=None)
    p.add_argument('--no_prior', action='store_true', help='ablation: uniform prior')
    p.add_argument('--compensation', choices=['none', 'pull', 'weight', 'logit'], default=None,
                   help="how the loss makes up for rarity: none (default), pull (ICDL depth), "
                        "weight, or logit adjustment")
    p.add_argument('--prior_mode', choices=['none', 'input', 'bayes'], default=None,
                   help="no explicit prior, the prior as extra inputs (ICDL), or as a "
                        "probability multiplying the evidence")
    p.add_argument('--loss_space', choices=['output', 'item'], default=None,
                   help="where L_depth and L_attract act: 'output' (as in ICDL) or 'item' (emb)")
    p.add_argument('--stats', choices=['learned', 'oracle'], default='learned',
                   help="'oracle' gives the learner the true frequencies and transitions")
    p.add_argument('--graph_seed', type=int, default=None, help='default: same as --seed')
    p.add_argument('--shuffle_graph', action='store_true',
                   help='control: permute the small-world graph\'s node labels (same graph for every dataset)')
    p.add_argument('--head', choices=['linear', 'landscape'], default='linear',
                   help="Study C: 'landscape' makes the classifier a landscape of valleys")
    p.add_argument('--flow_steps', type=int, default=0, help='Study C: downhill steps before classifying')
    p.add_argument('--flow_noise', type=float, default=0.1, help='Study C: noise of the flow while training')
    p.add_argument('--depth', choices=['learned', 'tied'], default='learned',
                   help="Study C: 'tied' sets each valley's depth to log of the learner's own frequency estimate")
    p.add_argument('--normalise_out', action='store_true',
                   help='Study C: fix the scale of the points the landscape reads')
    return p.parse_args(argv)


def load_config(args) -> dict:
    path = args.config if os.path.isabs(args.config) else os.path.join(REPO_ROOT, args.config)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    overrides = [
        ('training', 'epochs', args.epochs), ('naming', 'rate', args.naming_rate),
        ('naming', 'rule', args.naming_rule), ('holding', 'method', args.holding),
        ('holding', 'mode', args.hold_mode), ('holding', 'threshold', args.hold_threshold),
        ('holding', 'context_power', args.context_power),
        ('holding', 'consolidate_every', args.consolidate_every),
        ('holding', 'warmup', args.hold_warmup),
        ('holding', 'inherit_weight', args.inherit_weight),
        ('loss', 'lambda1', args.lambda1), ('loss', 'lambda2', args.lambda2),
        ('loss', 'space', args.loss_space), ('loss', 'compensation', args.compensation),
        ('model', 'prior_mode', args.prior_mode),
        ('data', 'feature_cache_dir', args.feature_cache_dir),
    ]
    for section, key, value in overrides:
        if value is not None:
            cfg[section][key] = value
    return cfg


# ---------------------------------------------------------------------- evaluation

def accuracy_summary(correct: torch.Tensor, total: torch.Tensor, rare_threshold: int) -> dict:
    """Accuracy over all tokens, and separately for frequent and rare objects.

    Frequent = class index < rare_threshold, rare = the rest (the same objects in every
    condition). acc_* counts every token equally; acc_*_macro counts every object equally.
    """
    per_class = (correct / total.clamp(min=1)).numpy()
    seen = (total > 0).numpy()
    fr, ra = slice(0, rare_threshold), slice(rare_threshold, None)

    def macro(s):
        return float(per_class[s][seen[s]].mean()) if seen[s].any() else float('nan')

    return {
        'acc_all': float(correct.sum() / total.sum().clamp(min=1)),
        'acc_frequent': float(correct[fr].sum() / total[fr].sum().clamp(min=1)),
        'acc_rare': float(correct[ra].sum() / total[ra].sum().clamp(min=1)),
        'acc_all_macro': macro(slice(None)),
        'acc_frequent_macro': macro(fr),
        'acc_rare_macro': macro(ra),
        'per_class_acc': per_class.tolist(),
    }


def space_measures(x: torch.Tensor, labels: torch.Tensor, n_classes: int) -> dict:
    """Size and shape of a cloud of embeddings x [N, D] whose objects are labels [N].

    Every object counts equally, however many tokens it has, so the measures can be
    compared between conditions with different object frequencies.

        total_var    how much room the whole cloud takes (depends on the scale of the space)
        separation   spread between objects / spread within objects (no units)
        eff_dim      how many directions the cloud really uses (participation ratio)
    """
    x = x.double()
    D = x.shape[1]
    means, within, cov_sum = [], [], torch.zeros(D, D, dtype=torch.double)
    for c in range(n_classes):
        xc = x[labels == c]
        if len(xc) < 2:
            continue
        d = xc - xc.mean(0)
        cov = d.T @ d / len(xc)
        means.append(xc.mean(0))
        within.append(torch.trace(cov))
        cov_sum += cov
    if len(means) < 2:
        return {'total_var': float('nan'), 'separation': float('nan'), 'eff_dim': float('nan')}
    means = torch.stack(means)
    dm = means - means.mean(0)
    between_cov = dm.T @ dm / len(means)
    within_var, between_var = torch.stack(within).mean(), torch.trace(between_cov)
    eig = torch.linalg.eigvalsh(cov_sum / len(means) + between_cov).clamp(min=0)
    return {'total_var': float(within_var + between_var),
            'separation': float(between_var / within_var.clamp(min=1e-12)),
            'eff_dim': float(eig.sum() ** 2 / (eig ** 2).sum().clamp(min=1e-30))}


@torch.no_grad()
def evaluate_alone(model, pool: torch.Tensor, device, rare_threshold: int) -> dict:
    """Accuracy on single images, with no episode around them. pool: [C, N, F]."""
    model.eval()
    C, N, Fdim = pool.shape
    labels = torch.arange(C).repeat_interleave(N)
    logits, _ = model(pool.reshape(C * N, 1, Fdim).to(device))
    pred = logits[:, 0].argmax(-1).cpu()
    correct = torch.bincount(labels[pred == labels], minlength=C).float()
    return accuracy_summary(correct, torch.full((C,), float(N)), rare_threshold)


@torch.no_grad()
def evaluate(model, ds, device, rare_threshold: int, batch_size: int = 128,
             spaces: bool = False) -> dict:
    """Current-token accuracy on every token of a dataset (scored against the truth).

    With spaces=True also describes the two embedding spaces on these tokens:
    'space_output' (the ICDL embedding, each image in its episode) and 'space_item'
    (emb, each image on its own). See space_measures().
    """
    model.eval()
    C = model.n_classes
    correct, total = torch.zeros(C), torch.zeros(C)
    kept = {'out': [], 'emb': [], 'truth': []}
    for idx in ds.batches(batch_size):
        logits, emb, out = model(ds.features(idx).to(device), return_output=True)
        pred, truth = logits.argmax(-1).cpu().reshape(-1), ds.class_seq[idx].reshape(-1)
        total += torch.bincount(truth, minlength=C)
        correct += torch.bincount(truth[pred == truth], minlength=C)
        if spaces:
            kept['out'].append(out.cpu().reshape(-1, out.shape[-1]))
            kept['emb'].append(emb.cpu().reshape(-1, emb.shape[-1]))
            kept['truth'].append(truth)
    result = accuracy_summary(correct, total, rare_threshold)
    if spaces:
        truth = torch.cat(kept['truth'])
        result['space_output'] = space_measures(torch.cat(kept['out']), truth, C)
        result['space_item'] = space_measures(torch.cat(kept['emb']), truth, C)
    return result


def effective_dimensionality(x: torch.Tensor) -> float:
    """PCA participation ratio, as in the ICDL trainer."""
    x = x.double() - x.double().mean(0, keepdim=True)
    eig = torch.linalg.svdvals(x) ** 2 / max(len(x) - 1, 1)
    eig = eig[eig > 1e-12]
    return float(eig.sum() ** 2 / (eig ** 2).sum()) if len(eig) else float('nan')


def rank_correlation(x, y) -> float:
    """Spearman correlation of two sequences."""
    rx = np.argsort(np.argsort(np.asarray(x)))
    ry = np.argsort(np.argsort(np.asarray(y)))
    return float(np.corrcoef(rx, ry)[0, 1])


@torch.no_grad()
def evaluate_isolated(model, pool: torch.Tensor, device, rare_threshold: int) -> dict:
    """Test images one at a time, with no episode around them.

    Three ways of reading the answer, each with accuracy and with the share of all
    answers that name a frequent object. The images are balanced (the same number per
    object), so a learner with no lean toward frequent objects gives them the share
    rare_threshold / n_classes.
        classifier         the model's answer. With nothing before the image, its prior
                           is the learned class frequencies.
        evidence           the scores without any prior: only what the image shows.
                           (The same as classifier when prior_mode is 'input'.)
        nearest_prototype  the nearest learned prototype in emb.

    Also describes the two embedding spaces. spread_per_class is each object's spread
    divided by the spread between objects (no units). spread_rank_corr is its rank
    correlation with the object's index: positive means objects later in the list (the
    rare ones under Zipf) are more spread out, so frequent objects sit in tighter,
    deeper clusters.
    """
    model.eval()
    C, N, Fdim = pool.shape
    labels = torch.arange(C).repeat_interleave(N)
    logits, emb, out = model(pool.reshape(C * N, 1, Fdim).to(device), return_output=True)
    evidence = model.classifier(out)[:, 0].cpu()
    logits, emb, out = logits[:, 0].cpu(), emb[:, 0].cpu(), out[:, 0].cpu()

    def summary(pred):
        correct = torch.bincount(labels[pred == labels], minlength=C).float()
        s = accuracy_summary(correct, torch.full((C,), float(N)), rare_threshold)
        share = torch.bincount(pred, minlength=C).float() / len(pred)
        s['share_frequent'] = float(share[:rare_threshold].sum())
        s['share_per_class'] = share.tolist()
        return s

    result = {'classifier': summary(logits.argmax(-1)), 'evidence': summary(evidence.argmax(-1)),
              'fair_share_frequent': rare_threshold / C}
    dists = torch.cdist(emb, model.centroids.cpu())
    dists = dists + (~model.initialized.cpu()).float().unsqueeze(0) * 1e9
    result['nearest_prototype'] = summary(dists.argmin(-1))

    def describe(x):
        by_class = x.reshape(C, N, -1)
        means = by_class.mean(1)
        within = (by_class - means.unsqueeze(1)).pow(2).sum(-1).mean(1)      # [C]
        between = (means - means.mean(0, keepdim=True)).pow(2).sum(-1).mean()
        spread = within / between.clamp(min=1e-12)
        return {'within_var': float(within.mean()), 'between_var': float(between),
                'separation': float(between / within.mean().clamp(min=1e-12)),   # scale-free
                'total_var': float(x.var(0, unbiased=True).sum()),
                'eff_dim': effective_dimensionality(x),
                'within_var_per_class': within.tolist(),
                'spread_per_class': spread.tolist(),
                'spread_frequent': float(spread[:rare_threshold].mean()),
                'spread_rare': float(spread[rare_threshold:].mean()),
                'spread_rank_corr': rank_correlation(np.arange(C), spread.numpy())}

    result['representation'] = describe(emb)            # the image on its own (emb)
    result['representation_output'] = describe(out)     # the ICDL embedding (before the classifier)
    return result


# ------------------------------------------------------------------- consolidation

@torch.no_grad()
def embed_all(model, ds, device, batch_size: int = 256) -> np.ndarray:
    """Projection-MLP embedding of every token of a dataset, [E, T, D]."""
    model.eval()
    parts = [model.embed_items(ds.features(idx).to(device)).cpu()
             for idx in ds.batches(batch_size)]
    return torch.cat(parts).numpy()


@torch.no_grad()
def predict_all(model, ds, device, batch_size: int = 128) -> np.ndarray:
    """The model's class probabilities for every token of a dataset, [E, T, C]."""
    model.eval()
    parts = [torch.softmax(model(ds.features(idx).to(device))[0], -1).cpu()
             for idx in ds.batches(batch_size)]
    return torch.cat(parts).numpy()


def statistics_error(freq_hat, transition_hat, freq, transition) -> dict:
    """How far the learned statistics are from the true ones (0 = identical, 1 = disjoint)."""
    f_err = 0.5 * np.abs(freq_hat - freq).sum()
    t_err = (freq * 0.5 * np.abs(transition_hat - transition).sum(axis=1)).sum()
    return {'freq_error': float(f_err), 'transition_error': float(t_err)}


def consolidation_step(model, loss_fn, train_ds, hcfg: dict, stats: str, device,
                       assign: bool) -> dict:
    """Refresh the learner's statistics and, if `assign`, let held tokens inherit names.

    The learner's knowledge of labels is train_ds.named_labels(): the name where a token
    is named and -1 everywhere else. The true labels of held tokens are used only to
    score the inherited labels for the log.
    """
    emb = embed_all(model, train_ds, device)
    named = train_ds.named.numpy()
    labels = train_ds.named_labels()
    method = hcfg['method']
    by_similarity = assign and method in ('prototype', 'anchors')
    res = run_consolidation(
        emb, named, labels, n_classes=model.n_classes, calib=train_ds.calib.numpy(),
        rule=method if by_similarity else 'prototype', mode=hcfg['mode'],
        threshold=hcfg['threshold'], context_power=hcfg['context_power'],
        assign=by_similarity)
    if assign and method == 'classifier':
        res.update(classifier_pseudo_labels(predict_all(model, train_ds, device), named,
                                            hcfg['classifier_threshold']))

    if stats == 'oracle':
        freq, transition = train_ds.freq, train_ds.transition
    else:
        freq, transition = res['freq_hat'], res['transition_hat']
    model.set_statistics(res['centroids'], res['initialized'], transition, freq,
                         res['temperature'])
    loss_fn.set_statistics(transition, freq)

    info = {'temperature': float(res['temperature']), 'n_links': loss_fn.n_links(),
            'freq_hat': res['freq_hat'], 'transition_hat': res['transition_hat'],
            'centroids': res['centroids']}
    info.update(statistics_error(res['freq_hat'], res['transition_hat'],
                                 train_ds.freq, train_ds.transition))
    if assign and method != 'off':
        train_ds.set_inherited(res['pseudo'])
        info['report'] = inheritance_report(res, train_ds.class_seq.numpy(), named,
                                            model.n_classes)
    return info


# ------------------------------------------------------------------------- training

def train_one_epoch(model, loss_fn, optimizer, train_ds, batch_size, device, generator,
                    loss_space: str = 'output'):
    model.train()
    sums = {'loss': 0.0, 'loss_cls': 0.0, 'loss_depth': 0.0, 'loss_attract': 0.0,
            'surprise': 0.0}
    n_batches, n_right, n_trained = 0, 0.0, 0.0
    for idx in train_ds.batches(batch_size, shuffle=True, generator=generator):
        features = train_ds.features(idx).to(device)
        targets, weights = train_ds.targets_and_weights(idx)
        targets, weights = targets.to(device), weights.to(device)
        logits, emb, out = model(features, return_output=True)
        space = out if loss_space == 'output' else emb
        loss, parts = loss_fn(logits.reshape(-1, logits.shape[-1]),
                              space.reshape(-1, space.shape[-1]),
                              targets.reshape(-1), weights.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        sums['loss'] += float(loss.detach())
        for k, v in parts.items():
            sums[k] += v
        n_batches += 1
        trained = weights > 0
        n_right += float((logits.detach().argmax(-1)[trained] == targets[trained]).sum())
        n_trained += float(trained.sum())
    means = {k: v / max(n_batches, 1) for k, v in sums.items()}
    means['train_acc'] = n_right / max(n_trained, 1.0)     # on the tokens trained on
    return means


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _rare_mean(values, rare_threshold):
    v = np.asarray(values, dtype=float)[rare_threshold:]
    return float(np.nanmean(v)) if np.isfinite(v).any() else float('nan')


def main(argv=None) -> dict:
    args = parse_args(argv)
    cfg = load_config(args)
    dcfg, ncfg, mcfg, tcfg = cfg['data'], cfg['naming'], cfg['model'], cfg['training']
    lcfg, hcfg = cfg['loss'], cfg['holding']
    rare_threshold = cfg['evaluation']['rare_rank_threshold']
    n_classes = dcfg['n_classes']

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == 'auto':
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    variant = args.variant or hcfg['method']
    run_name = args.run_name or (f"{args.condition}_r{int(round(100 * ncfg['rate'])):03d}"
                                 f"_{variant}_s{args.seed}")
    run_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # ---- data: one graph seed for every dataset of this run
    graph_seed = args.seed if args.graph_seed is None else args.graph_seed
    common = dict(n_classes=n_classes, episode_len=dcfg['episode_len'],
                  zipf_alpha=dcfg['zipf_alpha'], sw_beta=dcfg['sw_beta'],
                  graph_seed=graph_seed, feature_cache_dir=dcfg['feature_cache_dir'],
                  images_per_class=dcfg['images_per_class'], val_images=dcfg['val_images'],
                  shuffle_graph=args.shuffle_graph)
    # Only the prototype rule needs calibration names; every other learner trains on all names.
    calibration_share = hcfg['calibration_share'] if hcfg['method'] == 'prototype' else 0.0
    train_ds = SparsePlayDataset(args.condition, dcfg['n_train_episodes'], images='train',
                                 naming_rate=ncfg['rate'], naming_rule=ncfg['rule'],
                                 sample_seed=args.seed,
                                 inherit_weight=hcfg['inherit_weight'],
                                 calibration_share=calibration_share, **common)
    val_ds = SparsePlayDataset(args.condition, dcfg['n_val_episodes'], images='val',
                               sample_seed=args.seed + 1000, **common)
    tests = {
        'test_own': SparsePlayDataset(args.condition, dcfg['n_test_episodes'],
                                      images='test', sample_seed=args.seed + 2000, **common),
        'test_uniform': SparsePlayDataset('uniform', dcfg['n_test_episodes'],
                                          images='test', sample_seed=args.seed + 3000, **common),
        'test_zipfsw': SparsePlayDataset('zipf_sw', dcfg['n_test_episodes'],
                                         images='test', sample_seed=args.seed + 4000, **common),
    }
    naming = train_ds.summary()

    # ---- the learner: the same for every condition
    model = HoldingPlayEmbedder(
        n_classes=n_classes, embed_dim=mcfg['embed_dim'], hidden=mcfg['hidden_dim'],
        feature_dim=mcfg['feature_dim'], projection_hidden=mcfg['projection_hidden'],
        context_window=mcfg['context_window'], use_prior=not args.no_prior,
        prior_mode=mcfg['prior_mode'], prior_floor=mcfg['prior_floor'],
        head=args.head, flow_steps=args.flow_steps, flow_noise=args.flow_noise,
        normalise_out=args.normalise_out, depth_mode=args.depth).to(device)
    loss_fn = HoldingAttractorLoss(
        n_classes=n_classes, embed_dim=mcfg['embed_dim'], lambda1=lcfg['lambda1'],
        lambda2=lcfg['lambda2'], alpha_loss=lcfg['alpha_loss'],
        beta_surprise=lcfg['beta_surprise'], ema_decay=lcfg['ema_decay'],
        edge_threshold=lcfg['edge_threshold'], compensation=lcfg['compensation']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg['lr'])
    generator = torch.Generator().manual_seed(args.seed)

    print(f"[run] {run_name} | device {device} | graph seed {train_ds.graph_seed_used} | "
          f"named {int(train_ds.named.sum())}/{train_ds.named.numel()} tokens "
          f"({int(train_ds.calib.sum())} for calibration) | "
          f"holding {hcfg['method']} | prior {mcfg['prior_mode']} | "
          f"compensation {lcfg['compensation']} | stats {args.stats}", flush=True)

    fields = ['epoch', 'loss', 'loss_cls', 'loss_depth', 'loss_attract', 'surprise',
              'train_acc', 'out_total_var', 'out_separation', 'out_eff_dim',
              'emb_total_var', 'emb_separation', 'emb_eff_dim',
              'alone_acc_all', 'alone_acc_frequent', 'alone_acc_rare',
              'val_acc_all', 'val_acc_frequent', 'val_acc_rare', 'val_acc_rare_macro',
              'n_inherited', 'inh_precision', 'inh_coverage', 'inh_precision_rare',
              'inh_coverage_rare', 'freq_error', 'transition_error', 'temperature',
              'n_links', 'seconds']
    csv_file = open(os.path.join(run_dir, 'metrics.csv'), 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()
    # Accuracy of every object at every check: inside validation episodes, and alone
    class_files = {name: open(os.path.join(run_dir, f'per_class_{name}.csv'), 'w', newline='')
                   for name in ('val', 'alone')}
    class_writers = {name: csv.writer(f) for name, f in class_files.items()}
    for w in class_writers.values():
        w.writerow(['epoch'] + [f'object_{c}' for c in range(n_classes)])
    # The held-out training images, each shown by itself
    alone_pool = val_ds.pool[:, torch.as_tensor(val_ds.allowed_rows)]

    # ---- statistics before any training (prototypes from the untrained embedding)
    info = consolidation_step(model, loss_fn, train_ds, hcfg, args.stats, device, assign=False)
    last_report, n_consolidations = None, 0
    val_best, val_last = 0.0, 0.0
    start = time.time()
    epochs = tcfg['epochs']

    for epoch in range(1, epochs + 1):
        parts = train_one_epoch(model, loss_fn, optimizer, train_ds, tcfg['batch_size'],
                                device, generator, lcfg['space'])
        assign = (hcfg['method'] != 'off' and epoch >= hcfg['warmup']
                  and (epoch - hcfg['warmup']) % hcfg['consolidate_every'] == 0)
        info = consolidation_step(model, loss_fn, train_ds, hcfg, args.stats, device, assign)
        if 'report' in info:
            last_report = info['report']
            n_consolidations += 1

        if epoch % tcfg['eval_every'] == 0 or epoch in (1, epochs):
            val = evaluate(model, val_ds, device, rare_threshold, spaces=True)
            val_last = val['acc_all']
            val_best = max(val_best, val_last)
            alone = evaluate_alone(model, alone_pool, device, rare_threshold)
            class_writers['val'].writerow([epoch] + [f"{a:.4f}" for a in val['per_class_acc']])
            class_writers['alone'].writerow([epoch] + [f"{a:.4f}" for a in alone['per_class_acc']])
            rep = last_report or {}
            so, si = val['space_output'], val['space_item']
            row = {'epoch': epoch, **{k: f"{v:.5f}" for k, v in parts.items()},
                   'out_total_var': f"{so['total_var']:.5g}",
                   'out_separation': f"{so['separation']:.4f}",
                   'out_eff_dim': f"{so['eff_dim']:.3f}",
                   'emb_total_var': f"{si['total_var']:.5g}",
                   'emb_separation': f"{si['separation']:.4f}",
                   'emb_eff_dim': f"{si['eff_dim']:.3f}",
                   'alone_acc_all': f"{alone['acc_all']:.4f}",
                   'alone_acc_frequent': f"{alone['acc_frequent']:.4f}",
                   'alone_acc_rare': f"{alone['acc_rare']:.4f}",
                   'val_acc_all': f"{val['acc_all']:.4f}",
                   'val_acc_frequent': f"{val['acc_frequent']:.4f}",
                   'val_acc_rare': f"{val['acc_rare']:.4f}",
                   'val_acc_rare_macro': f"{val['acc_rare_macro']:.4f}",
                   'n_inherited': rep.get('n_inherited', 0),
                   'inh_precision': f"{rep.get('precision', float('nan')):.4f}",
                   'inh_coverage': f"{rep.get('coverage', 0.0):.4f}",
                   'inh_precision_rare': (f"{_rare_mean(rep['precision_per_class'], rare_threshold):.4f}"
                                          if rep else 'nan'),
                   'inh_coverage_rare': (f"{_rare_mean(rep['coverage_per_class'], rare_threshold):.4f}"
                                         if rep else '0.0000'),
                   'freq_error': f"{info['freq_error']:.4f}",
                   'transition_error': f"{info['transition_error']:.4f}",
                   'temperature': f"{info['temperature']:.5f}",
                   'n_links': info['n_links'], 'seconds': f"{time.time() - start:.1f}"}
            writer.writerow(row)
            csv_file.flush()
            if epoch % (10 * tcfg['eval_every']) == 0 or epoch in (1, epochs):
                print(f"  epoch {epoch:4d}/{epochs} | loss {parts['loss']:.3f} | "
                      f"val all {val['acc_all']:.3f} rare {val['acc_rare']:.3f} | "
                      f"inherited {row['n_inherited']} (precision {row['inh_precision']}) | "
                      f"{time.time() - start:.0f}s", flush=True)
    csv_file.close()
    for f in class_files.values():
        f.close()

    # ---- final tests, with the model as it is after the last epoch
    results = {
        'run_name': run_name, 'condition': args.condition, 'seed': args.seed,
        'variant': variant,
        'naming_rate': ncfg['rate'], 'naming_rule': ncfg['rule'],
        'holding': hcfg['method'], 'hold_mode': hcfg['mode'],
        'hold_threshold': hcfg['threshold'], 'context_power': hcfg['context_power'],
        'consolidate_every': hcfg['consolidate_every'], 'hold_warmup': hcfg['warmup'],
        'inherit_weight': hcfg['inherit_weight'], 'lambda1': lcfg['lambda1'],
        'lambda2': lcfg['lambda2'], 'loss_space': lcfg['space'],
        'compensation': lcfg['compensation'], 'prior_mode': mcfg['prior_mode'],
        'use_prior': bool(model.use_prior), 'stats': args.stats,
        'n_calibration': int(train_ds.calib.sum()),
        'epochs': epochs, 'graph_seed_used': train_ds.graph_seed_used,
        'shuffle_graph': bool(args.shuffle_graph),
        'head': args.head, 'flow_steps': args.flow_steps, 'flow_noise': args.flow_noise,
        'normalise_out': bool(args.normalise_out), 'depth_mode': args.depth,
        'rare_rank_threshold': rare_threshold,
        'n_named': int(train_ds.named.sum()), 'n_tokens': int(train_ds.named.numel()),
        'n_parameters': sum(p.numel() for p in model.parameters()),
        'naming': naming,
        'val': evaluate(model, val_ds, device, rare_threshold),
        # Flag: the run ends more than 10 points below its own best validation accuracy
        'val_best_all': val_best, 'val_final_all': val_last,
        'ended_in_collapse': bool(val_best - val_last > COLLAPSE_DROP),
        'test_isolated': evaluate_isolated(model, tests['test_own'].pool, device, rare_threshold),
        'holding_report': last_report, 'n_consolidations': n_consolidations,
        'statistics': {k: info[k] for k in ('freq_error', 'transition_error',
                                            'temperature', 'n_links')},
        'seconds': time.time() - start,
    }
    for name, ds in tests.items():
        results[name] = evaluate(model, ds, device, rare_threshold)
    with open(os.path.join(run_dir, 'results.json'), 'w') as f:
        json.dump(_jsonable(results), f, indent=2)
    torch.save(model.state_dict(), os.path.join(run_dir, 'model_final.pt'))
    np.savez(os.path.join(run_dir, 'learned_stats.npz'), centroids=info['centroids'],
             freq_hat=info['freq_hat'], transition_hat=info['transition_hat'],
             freq_true=train_ds.freq, transition_true=train_ds.transition)

    z, u = results['test_zipfsw'], results['test_uniform']
    print(f"[done] {run_name} | zipf_sw test: frequent {z['acc_frequent']:.3f} rare "
          f"{z['acc_rare']:.3f} | uniform test: frequent {u['acc_frequent']:.3f} rare "
          f"{u['acc_rare']:.3f} | {results['seconds']:.0f}s", flush=True)
    return results


if __name__ == '__main__':
    main()
