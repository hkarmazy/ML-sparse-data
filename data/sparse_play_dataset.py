"""Play episodes with sparse naming (torch Dataset).

One dataset holds, for every token of every episode:
    class_seq   the object that is in view              (the truth; used for scoring only)
    named       True if the object's name was heard     (the only labels the learner gets)
    pseudo      a label inherited at consolidation, or -1

What the learner is trained on comes from targets_and_weights():
    named token      target = its name            weight 1
    calibration name target = -1                  weight 0   (named, but never trained on)
    inherited token  target = the inherited label weight inherit_weight
    held token       target = -1                  weight 0   (no loss at all)

Calibration names are a share of the named tokens set aside so the holding step can
check how far similarity can be trusted (see holding/consolidation.py). Their names are
known to the learner (they are anchors), but they never enter the loss.

Which images
    images='train'  the first 450 of each object's 500 CIFAR training images (6 versions each)
    images='val'    the other 50 training images (6 versions each); never trained on
    images='test'   the 100 CIFAR test images of each object

Everything is fixed by (condition, graph_seed, sample_seed). The naming rate changes only
which tokens are named: the episodes and the images stay exactly the same.

Check the real feature cache:   python -m data.sparse_play_dataset
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import Dataset

from data.episode_sequences import generate_class_sequences
from data.naming_schedule import make_naming_mask, naming_summary

IMAGE_SETS = ('train', 'val', 'test')
_STACKED = {}     # (cache file, n_classes) -> [C, N, F]; loaded once per process


def load_feature_pools(split: str, cache_dir: str) -> dict:
    """dict rank -> [N, 512] from <cache_dir>/<split>_features.pt.

    If the file is missing, falls back to data.cifar_features.extract_features, which
    downloads CIFAR-100 and extracts the features (the augmented versions will then
    differ from the ICDL ones, so copy the ICDL cache instead whenever you can).
    """
    path = os.path.join(cache_dir, f'{split}_features.pt')
    if os.path.exists(path):
        return torch.load(path, map_location='cpu', weights_only=True)
    from data.cifar_features import extract_features
    return extract_features(split=split, cache_dir=cache_dir)


class SparsePlayDataset(Dataset):
    """Episodes of image features with a naming mask.

    Args:
        condition: 'uniform', 'zipf', 'sw' or 'zipf_sw'.
        n_episodes: number of episodes.
        images: 'train', 'val' or 'test' (see module docstring).
        naming_rate: share of tokens that are named (1.0 = every token).
        naming_rule: 'handling' (toy play) or 'equal' (same number of names per object).
        graph_seed: seed of the small-world graph. Use the same value for the training,
            validation and test datasets of a run, and for all four conditions.
        sample_seed: seed for the episodes, the images and the naming.
        inherit_weight: loss weight of an inherited token.
        calibration_share: share of the named tokens set aside as calibration names.
        images_per_class, val_images: layout of the training cache (500 and 50 for CIFAR).
        shuffle_graph: permute the small-world graph's node labels (a control; see
            data.episode_sequences.sw_graph). Use the same value for every dataset of a run.
    """

    def __init__(self, condition: str, n_episodes: int, images: str = 'train',
                 naming_rate: float = 1.0, naming_rule: str = 'handling',
                 n_classes: int = 32, episode_len: int = 180, zipf_alpha: float = 1.8,
                 sw_beta: float = 0.15, graph_seed: int = 0, sample_seed: int = 0,
                 feature_cache_dir: str = 'data/cifar_cache', inherit_weight: float = 0.5,
                 calibration_share: float = 0.0,
                 images_per_class: int = 500, val_images: int = 50,
                 shuffle_graph: bool = False):
        if images not in IMAGE_SETS:
            raise ValueError(f"images must be one of {IMAGE_SETS}")
        self.condition = condition
        self.images = images
        self.n_classes = n_classes
        self.naming_rate = naming_rate
        self.inherit_weight = inherit_weight

        out = generate_class_sequences(condition, n_episodes, episode_len, n_classes,
                                       zipf_alpha, sw_beta, graph_seed, sample_seed,
                                       shuffle_nodes=shuffle_graph)
        seqs = out['sequences']
        self.freq = out['freq']                      # true class frequencies
        self.transition = out['transition']          # true transition matrix
        self.graph_seed_used = out['graph_seed_used']

        split = 'test' if images == 'test' else 'train'
        key = (os.path.abspath(os.path.join(feature_cache_dir, f'{split}_features.pt')), n_classes)
        if key not in _STACKED:
            pools = load_feature_pools(split, feature_cache_dir)
            sizes = {int(pools[c].shape[0]) for c in range(n_classes)}
            if len(sizes) != 1:
                raise ValueError(f"Classes have different numbers of features: {sorted(sizes)}")
            _STACKED[key] = torch.stack([pools[c] for c in range(n_classes)]).float()
        self.pool = _STACKED[key]                                     # [C, N, F]
        n_rows = self.pool.shape[1]
        rows = np.arange(n_rows)
        if images == 'test':
            allowed = rows
        else:
            if n_rows % images_per_class != 0:
                raise ValueError(f"{n_rows} training features per class is not a multiple "
                                 f"of images_per_class={images_per_class}")
            is_val = (rows % images_per_class) >= images_per_class - val_images
            allowed = rows[is_val] if images == 'val' else rows[~is_val]
        self.allowed_rows = allowed

        rng = np.random.RandomState(sample_seed + 7919)
        picks = allowed[rng.randint(0, len(allowed), size=seqs.shape)]
        named = make_naming_mask(seqs, naming_rate, seed=sample_seed + 104729,
                                 rule=naming_rule)

        calib = np.zeros(named.shape, dtype=bool)
        if calibration_share > 0:
            rng_c = np.random.RandomState(sample_seed + 15485863)
            where = np.flatnonzero(named.ravel())
            cls = seqs.ravel()[where]
            take = rng_c.random_sample(len(where)) < calibration_share
            for c in range(n_classes):          # every object keeps a name to train on
                members = np.flatnonzero(cls == c)
                if len(members) and take[members].all():
                    take[members[0]] = False
            calib.ravel()[where[take]] = True

        self.class_seq = torch.from_numpy(seqs)                       # [E, T]
        self.feat_row = torch.from_numpy(picks.astype(np.int64))      # [E, T]
        self.named = torch.from_numpy(named)                          # [E, T] bool
        self.calib = torch.from_numpy(calib)                          # [E, T] bool, subset of named
        self.pseudo = torch.full(seqs.shape, -1, dtype=torch.long)    # [E, T]

    # ------------------------------------------------------------------ access

    def __len__(self) -> int:
        return self.class_seq.shape[0]

    def features(self, idx=None) -> torch.Tensor:
        """Image features [n, T, F] for the episodes in idx (all episodes if None)."""
        if idx is None:
            idx = torch.arange(len(self))
        return self.pool[self.class_seq[idx], self.feat_row[idx]]

    def targets_and_weights(self, idx=None):
        """What the learner is trained on: targets [n, T] (-1 = held), weights [n, T]."""
        if idx is None:
            idx = torch.arange(len(self))
        named, pseudo = self.named[idx], self.pseudo[idx]
        trained = named & ~self.calib[idx]
        inherited = (pseudo >= 0) & ~named
        targets = torch.where(trained, self.class_seq[idx], pseudo)
        targets = torch.where(trained | inherited, targets, torch.full_like(targets, -1))
        weights = trained.float() + self.inherit_weight * inherited.float()
        return targets, weights

    def named_labels(self) -> np.ndarray:
        """[E, T] labels as the learner knows them: the name where named, -1 elsewhere."""
        return torch.where(self.named, self.class_seq,
                           torch.full_like(self.class_seq, -1)).numpy()

    def __getitem__(self, i):
        idx = torch.tensor([i])
        targets, weights = self.targets_and_weights(idx)
        return {'features': self.features(idx)[0], 'class_seq': self.class_seq[i],
                'targets': targets[0], 'weights': weights[0], 'named': self.named[i]}

    def batches(self, batch_size: int, shuffle: bool = False, generator=None):
        """Yield index tensors covering all episodes once."""
        order = (torch.randperm(len(self), generator=generator) if shuffle
                 else torch.arange(len(self)))
        for start in range(0, len(self), batch_size):
            yield order[start:start + batch_size]

    # --------------------------------------------------------------- inheritance

    def set_inherited(self, pseudo) -> None:
        """Store inherited labels [E, T] (-1 = none). Named tokens keep their names."""
        pseudo = torch.as_tensor(np.asarray(pseudo), dtype=torch.long)
        if pseudo.shape != self.class_seq.shape:
            raise ValueError("pseudo must have shape [episodes, episode_len]")
        self.pseudo = torch.where(self.named, torch.full_like(pseudo, -1), pseudo)

    def clear_inherited(self) -> None:
        self.pseudo.fill_(-1)

    def summary(self) -> dict:
        """Naming statistics of this dataset (see naming_schedule.naming_summary)."""
        return naming_summary(self.class_seq.numpy(), self.named.numpy(), self.n_classes)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Check the feature cache.')
    parser.add_argument('--feature_cache_dir', default='data/cifar_cache')
    args = parser.parse_args()
    for split, expected in (('train', 3000), ('test', 100)):
        pools = load_feature_pools(split, args.feature_cache_dir)
        sizes = sorted({int(v.shape[0]) for v in pools.values()})
        dims = sorted({int(v.shape[1]) for v in pools.values()})
        verdict = 'as expected' if sizes == [expected] and len(pools) == 32 else 'CHECK THIS'
        print(f"{split}: {len(pools)} classes, features per class {sizes}, "
              f"dimension {dims} -> {verdict}")
    ds = SparsePlayDataset('zipf_sw', 200, naming_rate=0.10,
                           feature_cache_dir=args.feature_cache_dir)
    s = ds.summary()
    print(f"zipf_sw, 10% naming: {int(ds.named.sum())} named tokens of {ds.named.numel()}; "
          f"names for the least frequent object: {int(s['names_per_class'][-1])}; "
          f"small-world graph seed used: {ds.graph_seed_used}")
