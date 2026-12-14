"""Made-up image features for rehearsing the pipeline. NOT data.

Writes two files in the same format as data/cifar_features.py:
    <out>/train_features.pt   dict: rank -> [n_versions * images_per_class, 512]
    <out>/test_features.pt    dict: rank -> [test_images, 512]

Each class is a random point in a 40-dimensional space; each made-up "image" is that
point plus its own offset; each augmented version adds a little more noise; the result
is spread over 512 features. Rows are ordered like the real cache: all images once (version 0), then all images again (version 1), and so on, so
row % images_per_class is the image.

Use it to check that the scripts run from start to finish before the real runs:
    python -m data.fake_features --out data/fake_cache
    python -m training.sparse_trainer --condition zipf_sw --feature_cache_dir data/fake_cache --epochs 5

Results from these features mean nothing. Never point a real run at this folder.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch


def make_fake_cache(out_dir: str, n_classes: int = 32, images_per_class: int = 500,
                    n_versions: int = 6, test_images: int = 100, feature_dim: int = 512,
                    latent_dim: int = 40, separation: float = 0.55,
                    version_noise: float = 0.3, seed: int = 0) -> None:
    """Write made-up train and test feature files to out_dir.

    Like real network features, the class information sits in a few directions
    (latent_dim) of the 512-dimensional space. separation sets how far apart the classes
    are; 0.55 gives a linear classifier roughly the difficulty of the real features.
    """
    rng = np.random.RandomState(seed)
    os.makedirs(out_dir, exist_ok=True)
    centres = separation * rng.standard_normal((n_classes, latent_dim))
    mix = rng.standard_normal((latent_dim, feature_dim)) / np.sqrt(latent_dim)

    def latent(n):
        return centres[:, None, :] + rng.standard_normal((n_classes, n, latent_dim))

    def to_features(z):
        x = z @ mix + 0.3 + 0.2 * rng.standard_normal(z.shape[:-1] + (feature_dim,))
        return torch.tensor(np.maximum(x, 0.0), dtype=torch.float32)

    base = latent(images_per_class)
    train = {}
    for c in range(n_classes):
        versions = [base[c] + (0.0 if v == 0 else version_noise)
                    * rng.standard_normal(base[c].shape) for v in range(n_versions)]
        train[c] = to_features(np.concatenate(versions))
    test = {c: to_features(z) for c, z in enumerate(latent(test_images))}
    torch.save(train, os.path.join(out_dir, 'train_features.pt'))
    torch.save(test, os.path.join(out_dir, 'test_features.pt'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Write made-up features for a rehearsal.')
    parser.add_argument('--out', default='data/fake_cache')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if os.path.normpath(args.out) == os.path.normpath('data/cifar_cache'):
        raise SystemExit("Refusing to write made-up features into data/cifar_cache.")
    make_fake_cache(args.out, seed=args.seed)
    print(f"Made-up features written to {args.out}/ (for rehearsal only).")
