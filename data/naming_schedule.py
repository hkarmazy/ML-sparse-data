"""Which tokens get a name (NumPy only; no torch).

The schedule takes its structure from parent-infant toy play (Karmazyn-Raz & Smith, 2023,
Language Acquisition 30, 211-229), sampled at one image every 5 seconds like the model's
tokens:

  * Names follow handling. The five most-handled objects of a session received 4.5 names
    each, 22.5 of the 36 names (62.5%). Other handled objects received 0.47 each.
  * Names come in clusters. A name was repeated in the next sampled frame 12% of the
    time, against 2% by chance.
  * Toy play had about 3 names per 10 images. Mealtime at home had about 0.6 per 10
    (Clerkin & Smith, 2022). The project's main rate, 10%, sits between the two.

Tested in tests_sparse/test_naming_schedule.py.
"""

from __future__ import annotations

import numpy as np

TOPIC_SHARE = 22.5 / 36.0   # share of a session's names on its five most-handled objects
N_TOPICS = 5
REPEAT_PROB = 0.35          # gives naming continuity of about 0.13 in the SW conditions
RULES = ('handling', 'equal')


def make_naming_mask(sequences: np.ndarray, rate: float, seed: int = 0,
                     rule: str = 'handling', topic_share: float = TOPIC_SHARE,
                     n_topics: int = N_TOPICS,
                     repeat_prob: float = REPEAT_PROB) -> np.ndarray:
    """Return a bool array [n_episodes, episode_len]: True where the token is named.

    Args:
        sequences: int array [n_episodes, episode_len] of class indices.
        rate: fraction of tokens that are named. 1.0 names every token (the ICDL setting).
        seed: seed for the schedule. Generate the mask ONCE per dataset and reuse it in
            every epoch.
        rule:
            'handling' (default): toy-play rule. Each episode gets round(rate * length)
                names. `topic_share` of them go to the episode's `n_topics` most-handled
                objects, the rest to the other handled objects, in proportion to handling.
                After a name, the next token is also named with probability `repeat_prob`
                if it is the same object.
            'equal': robustness rule. Every object gets the same number of names over the
                whole dataset, whatever its frequency (the mealtime pattern).
    """
    sequences = np.asarray(sequences)
    if sequences.ndim != 2:
        raise ValueError("sequences must be [n_episodes, episode_len]")
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be between 0 and 1")
    if rule not in RULES:
        raise ValueError(f"Unknown rule: {rule}")
    if rate >= 1.0:
        return np.ones(sequences.shape, dtype=bool)
    if rate <= 0.0:
        return np.zeros(sequences.shape, dtype=bool)

    rng = np.random.RandomState(seed)
    if rule == 'equal':
        return _equal_names_per_object(sequences, rate, rng)

    named = np.zeros(sequences.shape, dtype=bool)
    n_classes = int(sequences.max()) + 1
    length = sequences.shape[1]
    n_names = int(round(rate * length))
    for e, seq in enumerate(sequences):
        counts = np.bincount(seq, minlength=n_classes).astype(np.float64)
        # Five most-handled objects of this episode; ties broken at random.
        order = np.lexsort((rng.random_sample(n_classes), -counts))
        topics = order[:n_topics]
        others = np.setdiff1d(np.flatnonzero(counts), topics)
        p_obj = np.zeros(n_classes)
        p_obj[topics] = topic_share * counts[topics] / counts[topics].sum()
        if len(others):
            p_obj[others] = (1.0 - topic_share) * counts[others] / counts[others].sum()
        p_obj /= p_obj.sum()

        row = named[e]
        tries = 0
        while row.sum() < n_names and tries < 50 * n_names:
            tries += 1
            obj = rng.choice(n_classes, p=p_obj)
            free = np.flatnonzero((seq == obj) & ~row)
            if len(free) == 0:
                continue
            t = rng.choice(free)
            row[t] = True
            # Clustered repetition: keep naming while the same object stays in hand.
            while (t + 1 < length and seq[t + 1] == obj and not row[t + 1]
                   and row.sum() < n_names and rng.random_sample() < repeat_prob):
                t += 1
                row[t] = True
        if row.sum() < n_names:   # very high rates: fill the remainder at random
            free = np.flatnonzero(~row)
            row[rng.choice(free, size=n_names - row.sum(), replace=False)] = True
    return named


def _equal_names_per_object(sequences, rate, rng):
    named = np.zeros(sequences.shape, dtype=bool)
    flat_seq = sequences.ravel()
    flat = named.ravel()                      # view on `named`
    n_classes = int(sequences.max()) + 1
    total = int(round(rate * sequences.size))
    quota = np.full(n_classes, total // n_classes)
    quota[rng.permutation(n_classes)[: total % n_classes]] += 1
    for c in range(n_classes):
        idx = np.flatnonzero(flat_seq == c)
        take = min(quota[c], len(idx))
        if take:
            flat[rng.choice(idx, size=take, replace=False)] = True
    short = total - int(flat.sum())           # objects with fewer tokens than their quota
    if short > 0:
        free = np.flatnonzero(~flat)
        flat[rng.choice(free, size=short, replace=False)] = True
    return named


def naming_summary(sequences: np.ndarray, named: np.ndarray, n_classes: int = 32,
                   n_topics: int = N_TOPICS) -> dict:
    """Describe a schedule so it can be compared with the toy-play statistics.

    Returns a dict with
        rate:                    fraction of tokens named
        names_per_class:         [n_classes] names per object over the dataset
        tokens_per_class:        [n_classes] tokens per object over the dataset
        share_on_topics:         mean share of an episode's names on its most-handled objects
        naming_continuity:       P(next token is the same object and named | token named)
        objects_named_per_episode: mean number of different objects named in an episode
        episodes_naming_class:   [n_classes] share of episodes in which the object is named
        never_named:             list of objects with no name in the whole dataset
    """
    sequences = np.asarray(sequences)
    named = np.asarray(named, dtype=bool)
    names_per_class = np.bincount(sequences[named], minlength=n_classes)
    tokens_per_class = np.bincount(sequences.ravel(), minlength=n_classes)

    shares, n_objects = [], []
    episodes_naming = np.zeros(n_classes)
    for seq, row in zip(sequences, named):
        named_objs = seq[row]
        n_objects.append(len(np.unique(named_objs)))
        episodes_naming[np.unique(named_objs)] += 1
        if len(named_objs):
            counts = np.bincount(seq, minlength=n_classes)
            topics = np.argsort(-counts, kind='stable')[:n_topics]
            shares.append(np.isin(named_objs, topics).mean())
    both = named[:, :-1] & named[:, 1:] & (sequences[:, :-1] == sequences[:, 1:])
    continuity = both.sum() / max(int(named[:, :-1].sum()), 1)

    return {
        'rate': float(named.mean()),
        'names_per_class': names_per_class,
        'tokens_per_class': tokens_per_class,
        'share_on_topics': float(np.mean(shares)) if shares else float('nan'),
        'naming_continuity': float(continuity),
        'objects_named_per_episode': float(np.mean(n_objects)),
        'episodes_naming_class': episodes_naming / len(sequences),
        'never_named': np.flatnonzero(names_per_class == 0).tolist(),
    }


if __name__ == '__main__':
    from data.episode_sequences import generate_class_sequences
    for cond in ('uniform', 'zipf_sw'):
        seqs = generate_class_sequences(cond, 200, graph_seed=0, sample_seed=0)['sequences']
        s = naming_summary(seqs, make_naming_mask(seqs, 0.10, seed=0))
        print(f"{cond:>8}: rate {s['rate']:.3f}  names rank1 {s['names_per_class'][0]}  "
              f"rank32 {s['names_per_class'][-1]}  on top five {s['share_on_topics']:.2f}  "
              f"continuity {s['naming_continuity']:.3f}  "
              f"objects named per episode {s['objects_named_per_episode']:.1f}")
