"""Class sequences for play episodes (NumPy + networkx only; no torch).

CIFARPlaySequenceDataset calls generate_class_sequences() instead of running its own
sequence loop.

What is different from the ICDL generator
  1. One small-world graph per run (graph_seed). The training, validation and test
     episodes use the same graph, and so do the 'sw' and 'zipf_sw' conditions.
  2. In the small-world conditions the graph's edges are reweighted so that the walk's
     class frequencies equal the target frequencies exactly: uniform for 'sw', Zipf for
     'zipf_sw'. The ICDL generator multiplied each transition row by the frequencies
     themselves, which made Zipf-SW much steeper than Zipf.
  3. The probability of staying on the same object is self_loop_weight (0.3) for every
     object. That is the continuity of dyad handling reported for toy play
     (Karmazyn-Raz & Smith, 2023).
  4. Every condition returns its true transition matrix. In the random-order conditions
     each row is simply the frequency vector.

Tested in tests_sparse/test_episode_sequences.py.
"""

from __future__ import annotations

import numpy as np
import networkx as nx

from data.transition_graph import build_sw_graph

CONDITIONS = ('uniform', 'zipf', 'sw', 'zipf_sw')


def class_frequencies(condition: str, n_classes: int = 32,
                      zipf_alpha: float = 1.8) -> np.ndarray:
    """Target class frequencies for a condition.

    Zipf conditions use the project convention f(k) proportional to 1 / k**(1/alpha).
    At alpha = 1.8 the exponent is 0.556: rank 1 holds 11.3% of tokens, rank 32 holds
    1.6%, and ranks 1-9 hold 50%.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    if condition in ('zipf', 'zipf_sw'):
        ranks = np.arange(1, n_classes + 1, dtype=np.float64)
        freq = 1.0 / ranks ** (1.0 / zipf_alpha)
    else:
        freq = np.ones(n_classes, dtype=np.float64)
    return freq / freq.sum()


def balanced_transition_matrix(graph: nx.Graph, freq: np.ndarray,
                               self_loop_weight: float = 0.3,
                               max_iter: int = 20000, tol: float = 1e-13,
                               max_error: float = 1e-8):
    """Transition matrix on the graph's edges whose stationary distribution is `freq`.

    Finds positive x with x_i * sum_j A_ij x_j = freq_i. The symmetric weights
    w_ij = A_ij x_i x_j then have row sums equal to freq, so the random walk
    P_ij = w_ij / freq_i visits class i with frequency freq_i. A uniform self-loop
    does not change the stationary distribution:

        P = self_loop_weight * I + (1 - self_loop_weight) * W / rowsum(W)

    Returns:
        P: row-stochastic matrix [n, n].
        error: largest relative difference between rowsum(W) and freq.

    Raises:
        ValueError if the graph cannot carry these frequencies. That happens when the
        rewiring leaves a frequent object with neighbours that are together too rare to
        feed it (about 1 graph in 8 at zipf_alpha = 1.8). resolve_graph_seed() skips
        such graphs.
    """
    n = graph.number_of_nodes()
    freq = np.asarray(freq, dtype=np.float64)
    if freq.shape != (n,):
        raise ValueError("freq must have one entry per graph node")
    A = nx.to_numpy_array(graph, nodelist=range(n))
    if (A.sum(axis=1) == 0).any():
        raise ValueError("graph has an isolated node")

    x = np.sqrt(freq)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for _ in range(max_iter):
            x_new = np.sqrt(x * freq / (A @ x))
            if not np.all(np.isfinite(x_new)):
                x = x_new
                break
            if np.max(np.abs(x_new - x)) < tol:
                x = x_new
                break
            x = x_new
        W = A * np.outer(x, x)
        row = W.sum(axis=1)
        error = float(np.max(np.abs(row - freq) / freq)) if np.all(np.isfinite(row)) else float('inf')
    if not np.isfinite(error) or error > max_error:
        raise ValueError(
            f"This graph cannot carry the target frequencies (error {error:.2e}).")
    P = (1.0 - self_loop_weight) * W / row[:, None] + self_loop_weight * np.eye(n)
    return P, error


def sw_graph(n_classes: int, k: int, beta: float, seed: int, shuffle_nodes: bool = False) -> nx.Graph:
    """The small-world graph of a run.

    By default node i is object i, so the ring links objects with neighbouring numbers.
    With shuffle_nodes the node labels are permuted once, by a permutation drawn from the
    graph seed: links then fall between arbitrary objects. Every call with the same seed
    gives the same graph, so all datasets and conditions of a run share it.
    """
    graph = build_sw_graph(n_classes, k=k, beta=beta, seed=seed)
    if shuffle_nodes:
        perm = np.random.RandomState(seed + 99991).permutation(n_classes)
        graph = nx.relabel_nodes(graph, {i: int(perm[i]) for i in range(n_classes)})
    return graph


def resolve_graph_seed(graph_seed: int, n_classes: int = 32, zipf_alpha: float = 1.8,
                       sw_beta: float = 0.15, k: int = 4, max_tries: int = 50,
                       shuffle_nodes: bool = False) -> int:
    """First seed among graph_seed, graph_seed + 1000, ... whose graph can carry the
    Zipf frequencies.

    All four conditions of a run call this with the same arguments, so 'sw' and 'zipf_sw'
    share one graph. The result is deterministic.
    """
    freq = class_frequencies('zipf_sw', n_classes, zipf_alpha)
    for i in range(max_tries):
        seed = graph_seed + 1000 * i
        try:
            balanced_transition_matrix(sw_graph(n_classes, k, sw_beta, seed, shuffle_nodes), freq)
            return seed
        except ValueError:
            continue
    raise ValueError("No usable small-world graph found; check zipf_alpha and sw_beta.")


def condition_transition_matrix(condition: str, freq: np.ndarray, graph_seed: int = 42,
                                sw_beta: float = 0.15, k: int = 4,
                                self_loop_weight: float = 0.3,
                                shuffle_nodes: bool = False) -> np.ndarray:
    """True transition matrix of a condition, [n_classes, n_classes], rows sum to 1.

    `graph_seed` must already be a usable seed (see resolve_graph_seed).
    """
    n_classes = len(freq)
    if condition in ('sw', 'zipf_sw'):
        graph = sw_graph(n_classes, k, sw_beta, graph_seed, shuffle_nodes)
        P, _ = balanced_transition_matrix(graph, freq, self_loop_weight)
        return P
    return np.tile(np.asarray(freq, dtype=np.float64), (n_classes, 1))


def generate_class_sequences(condition: str, n_episodes: int, episode_len: int = 180,
                             n_classes: int = 32, zipf_alpha: float = 1.8,
                             sw_beta: float = 0.15, graph_seed: int = 42,
                             sample_seed: int = 0,
                             self_loop_weight: float = 0.3,
                             shuffle_nodes: bool = False) -> dict:
    """Generate class-index sequences for one dataset.

    Args:
        condition: 'uniform', 'zipf', 'sw' or 'zipf_sw'.
        graph_seed: seed of the small-world graph. Use the SAME value for the training,
            validation and test datasets of one run.
        sample_seed: seed of the random draws. Use a DIFFERENT value for each dataset.
        shuffle_nodes: permute the graph's node labels (see sw_graph). Use the SAME value
            for every dataset of one run.

    Returns a dict with
        'sequences':       int64 array [n_episodes, episode_len]
        'freq':            target class frequencies [n_classes]
        'transition':      true transition matrix [n_classes, n_classes]
        'graph_seed_used': seed of the graph actually used (see resolve_graph_seed)
    """
    freq = class_frequencies(condition, n_classes, zipf_alpha)
    graph_seed_used = resolve_graph_seed(graph_seed, n_classes, zipf_alpha, sw_beta,
                                         shuffle_nodes=shuffle_nodes)
    P = condition_transition_matrix(condition, freq, graph_seed_used, sw_beta,
                                    self_loop_weight=self_loop_weight,
                                    shuffle_nodes=shuffle_nodes)

    rng = np.random.RandomState(sample_seed)
    cum_freq = np.cumsum(freq)
    cum_P = np.cumsum(P, axis=1)
    top = n_classes - 1

    seq = np.empty((n_episodes, episode_len), dtype=np.int64)
    # The first token is drawn from the target frequencies, so every position in the
    # episode has exactly those frequencies in expectation.
    seq[:, 0] = np.minimum(np.searchsorted(cum_freq, rng.random_sample(n_episodes),
                                           side='right'), top)
    for t in range(1, episode_len):
        u = rng.random_sample(n_episodes)
        rows = cum_P[seq[:, t - 1]]
        seq[:, t] = np.minimum((rows <= u[:, None]).sum(axis=1), top)

    return {'sequences': seq, 'freq': freq, 'transition': P,
            'graph_seed_used': graph_seed_used}


if __name__ == '__main__':
    for cond in CONDITIONS:
        out = generate_class_sequences(cond, 200, graph_seed=0, sample_seed=0)
        s = out['sequences']
        share = np.bincount(s.ravel(), minlength=32) / s.size
        same = (s[:, 1:] == s[:, :-1]).mean()
        print(f"{cond:>8}: rank1 {share[0]:.3f}  rank32 {share[-1]:.3f}  "
              f"ranks 1-9 {share[:9].sum():.3f}  same object next {same:.3f}")
