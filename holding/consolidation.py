"""Holding and consolidation: reference implementation (NumPy only; no torch).

Vocabulary
    named      a token whose object name was heard, so its label is known
    held       an unnamed token; it contributes nothing to the loss
    inherited  a held token that currently carries a label taken from named tokens
    anchor     a named token, used as evidence when held tokens are assigned
    prototype  the centre (mean embedding) of one object's anchors

One consolidation pass (run_consolidation() does all of it)
    1. The trainer embeds every training token with the Projection MLP (torch).
    2. named_centroids()        one prototype per object, from its anchors
    3. token_beliefs()          what each token probably is: its name if it has one,
                                otherwise its nearest prototype
    4. estimate_statistics()    class frequencies and transition matrix from the beliefs
    5. context_prior()          what each token probably is, judged from the token before
    6. calibrate_temperature()  how sharply similarity should count, set on calibration
                                names (named tokens that are never trained on)
    7. consolidate()            similarity x context gives each held token a posterior
                                over objects; above the threshold it inherits the label

Every pass starts again from the named tokens. Inherited tokens are never used as
anchors, so a wrong inherited label cannot spread.

Two assignment rules
    'prototype' (default)  distance to each object's prototype. Every object counts the
                           same, however many anchors it has.
    'anchors'              a vote among the k nearest anchors. Objects with many anchors
                           outvote rare ones; kept for comparison.

Tested in tests_sparse/test_consolidation.py.
"""

from __future__ import annotations

import numpy as np

MODES = ('both', 'backward', 'forward')
RULES = ('prototype', 'anchors')


# --------------------------------------------------------------------------- helpers

def depth_weights(freq: np.ndarray, alpha: float = 1.8) -> np.ndarray:
    """Basin depth per class, as in AttractorLoss: log(1 + 1/f) ** alpha."""
    freq = np.asarray(freq, dtype=np.float64)
    return np.log(1.0 + 1.0 / (freq + 1e-7)) ** alpha


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d2 = (a ** 2).sum(1)[:, None] - 2.0 * a @ b.T + (b ** 2).sum(1)[None, :]
    return np.maximum(d2, 0.0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax that tolerates -inf entries. All -inf rows become zeros."""
    top = logits.max(axis=1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    e = np.exp(logits - top)
    total = e.sum(axis=1, keepdims=True)
    return np.where(total > 0, e / np.maximum(total, 1e-300), 0.0)


# ----------------------------------------------------------------- prototypes, beliefs

def named_centroids(emb: np.ndarray, named: np.ndarray, labels: np.ndarray,
                    n_classes: int = 32):
    """One prototype per object: the mean embedding of its named tokens.

    Args:
        emb: [E, T, D] embeddings. named: [E, T] bool. labels: [E, T] int, read only
        where `named` is True.

    Returns:
        centroids [C, D], initialized [C] bool (False for never-named objects),
        counts [C] number of anchors per object.
    """
    D = emb.shape[-1]
    flat = np.asarray(emb, dtype=np.float64).reshape(-1, D)
    mask = np.asarray(named, dtype=bool).ravel()
    cls = np.asarray(labels).ravel()[mask].astype(np.int64)
    sums = np.zeros((n_classes, D))
    np.add.at(sums, cls, flat[mask])
    counts = np.bincount(cls, minlength=n_classes).astype(np.float64)
    centroids = sums / np.maximum(counts, 1.0)[:, None]
    return centroids, counts > 0, counts


def calibrate_temperature(emb: np.ndarray, named: np.ndarray, labels: np.ndarray,
                          centroids: np.ndarray, counts: np.ndarray,
                          score: np.ndarray | None = None,
                          log_prior: np.ndarray | None = None,
                          grid: np.ndarray | None = None) -> float:
    """Temperature for softmax(-distance / temperature), set on named tokens.

    The temperature says how sharply similarity should count. It is the value that best
    predicts the names of the scored tokens (lowest negative log-likelihood), each
    token being left out of its own prototype. It is in the units of the embedding, so
    nothing depends on the overall scale of the space.

    Args:
        score: [E, T] bool. Which named tokens to predict. Use the calibration names:
            they are never trained on, so they sit in the space the way held tokens do.
            Default: all named tokens (too confident if those were trained on).
        log_prior: [E, T, C], added to the similarity before the softmax (the sequence
            context, already multiplied by context_power), so the final posterior is
            what gets calibrated.

    Returns 1.0 if fewer than two objects have two or more anchors.
    """
    D = emb.shape[-1]
    flat = np.asarray(emb, dtype=np.float64).reshape(-1, D)
    mask = np.asarray(named, dtype=bool).ravel()
    if score is not None:
        mask = mask & np.asarray(score, dtype=bool).ravel()
    cls = np.asarray(labels).ravel()[mask].astype(np.int64)
    x = flat[mask]
    usable = counts[cls] >= 2
    if usable.sum() < 2 or (counts >= 2).sum() < 2:
        return 1.0
    x, cls = x[usable], cls[usable]
    d = np.sqrt(_sq_dists(x, centroids))
    d[:, counts == 0] = np.inf
    rows = np.arange(len(cls))
    n = counts[cls]
    d[rows, cls] = d[rows, cls] * n / (n - 1.0)        # distance to the leave-one-out centre
    extra = 0.0
    if log_prior is not None:
        extra = np.asarray(log_prior, dtype=np.float64).reshape(-1, centroids.shape[0])[mask][usable]
    scale = d[rows, cls].mean()
    if grid is None:
        grid = scale * np.geomspace(0.005, 2.0, 40)
    best_t, best_nll = float(grid[0]), np.inf
    for t in grid:
        logits = -d / t + extra
        top = logits.max(axis=1, keepdims=True)
        logz = top[:, 0] + np.log(np.exp(logits - top).sum(axis=1))
        nll = float(np.mean(logz - logits[rows, cls]))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def soft_assign(emb: np.ndarray, centroids: np.ndarray, initialized: np.ndarray,
                temperature: float = 1.0) -> np.ndarray:
    """Similarity of embeddings to prototypes: softmax(-distance / temperature), [N, C].

    Objects without a prototype get 0. With no prototype at all the result is uniform.
    This is the same computation as step 1 of VisualPlayEmbedder._compute_sw_prior.
    """
    emb = np.asarray(emb, dtype=np.float64)
    n_classes = centroids.shape[0]
    if not initialized.any():
        return np.full((emb.shape[0], n_classes), 1.0 / n_classes)
    logits = -np.sqrt(_sq_dists(emb, np.asarray(centroids, dtype=np.float64))) / temperature
    logits[:, ~initialized] = -np.inf
    return _softmax(logits)


def token_beliefs(emb: np.ndarray, named: np.ndarray, labels: np.ndarray,
                  centroids: np.ndarray, initialized: np.ndarray,
                  temperature: float = 1.0, hard: bool = True) -> np.ndarray:
    """Belief about every token's class, [E, T, C].

    A named token's belief is its name. An unnamed token's belief is its nearest
    prototype (hard=True, the default) or its soft assignment (hard=False). Hard beliefs
    give the sharper transition estimate. `labels` is read only where `named` is True.
    """
    E, T, D = emb.shape
    n_classes = centroids.shape[0]
    q = soft_assign(emb.reshape(-1, D), centroids, initialized, temperature)
    if hard and initialized.any():
        best = q.argmax(axis=1)
        q = np.zeros_like(q)
        q[np.arange(len(best)), best] = 1.0
    q = q.reshape(E, T, n_classes)
    idx = np.nonzero(np.asarray(named, dtype=bool))
    q[idx] = 0.0
    q[idx[0], idx[1], np.asarray(labels)[idx]] = 1.0
    return q


def estimate_statistics(beliefs: np.ndarray, smoothing: float = 1e-3):
    """Class frequencies and transition matrix estimated from token beliefs.

    With every token named the beliefs are the names, and this returns the exact
    empirical frequencies and (up to smoothing) the exact empirical transition matrix.

    Returns:
        freq_hat [C] (sums to 1), transition_hat [C, C] (rows sum to 1).
    """
    q = np.asarray(beliefs, dtype=np.float64)
    n_classes = q.shape[-1]
    freq_hat = q.reshape(-1, n_classes).mean(axis=0)
    freq_hat = freq_hat / freq_hat.sum()
    counts = np.einsum('eti,etj->ij', q[:, :-1], q[:, 1:])
    counts = counts + smoothing * counts.sum() / (n_classes ** 2)
    row = counts.sum(axis=1, keepdims=True)
    transition_hat = np.where(row > 0, counts / np.maximum(row, 1e-300), 1.0 / n_classes)
    return freq_hat, transition_hat


def context_prior(beliefs: np.ndarray, freq_hat: np.ndarray, transition_hat: np.ndarray,
                  mix: float = 0.1) -> np.ndarray:
    """What each token probably is, judged from the token before it, [E, T, C].

    prior[t] = beliefs[t-1] @ transition_hat. The first token of an episode gets
    freq_hat. A share `mix` of uniform probability keeps a mistaken belief about the
    previous token from ruling an object out completely.
    """
    q = np.asarray(beliefs, dtype=np.float64)
    n_classes = q.shape[-1]
    prior = np.empty_like(q)
    prior[:, 0] = freq_hat
    prior[:, 1:] = q[:, :-1] @ transition_hat
    prior = (1.0 - mix) * prior + mix / n_classes
    return prior / prior.sum(axis=-1, keepdims=True)


# ------------------------------------------------------------------------ assignment

def consolidate(emb: np.ndarray, named: np.ndarray, labels: np.ndarray,
                temperature: float = 1.0, prior: np.ndarray | None = None,
                rule: str = 'prototype', mode: str = 'both', threshold: float = 0.9,
                context_power: float = 1.0, n_classes: int = 32,
                k: int = 10, freq_hat: np.ndarray | None = None, use_depth: bool = True,
                depth_alpha: float = 1.8, min_votes: int = 3, chunk: int = 2048) -> dict:
    """Give held tokens a label taken from the named tokens, where the evidence is strong.

    Args:
        emb: [E, T, D] embeddings of all training tokens (Projection-MLP output).
        named: [E, T] bool. True where the token is named.
        labels: [E, T] int. Read ONLY where `named` is True.
        temperature: from calibrate_temperature(). Used by the 'prototype' rule.
        prior: [E, T, C] from context_prior(). Required if context_power > 0.
        rule: 'prototype' or 'anchors' (see module docstring).
        mode: 'both'      all anchors count
              'backward'  only anchors named AFTER the held token was seen
              'forward'   only anchors named BEFORE the held token was seen
        threshold: the winning object must reach this posterior probability ('prototype')
            or this share of the vote ('anchors').
        context_power: the evidence is multiplied by prior ** context_power.
            0 switches the sequence context off; 1 is the Bayesian combination.
        k, freq_hat, use_depth, depth_alpha, min_votes: 'anchors' rule only. Votes are
            weighted by basin depth when use_depth is True (freq_hat required).

    Returns a dict of [E, T] arrays:
        'pseudo'     int64, inherited class or -1
        'conf'       float32, posterior or vote share of the winner (0 where not assigned)
        'inherited'  bool
        'direction'  int8. 'prototype': +1 forward if most of the winner's anchors were
                     named before the token, -1 backward if most came after.
                     'anchors': the same, judged by the nearest winning anchor.
                     0 where not inherited.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if rule not in RULES:
        raise ValueError(f"Unknown rule: {rule}")
    if context_power > 0 and prior is None:
        raise ValueError("prior is required when context_power > 0")
    if rule == 'anchors' and use_depth and freq_hat is None:
        raise ValueError("freq_hat is required for the 'anchors' rule with use_depth")

    E, T, D = emb.shape
    flat_emb = np.asarray(emb, dtype=np.float64).reshape(-1, D)
    flat_named = np.asarray(named, dtype=bool).ravel()
    times = np.arange(E * T)                         # corpus position: episode * T + step

    pseudo = np.full(E * T, -1, dtype=np.int64)
    conf = np.zeros(E * T, dtype=np.float32)
    direction = np.zeros(E * T, dtype=np.int8)

    anchor_idx = np.flatnonzero(flat_named)
    held_idx = np.flatnonzero(~flat_named)
    if len(anchor_idx) == 0 or len(held_idx) == 0:
        return _pack(pseudo, conf, direction, E, T)

    anchor_emb = flat_emb[anchor_idx]
    anchor_cls = np.asarray(labels).ravel()[anchor_idx].astype(np.int64)
    anchor_time = times[anchor_idx]                  # increasing
    flat_prior = (None if prior is None
                  else np.asarray(prior, dtype=np.float64).reshape(-1, n_classes))

    if rule == 'prototype':
        # Running sums over anchors in time order give, for any moment, the prototype of
        # the anchors named before it and of those named after it.
        onehot = np.zeros((len(anchor_idx), n_classes))
        onehot[np.arange(len(anchor_idx)), anchor_cls] = 1.0
        cnt_before = np.vstack([np.zeros((1, n_classes)), np.cumsum(onehot, axis=0)])
        cnt_total = cnt_before[-1]
        if mode == 'both':
            cen_all = (onehot.T @ anchor_emb) / np.maximum(cnt_total, 1.0)[:, None]
        else:
            sum_before = np.zeros((len(anchor_idx) + 1, n_classes, D))
            contrib = np.zeros((len(anchor_idx), n_classes, D))
            contrib[np.arange(len(anchor_idx)), anchor_cls] = anchor_emb
            np.cumsum(contrib, axis=0, out=sum_before[1:])
            del contrib
            sum_total = sum_before[-1]

        for start in range(0, len(held_idx), chunk):
            idx = held_idx[start:start + chunk]
            pos = np.searchsorted(anchor_time, times[idx])      # anchors before each token
            n_before = cnt_before[pos]
            n_after = cnt_total[None, :] - n_before
            if mode == 'both':
                d = np.sqrt(_sq_dists(flat_emb[idx], cen_all))
                eligible = np.broadcast_to(cnt_total > 0, d.shape)
            else:
                if mode == 'forward':
                    cnt, sums = n_before, sum_before[pos]
                else:
                    cnt, sums = n_after, sum_total[None] - sum_before[pos]
                cen = sums / np.maximum(cnt, 1.0)[:, :, None]
                d = np.sqrt(((flat_emb[idx][:, None, :] - cen) ** 2).sum(-1))
                eligible = cnt > 0
            logits = np.where(eligible, -d / temperature, -np.inf)
            if context_power > 0:
                logits = logits + context_power * np.log(flat_prior[idx])
            post = _softmax(logits)
            winner = post.argmax(axis=1)
            top = post[np.arange(len(idx)), winner]
            ok = top >= threshold
            pseudo[idx[ok]] = winner[ok]
            conf[idx[ok]] = top[ok]
            if mode == 'forward':
                direction[idx[ok]] = 1
            elif mode == 'backward':
                direction[idx[ok]] = -1
            else:
                r = np.arange(len(idx))
                direction[idx[ok]] = np.where(
                    n_before[r, winner][ok] >= n_after[r, winner][ok], 1, -1)
        return _pack(pseudo, conf, direction, E, T)

    # ---- rule == 'anchors': vote among the k nearest anchors
    vote_weight = depth_weights(freq_hat, depth_alpha) if use_depth else np.ones(n_classes)
    kk = min(k, len(anchor_idx))
    for start in range(0, len(held_idx), chunk):
        idx = held_idx[start:start + chunk]
        d2 = _sq_dists(flat_emb[idx], anchor_emb)
        if mode == 'backward':
            d2[anchor_time[None, :] <= times[idx][:, None]] = np.inf
        elif mode == 'forward':
            d2[anchor_time[None, :] >= times[idx][:, None]] = np.inf

        near = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
        near_d2 = np.take_along_axis(d2, near, axis=1)
        valid = np.isfinite(near_d2)
        near_cls = anchor_cls[near]

        votes = np.zeros((len(idx), n_classes))
        rows = np.repeat(np.arange(len(idx)), kk).reshape(len(idx), kk)
        np.add.at(votes, (rows[valid], near_cls[valid]), vote_weight[near_cls[valid]])

        score = votes
        if context_power > 0:
            score = votes * flat_prior[idx] ** context_power
        total = score.sum(axis=1)
        winner = score.argmax(axis=1)
        share = np.where(total > 0, score.max(axis=1) / np.maximum(total, 1e-300), 0.0)
        ok = (share >= threshold) & (valid.sum(axis=1) >= min_votes)

        win_d2 = np.where(valid & (near_cls == winner[:, None]), near_d2, np.inf)
        best = win_d2.argmin(axis=1)
        ok &= np.isfinite(win_d2[np.arange(len(idx)), best])
        best_time = anchor_time[near[np.arange(len(idx)), best]]

        pseudo[idx[ok]] = winner[ok]
        conf[idx[ok]] = share[ok]
        direction[idx[ok]] = np.where(best_time[ok] < times[idx][ok], 1, -1)
    return _pack(pseudo, conf, direction, E, T)


def _pack(pseudo, conf, direction, E, T):
    pseudo = pseudo.reshape(E, T)
    return {'pseudo': pseudo, 'conf': conf.reshape(E, T),
            'inherited': pseudo >= 0, 'direction': direction.reshape(E, T)}


def run_consolidation(emb: np.ndarray, named: np.ndarray, labels: np.ndarray,
                      n_classes: int = 32, calib: np.ndarray | None = None,
                      rule: str = 'prototype', mode: str = 'both', threshold: float = 0.9,
                      context_power: float = 1.0, smoothing: float = 1e-3,
                      mix: float = 0.1, min_calib: int = 30, assign: bool = True,
                      **kwargs) -> dict:
    """One full consolidation pass. This is the function the trainer calls.

    Args:
        emb, named, labels: as in consolidate().
        calib: [E, T] bool, the calibration names (named tokens that are never trained
            on). The temperature is set on them. With fewer than min_calib of them, or
            None, it is set on all named tokens.
        assign: False computes the statistics only (use it for the 'holding off' learner
            and for dense naming, where there is nothing to assign).
        kwargs: passed to consolidate() (k, use_depth, ... for the 'anchors' rule).

    Returns the dict of consolidate() plus what the learner needs afterwards:
        'centroids' [C, D], 'initialized' [C], 'anchor_counts' [C],
        'temperature' float, 'freq_hat' [C], 'transition_hat' [C, C]
    """
    centroids, initialized, counts = named_centroids(emb, named, labels, n_classes)
    beliefs = token_beliefs(emb, named, labels, centroids, initialized, hard=True)
    freq_hat, transition_hat = estimate_statistics(beliefs, smoothing)
    prior = context_prior(beliefs, freq_hat, transition_hat, mix)
    use_context = context_power > 0
    score = calib if calib is not None and int(np.asarray(calib).sum()) >= min_calib else None
    temperature = calibrate_temperature(
        emb, named, labels, centroids, counts, score=score,
        log_prior=context_power * np.log(prior) if use_context else None)
    E, T = np.asarray(named).shape
    if assign:
        out = consolidate(emb, named, labels, temperature, prior if use_context else None,
                          rule=rule, mode=mode, threshold=threshold,
                          context_power=context_power, n_classes=n_classes,
                          freq_hat=freq_hat, **kwargs)
    else:
        out = _pack(np.full(E * T, -1, dtype=np.int64), np.zeros(E * T, dtype=np.float32),
                    np.zeros(E * T, dtype=np.int8), E, T)
    out.update({'centroids': centroids, 'initialized': initialized, 'anchor_counts': counts,
                'temperature': temperature, 'freq_hat': freq_hat,
                'transition_hat': transition_hat})
    return out


def classifier_pseudo_labels(probs: np.ndarray, named: np.ndarray,
                             threshold: float = 0.95) -> dict:
    """Control learner: pseudo-labels from the classifier's own confidence.

    Args:
        probs: [E, T, C] softmax output of the model for every training token.
    Same return format as consolidate(). 'direction' is all zeros.
    """
    named = np.asarray(named, dtype=bool)
    top = probs.max(axis=-1)
    ok = (top >= threshold) & ~named
    pseudo = np.where(ok, probs.argmax(axis=-1), -1).astype(np.int64)
    return {'pseudo': pseudo, 'conf': np.where(ok, top, 0.0).astype(np.float32),
            'inherited': ok, 'direction': np.zeros(named.shape, dtype=np.int8)}


# ------------------------------------------------------------------------ diagnostics

def inheritance_report(result: dict, true_labels: np.ndarray, named: np.ndarray,
                       n_classes: int = 32) -> dict:
    """How good are the inherited labels? Uses the true labels, for diagnostics only.

    Returns a dict with
        n_named, n_held, n_inherited
        precision            share of inherited labels that are correct
        coverage             share of held tokens that inherited a label
        precision_per_class  [C] by inherited class (nan if none)
        coverage_per_class   [C] by true class (nan if the class has no held token)
        n_forward, n_backward, precision_forward, precision_backward
    """
    named = np.asarray(named, dtype=bool)
    true_labels = np.asarray(true_labels)
    inh = result['inherited']
    correct = inh & (result['pseudo'] == true_labels)
    held = ~named

    def ratio(a, b):
        return float(a) / float(b) if b else float('nan')

    prec_c = np.full(n_classes, np.nan)
    cov_c = np.full(n_classes, np.nan)
    for c in range(n_classes):
        as_c = inh & (result['pseudo'] == c)
        if as_c.any():
            prec_c[c] = correct[as_c].mean()
        held_c = held & (true_labels == c)
        if held_c.any():
            cov_c[c] = inh[held_c].mean()
    fwd = inh & (result['direction'] > 0)
    bwd = inh & (result['direction'] < 0)
    return {
        'n_named': int(named.sum()), 'n_held': int(held.sum()), 'n_inherited': int(inh.sum()),
        'precision': ratio(correct.sum(), inh.sum()),
        'coverage': ratio(inh.sum(), held.sum()),
        'precision_per_class': prec_c, 'coverage_per_class': cov_c,
        'n_forward': int(fwd.sum()), 'n_backward': int(bwd.sum()),
        'precision_forward': ratio(correct[fwd].sum(), fwd.sum()),
        'precision_backward': ratio(correct[bwd].sum(), bwd.sum()),
    }
