"""HoldingAttractorLoss: the Attractor Loss for sparse naming, one learner for all conditions.

    L = L_cls + surprise * (lambda1 * L_depth + lambda2 * L_attract)

It works in the same space as the ICDL loss (the 64-d output of the second MLP, just
before the classifier). What changed
    1. Every token has a weight: named 1, inherited inherit_weight, held 0. A held token
       adds nothing to any term (strictly loss-free). The running class centres are
       updated from named and inherited tokens only.
    2. The class frequencies and the links between objects (for the attraction) are the
       learner's own estimates, refreshed by set_statistics(). No condition switch:
       uniform, zipf, sw and zipf_sw all use this same loss.
    3. Objects are linked when one follows the other MORE often than its frequency alone
       predicts. With random order almost nothing is linked, so the attraction switches
       itself off without being told the condition.
    4. L_attract now has a gradient. It is computed from the class means of the current
       batch. (In the ICDL loss it was computed from stored centres only, so it could
       not move the embedding.)
    5. `compensation` says whether, and how, the loss makes up for an object being rare.
         'none'   (default) no compensation. Frequent objects are simply seen more often.
                  There is no L_depth term.
         'pull'   the ICDL depth term: each token is pulled to its object's running
                  centre, harder for rare objects (depth = log(1 + 1/f) ** alpha).
         'weight' each name counts more in L_cls the rarer its object is (the same depth
                  numbers, divided by their average over tokens).
         'logit'  logit adjustment: log(frequency) is added to the scores inside L_cls,
                  so the network need not learn that frequent objects are frequent, and
                  at test its scores carry no base rate.
       The last three are comparison learners. With equal frequencies 'weight' and
       'logit' change nothing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

COMPENSATIONS = ('none', 'pull', 'weight', 'logit')


class HoldingAttractorLoss(nn.Module):
    """Args:
        lambda1: weight of the depth term (only with compensation='pull').
        lambda2: weight of the attraction term.
        alpha_loss: depth power. beta_surprise: surprise exponent.
        ema_decay: decay of the running class centres and of the running mean of the
            classification loss (for surprise), as in the ICDL loss.
        edge_threshold: two objects are linked if their excess transition probability
            (summed over both directions) is above this.
        compensation: 'none', 'pull', 'weight' or 'logit' (see module docstring).
    """

    def __init__(self, n_classes: int = 32, embed_dim: int = 64, lambda1: float = 0.4,
                 lambda2: float = 0.3, alpha_loss: float = 1.8, beta_surprise: float = 1.5,
                 ema_decay: float = 0.95, edge_threshold: float = 0.02,
                 compensation: str = 'none'):
        super().__init__()
        if compensation not in COMPENSATIONS:
            raise ValueError(f"compensation must be one of {COMPENSATIONS}")
        self.compensation = compensation
        self.n_classes = n_classes
        self.lam1, self.lam2 = lambda1, lambda2
        self.alpha, self.beta = alpha_loss, beta_surprise
        self.ema_decay = ema_decay
        self.edge_threshold = edge_threshold
        self.ema = 1.0
        self.register_buffer('freq', torch.full((n_classes,), 1.0 / n_classes))
        self.register_buffer('centroids', torch.zeros(n_classes, embed_dim))
        self.register_buffer('initialized', torch.zeros(n_classes, dtype=torch.bool))
        self.register_buffer('edge_i', torch.zeros(0, dtype=torch.long))
        self.register_buffer('edge_j', torch.zeros(0, dtype=torch.long))
        self.register_buffer('edge_w', torch.zeros(0))

    def set_statistics(self, transition, freq) -> None:
        """Give the loss the class frequencies and transition matrix the learner estimated."""
        dev = self.freq.device
        self.freq = torch.as_tensor(freq, dtype=torch.float32, device=dev)
        T = torch.as_tensor(transition, dtype=torch.float32, device=dev)
        excess = (T - self.freq.unsqueeze(0)).clamp(min=0.0)   # followed more than chance
        link = torch.triu(excess + excess.T, diagonal=1)
        self.edge_i, self.edge_j = torch.nonzero(link > self.edge_threshold, as_tuple=True)
        self.edge_w = link[self.edge_i, self.edge_j]

    def n_links(self) -> int:
        return int(self.edge_i.numel())

    @torch.no_grad()
    def _update_centroids(self, mu: torch.Tensor, in_batch: torch.Tensor) -> None:
        """Running class centres: first batch sets them, later batches move them slowly."""
        new = in_batch & ~self.initialized
        old = in_batch & self.initialized
        self.centroids[new] = mu[new]
        self.centroids[old] = (self.ema_decay * self.centroids[old]
                               + (1.0 - self.ema_decay) * mu[old])
        self.initialized |= in_batch

    def forward(self, logits, embeddings, targets, weights):
        """Args:
            logits: [N, C]. embeddings: [N, D] (with gradient).
            targets: [N] class, or -1 for held tokens. weights: [N], 0 for held tokens.

        Returns:
            (loss, parts) where parts holds the three terms and the surprise as floats.
        """
        zero = logits.sum() * 0.0
        keep = weights > 0
        if not bool(keep.any()):
            return zero, {'loss_cls': 0.0, 'loss_depth': 0.0, 'loss_attract': 0.0,
                          'surprise': 1.0}
        lg, e, t, w = logits[keep], embeddings[keep], targets[keep], weights[keep]

        # Weighted class means of this batch (with gradient), then the running centres
        onehot = F.one_hot(t, self.n_classes).to(e.dtype) * w.unsqueeze(1)       # [n, C]
        mass = onehot.sum(0)                                                     # [C]
        in_batch = mass > 0
        mu = (onehot.T @ e) / mass.clamp(min=1e-8).unsqueeze(1)                  # [C, D]
        self._update_centroids(mu.detach(), in_batch)

        # Depth of every object, from the learned frequencies (used by 'pull' and 'weight')
        depth_all = torch.log(1.0 + 1.0 / (self.freq + 1e-7)) ** self.alpha      # [C]
        depth = depth_all[t]

        # 1. Classification
        w_cls = w
        if self.compensation == 'weight':
            w_cls = w * depth / (self.freq * depth_all).sum()
        if self.compensation == 'logit':
            lg = lg + torch.log(self.freq + 1e-8).unsqueeze(0)
        L_cls = (w_cls * F.cross_entropy(lg, t, reduction='none')).sum() / w_cls.sum()

        # 2. ICDL depth term: pull each token to its object's centre, harder for rare objects
        L_depth = zero
        if self.compensation == 'pull':
            dist2 = (e - self.centroids[t]).pow(2).sum(-1)
            L_depth = (w * depth * dist2).sum() / w.sum()

        # 3. Attraction between linked objects, from the class means of this batch
        L_attract = zero
        if self.edge_i.numel() > 0:
            mu_all = torch.where(in_batch.unsqueeze(1), mu, self.centroids)
            ok = self.initialized[self.edge_i] & self.initialized[self.edge_j]
            if bool(ok.any()):
                d2 = (mu_all[self.edge_i[ok]] - mu_all[self.edge_j[ok]]).pow(2).sum(-1)
                L_attract = (self.edge_w[ok] * d2 * (1.0 - torch.exp(-d2 / 0.5))).mean()

        # 4. Surprise: classification loss relative to its running mean
        mean_loss = float(L_cls.detach())
        self.ema = self.ema_decay * self.ema + (1.0 - self.ema_decay) * mean_loss
        surprise = max(0.5, min((mean_loss / (self.ema + 1e-7)) ** self.beta, 3.0))

        loss = L_cls + surprise * (self.lam1 * L_depth + self.lam2 * L_attract)
        return loss, {'loss_cls': mean_loss, 'loss_depth': float(L_depth.detach()),
                      'loss_attract': float(L_attract.detach()), 'surprise': surprise}
