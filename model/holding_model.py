"""HoldingPlayEmbedder: the ICDL model with a learned prior that can act as a probability.

Same layers and the same number of parameters as VisualPlayEmbedder (446,496):
    image features (512) -> Projection MLP -> emb (64)            the image on its own
    emb sequence -> GRU (256)                                      the episode so far
    [GRU state, emb(t-1), emb(t-2), prior (32)] -> MLP -> out (64) -> classifier (32)

What changed from the ICDL model
    1. forward() returns (logits, emb). `emb` is the Projection-MLP output: the image
       on its own. The prototypes, the prior and the holding step all use this space.
       (In the ICDL model the prototypes were computed from the output of the second
       MLP but compared with emb: computed in one space, looked up in another.)
       The loss still works on the output of the second MLP, as in ICDL; ask for it
       with forward(features, return_output=True).
    2. The prior uses statistics the learner estimated itself (set_statistics): its
       prototypes, its transition matrix and its class frequencies. There is no
       condition switch: every training condition runs this same model.
    3. The first token of an episode has no previous token. Its prior is the learned
       class frequencies. (The ICDL model compared a vector of zeros to the prototypes.)
    4. The similarity temperature is calibrated by the consolidation step, so the prior
       does not depend on the overall scale of the embedding.
    5. prior_mode chooses how the prior is used.
         'none'   no explicit prior. The 32 input slots hold a flat vector, so the
                  network is the same size, and it learns the order of things only
                  through its own memory of the episode (the GRU).
         'input'  (ICDL) the prior is 32 extra numbers fed into the second MLP. The
                  network decides what to do with them, and may ignore them.
         'bayes'  the prior acts as a probability. The network produces the evidence for
                  each object, and the final score is
                      evidence + log(prior)        (evidence times prior)
                  Objects that are frequent, or that tend to follow the previous object,
                  start ahead; objects that cannot follow it start far behind. The 32
                  input slots get a flat vector, so the statistics act only this way.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PRIOR_MODES = ('none', 'input', 'bayes')
HEADS = ('linear', 'landscape')


class LandscapeHead(nn.Module):
    """Study C: the classifier as a landscape of valleys, with optional downhill flow.

    One valley per object in the space it reads (out, 64-d): a centre, a width and a
    depth. The score of object k for a point z is
        depth_k - |z - centre_k|^2 / (2 width_k^2) - D log width_k
    (the log of depth x a Gaussian valley), and the landscape is E(z) = -logsumexp(scores),
    low where some object is probable. Every depth starts at 0 and is learned like any
    other weight: nothing about frequency is handed in. With flow_steps > 0 the point
    first slides downhill, z <- z - rate * mean(width^2) * dE/dz, plus noise of size
    flow_noise * mean(width) while training only. Same interface as nn.Linear: logits.
    With normalise, every point is first put at distance sqrt(D) from the origin, so the
    network cannot fit the data by rescaling its points: widths and depths must do it.
    depth_mode 'tied': depth is not a trained weight but the log of the learner's own
    frequency estimate, set by set_depth_from_freq at every consolidation (a comparison).
    """

    def __init__(self, embed_dim: int, n_classes: int, flow_steps: int = 0,
                 flow_noise: float = 0.0, flow_rate: float = 0.2, normalise: bool = False,
                 depth_mode: str = 'learned'):
        super().__init__()
        if depth_mode not in ('learned', 'tied'):
            raise ValueError("depth_mode must be 'learned' or 'tied'")
        self.normalise, self.depth_mode = normalise, depth_mode
        self.centre = nn.Parameter(0.1 * torch.randn(n_classes, embed_dim))
        self.log_width = nn.Parameter(torch.zeros(n_classes))
        if depth_mode == 'learned':
            self.depth = nn.Parameter(torch.zeros(n_classes))
        else:
            self.register_buffer('depth', torch.zeros(n_classes))
        self.flow_steps, self.flow_noise, self.flow_rate = flow_steps, flow_noise, flow_rate

    def scores(self, z: torch.Tensor) -> torch.Tensor:
        shape = z.shape
        z2 = z.reshape(-1, shape[-1])
        d2 = (z2.pow(2).sum(1, keepdim=True) + self.centre.pow(2).sum(1)[None]
              - 2.0 * z2 @ self.centre.T).clamp(min=0.0)
        width2 = torch.exp(2.0 * self.log_width)
        s = self.depth[None] - d2 / (2.0 * width2[None]) - shape[-1] * self.log_width[None]
        return s.reshape(*shape[:-1], -1)

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        return -torch.logsumexp(self.scores(z), dim=-1)

    def flow(self, z: torch.Tensor) -> torch.Tensor:
        if self.flow_steps <= 0:
            return z
        width2 = torch.exp(2.0 * self.log_width)
        step = self.flow_rate * width2.mean()
        for _ in range(self.flow_steps):
            r = torch.softmax(self.scores(z), dim=-1)                       # which valley, how much
            w = r / width2                                                   # [..., K]
            grad = w.sum(-1, keepdim=True) * z - w @ self.centre             # dE/dz
            z = z - step * grad
            if self.training and self.flow_noise > 0:
                z = z + self.flow_noise * width2.mean().sqrt() * torch.randn_like(z)
        return z

    def set_depth_from_freq(self, freq: torch.Tensor) -> None:
        if self.depth_mode == 'tied':
            self.depth.copy_(torch.log(freq.clamp(min=1e-6)).to(self.depth))

    def place(self, z: torch.Tensor) -> torch.Tensor:
        if not self.normalise:
            return z
        return z * (z.shape[-1] ** 0.5) / z.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.scores(self.flow(self.place(z)))


class HoldingPlayEmbedder(nn.Module):
    """Input: image features [B, T, 512]. Output: logits [B, T, 32] and emb [B, T, 64].

    Args:
        use_prior: False replaces the prior by a flat one everywhere (same as 'none').
        prior_mode: 'none', 'input' or 'bayes' (see module docstring).
        prior_floor: in 'bayes' mode the prior is mixed with this share of a flat prior,
            so a wrong guess about the previous object can never rule an object out.
        head: 'linear' (default) or 'landscape' (Study C, see LandscapeHead).
        flow_steps, flow_noise: downhill steps on the landscape, and their training noise.
    """

    def __init__(self, n_classes: int = 32, embed_dim: int = 64, hidden: int = 256,
                 feature_dim: int = 512, projection_hidden: int = 128,
                 context_window: int = 2, use_prior: bool = True,
                 prior_mode: str = 'input', prior_floor: float = 0.1,
                 head: str = 'linear', flow_steps: int = 0, flow_noise: float = 0.0,
                 normalise_out: bool = False, depth_mode: str = 'learned'):
        super().__init__()
        if prior_mode not in PRIOR_MODES:
            raise ValueError(f"prior_mode must be one of {PRIOR_MODES}")
        if head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}")
        self.head = head
        self.n_classes = n_classes
        self.embed_dim = embed_dim
        self.context_window = context_window
        self.use_prior = use_prior and prior_mode != 'none'
        self.prior_mode = prior_mode
        self.prior_floor = prior_floor

        self.projection = nn.Sequential(
            nn.Linear(feature_dim, projection_hidden),
            nn.ReLU(),
            nn.Linear(projection_hidden, embed_dim),
        )
        self.context = nn.GRU(embed_dim, hidden, batch_first=True)
        combined_dim = hidden + context_window * embed_dim + n_classes
        self.proj = nn.Sequential(
            nn.Linear(combined_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, embed_dim),
        )
        # 'linear' (default): a linear layer. 'landscape' (Study C): valleys, see LandscapeHead.
        self.classifier = (nn.Linear(embed_dim, n_classes) if head == 'linear' else
                           LandscapeHead(embed_dim, n_classes, flow_steps, flow_noise,
                                         normalise=normalise_out, depth_mode=depth_mode))

        # Learned statistics. Saved with the model, so a loaded model keeps its prior.
        self.register_buffer('centroids', torch.zeros(n_classes, embed_dim))
        self.register_buffer('initialized', torch.zeros(n_classes, dtype=torch.bool))
        self.register_buffer('transition', torch.full((n_classes, n_classes), 1.0 / n_classes))
        self.register_buffer('freq', torch.full((n_classes,), 1.0 / n_classes))
        self.register_buffer('temperature', torch.tensor(1.0))

    def set_statistics(self, centroids, initialized, transition, freq, temperature) -> None:
        """Give the model the statistics estimated at the last consolidation.

        Args:
            centroids: [C, D] prototype of each object in the emb space.
            initialized: [C] bool, False for objects that have no prototype yet.
            transition: [C, C] row-stochastic transition matrix.
            freq: [C] class frequencies.
            temperature: float, from holding.consolidation.calibrate_temperature.
        """
        dev = self.centroids.device
        self.centroids = torch.as_tensor(centroids, dtype=torch.float32, device=dev)
        self.initialized = torch.as_tensor(initialized, dtype=torch.bool, device=dev)
        self.transition = torch.as_tensor(transition, dtype=torch.float32, device=dev)
        self.freq = torch.as_tensor(freq, dtype=torch.float32, device=dev)
        self.temperature = torch.tensor(float(temperature), dtype=torch.float32, device=dev)
        if isinstance(self.classifier, LandscapeHead):
            self.classifier.set_depth_from_freq(self.freq)

    def embed_items(self, features: torch.Tensor) -> torch.Tensor:
        """Embedding of each image on its own: [..., 512] -> [..., 64]."""
        return self.projection(features)

    def sequence_prior(self, emb: torch.Tensor) -> torch.Tensor:
        """What each token probably is, judged from the token before it. [B, T, C].

        Token 0 gets the learned class frequencies. Token t > 0: emb(t-1) is compared
        with the prototypes (softmax of -distance / temperature) and moved one step
        through the learned transition matrix.
        """
        B, T, D = emb.shape
        C = self.n_classes
        if not self.use_prior or not bool(self.initialized.any()):
            return torch.full((B, T, C), 1.0 / C, device=emb.device, dtype=emb.dtype)
        first = self.freq.to(emb.dtype).expand(B, 1, C)
        if T == 1:
            return first
        prev = emb[:, :-1].reshape(-1, D)
        dists = torch.cdist(prev, self.centroids)
        dists = dists + (~self.initialized).to(emb.dtype).unsqueeze(0) * 1e9
        similar = F.softmax(-dists / self.temperature, dim=-1)
        rest = (similar @ self.transition).reshape(B, T - 1, C)
        return torch.cat([first, rest], dim=1)

    def log_prior(self, prior: torch.Tensor) -> torch.Tensor:
        """log of the prior after mixing in the flat floor ('bayes' mode)."""
        floored = (1.0 - self.prior_floor) * prior + self.prior_floor / self.n_classes
        return torch.log(floored)

    def _recent_context(self, emb: torch.Tensor) -> torch.Tensor:
        """emb at t-1, t-2, ... for each position t (zeros before the episode starts)."""
        B, T, D = emb.shape
        W = self.context_window
        padded = F.pad(emb, (0, 0, W, 0))
        parts = [padded[:, W - k: T + W - k, :] for k in range(1, W + 1)]
        return torch.cat(parts, dim=-1)

    def forward(self, features: torch.Tensor, return_output: bool = False):
        """Args: features [B, T, 512].

        Returns: logits [B, T, C] and emb [B, T, D] (the image on its own). With
        return_output=True also out [B, T, D], the output of the second MLP just before
        the classifier (the image in its episode; the space the ICDL loss works in).

        In 'bayes' mode logits = evidence + log(prior). The evidence alone is
        self.classifier(out).
        """
        emb = self.projection(features)
        ctx, _ = self.context(emb)
        recent = self._recent_context(emb)
        prior = self.sequence_prior(emb.detach())
        if self.prior_mode == 'bayes':
            as_input = torch.full_like(prior, 1.0 / self.n_classes)
        else:
            as_input = prior
        out = self.proj(torch.cat([ctx, recent, as_input], dim=-1))
        logits = self.classifier(out)
        if self.prior_mode == 'bayes':
            logits = logits + self.log_prior(prior)
        return (logits, emb, out) if return_output else (logits, emb)
