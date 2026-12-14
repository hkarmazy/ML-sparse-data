# Logit-adjusted learner on shuffled play statistics

A description of one learner set-up from the sparse-naming project, written so it can be
rebuilt elsewhere, for example to train object recognition for a robot arm that reaches to
objects presented with the statistics of children's play.

Set-up name in the code: `sg_logit_adjust` (grids `logitshuffle` and `logitshuffle_rest` with
every token named; `studyB_logit` for sparse naming). Everything below is read from the code in
this repository and from `config_sparse.yaml`; file names are given so each part can be checked.
How each result set was frozen before it ran is in `PROVENANCE.md`.

**Status.** Tested on test seeds 100–119: every token named with all four training conditions
(Uniform, Zipf, small-world, Zipf + small-world; 80 runs), and with 30% and 3% naming after
Uniform and Zipf + small-world training (80 runs). Each set was frozen before it ran. Never
tested on a robot: section 8 is a proposal, not a result.

---

## 1. What the learner sees

### 1.1 Objects and images

- **32 objects**, each a CIFAR-100 class (`data/cifar_class_selection.py`). Object 0 is the
  most frequent, object 31 the rarest. Objects 0–8 are called *frequent* (they make up 49.8%
  of all tokens under Zipf), objects 9–31 *rare*.
- **Images become 512-number feature vectors** from a frozen ResNet-18 pretrained on ImageNet,
  with its final layer removed (`data/cifar_features.py`). The network is never fine-tuned.
- **Training images:** 500 per object, each stored in 6 augmented versions (random crop,
  horizontal flip, colour jitter). 50 of the 500 are held out for validation.
- **Test images:** 100 per object, never used in training.

### 1.2 Episodes (one play session each)

- An episode is **180 tokens**, one image every 5 seconds: 15 minutes of play
  (`config_sparse.yaml`, `data: episode_len`).
- Training uses **one fixed set of 200 episodes** (50 hours of play). One epoch is one pass
  through all 200, so every episode is seen 300 times.
- Validation uses 100 episodes built from the held-out training images; tests use 500 new
  episodes built from test images.

### 1.3 Which object comes when (`data/episode_sequences.py`)

Two properties of children's play are built in.

**Frequency (Zipf).** Object of rank *k* (1 = most frequent) appears with probability
proportional to *k*^(−1/1.8). The most frequent object is 11.3% of all tokens, the rarest 1.6%.

**Order (small world).** What follows what is set by a small-world graph:

| Setting | Value |
|---|---|
| Graph | Watts–Strogatz, 32 nodes, each joined to its 4 nearest ring neighbours, links rewired with probability 0.15 (`data/transition_graph.py`) |
| Staying on the same object | probability 0.30 for every object (`self_loop_weight`) |
| Moving on | to a graph neighbour, with weights balanced so that the episodes keep exactly the Zipf frequencies (`balanced_transition_matrix`) |
| First token of an episode | drawn from the frequencies |
| Graphs that cannot carry the frequencies | about 1 in 8; the code then takes the next usable seed and records it as `graph_seed_used` |

**Shuffled graph.** In this set-up the graph's node labels are permuted once
(`sw_graph(..., shuffle_nodes=True)`), by a permutation drawn from the graph seed. Without
the shuffle, the ring links objects with neighbouring numbers, and neighbouring numbers are
often similar-looking classes (cup and bottle, lion and tiger). After the shuffle, links fall
between arbitrary objects, so who follows whom no longer depends on how objects look. Object
*k* keeps its class and its frequency.

**One graph per run.** The graph seed is the run's seed. Every dataset of a run (training,
validation, every test set) and every training condition with that seed uses the same graph.

**Uniform control.** The same 32 objects, equally often, in random order. Trained exactly the
same way; this is the comparison condition, not part of the learner.

### 1.4 Names (`data/naming_schedule.py`)

- A **named** token carries its object label and trains the network. A **held** token is seen
  as part of the episode but carries no label and adds nothing to the loss.
- **Naming rate:** the share of tokens named. 100% in Study A; 30% (toy play: about 3 names
  per 10 images) and 3% (sparser than mealtime, about 0.6 per 10) for sparse naming.
- **Who gets named** (rule `handling`, taken from parent–infant toy play): 62.5% of an
  episode's names go to its five most-handled objects, the rest to the other objects in
  proportion to handling; after a name, the next token is named again with probability 0.35
  if it is the same object, so names come in short runs.
- **No holding:** held tokens never inherit a label (`--holding off`).

---

## 2. The network (`model/holding_model.py`, `HoldingPlayEmbedder`)

```
image features (512)
  -> projection: Linear 512->128, ReLU, Linear 128->64            = emb (64), the image alone
emb sequence of the episode
  -> GRU, hidden size 256                                         = memory of the episode so far
[GRU state (256), emb at t-1 (64), emb at t-2 (64), prior slots (32)]
  -> Linear 416->256, ReLU, Linear 256->64                        = out (64), the image in its episode
out -> Linear 64->32                                              = scores for the 32 objects
```

- **446,496 trainable parameters.**
- **No explicit prior:** `prior_mode: none`. The 32 prior slots receive a flat vector, so the
  network learns the order only through the GRU and the two previous embeddings.
- The network reads every token of the episode, named or held, and makes a prediction at
  every position.

---

## 3. The learner's own statistics (`holding/consolidation.py`)

After every epoch (and once before training) the learner recomputes, from its own names and
its own embedding, never from the true values:

1. **Prototypes:** the mean `emb` of each object's named tokens.
2. **Beliefs:** a named token's belief is its name; a held token's belief is its nearest
   prototype.
3. **Frequencies** (`freq_hat`): how often each object occurs, counted over the beliefs.
4. **Transitions** (`transition_hat`): what follows what, counted over consecutive beliefs.

With every token named these are the true counts of the training episodes. With sparse naming
they include the learner's guesses for held tokens.

---

## 4. The loss (`model/holding_loss.py`, `HoldingAttractorLoss`)

```
L = L_cls + surprise × λ2 × L_attract          (λ2 = 0.3; no depth term)
```

**Classification with logit adjustment** (`compensation: logit`). Inside the loss only,
log(`freq_hat`) is added to each object's score before the cross-entropy:

```
L_cls = mean over named tokens of  CrossEntropy(scores + log freq_hat, name)
```

The network therefore does not need to learn that frequent objects are frequent; its own
scores carry no base rate. **At test the scores are used as they are**, with nothing added, so
predictions are not tilted toward frequent objects. This is what "logit_adjust" means, and it
is the part that makes up for rarity: the project's main learner leaves it out
(`compensation: none`).

**Attraction between linked objects.**
- Two objects are *linked* when one follows the other more often than its frequency alone
  predicts: the excess of `transition_hat` over `freq_hat`, made symmetric, above 0.02
  (`edge_threshold`). After random-order training almost nothing is linked, so the term
  switches itself off.
- For each linked pair (*i*, *j*) with weight *w*, using the mean `out` of each object in the
  current batch (or a running centre, decay 0.95, if the object is absent):
  `w × d² × (1 − exp(−d² / 0.5))`, where *d* is the distance between the two means; averaged
  over pairs. It pulls objects that follow each other closer in `out`.

**Surprise.** `surprise = clip((L_cls / running mean of L_cls) ^ 1.5, 0.5, 3)`, running mean
with decay 0.95. The attraction counts more when classification is going worse than usual.

**Weights.** Named tokens weight 1, held tokens 0 (they add to no term).

---

## 5. Training (`training/sparse_trainer.py`, `config_sparse.yaml`)

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 0.001 |
| Batch | 64 episodes (each 180 tokens) |
| Epochs | 300, fixed; no early stopping, no best-epoch choice |
| Statistics refresh | every epoch (section 3) |
| Seed | sets the graph, the episodes, the naming and the starting weights (`torch.manual_seed`, `np.random.seed`) |
| Hardware | CPU, one thread per run; about 4–7 minutes per run |

Command for one run (every token named):

```bash
python -m training.sparse_trainer --condition zipf_sw --seed 100 --naming_rate 1.0 \
    --holding off --compensation logit --shuffle_graph --variant sg_logit_adjust
```

For sparse naming use `--naming_rate 0.3` or `0.03`.

---

## 6. How it is evaluated

- **In context:** new Zipf + small-world test episodes (same graph), test images.
- **Alone:** each test image by itself.
- **Random order:** new Uniform test episodes.
- Every object can be counted equally (`*_macro` columns). Rare = objects 9–31.
- **Context gain:** in context minus alone.

---

## 7. Results (test seeds 100–119, n = 20 per cell)

Rare objects, every object counted equally; in context = new Zipf + small-world test episodes.

### 7.1 Every token named, by training condition

From `results/logit_shuffle/tables/logitshuffle_tables.txt` (table 5):

| Training | Rare alone | Rare in context | Context gain, rare | Frequent in context |
|---|---|---|---|---|
| Uniform | 76.1 | 76.3 | +0.2 | 79.7 |
| Zipf | 74.1 | 74.7 | +0.6 | 81.0 |
| Small-world | 74.7 | 91.8 | +17.1 | 93.5 |
| Zipf + small-world | 68.5 | 91.7 | +23.2 | 94.0 |

Zipf + small-world minus Uniform, context gain for rare objects: +23.0 [+21.7, +24.2],
dz = 8.58 (table 2). No run was flagged; 2 of 80 collapsed briefly and recovered
(`logitshuffle_collapses.txt`). Zipf training uses no graph, so those models equal Study A's
logit_adjust Zipf models; only their Zipf + small-world test episodes differ.

### 7.2 Sparse naming

From `results/studyB_logit/tables/studyB_logit_tables.txt` (tables 2 and 5), holding off:

| Naming | Training | Rare alone | Rare in context | Context gain, rare |
|---|---|---|---|---|
| 30% | Uniform | 71.8 | 68.1 | −3.7 |
| 30% | Zipf + small-world | 57.8 | 86.5 | +28.8 |
| 3% | Uniform | 53.7 | 46.0 | −7.6 |
| 3% | Zipf + small-world | 39.5 | 65.5 | +26.0 |

Zipf + small-world minus Uniform, context gain for rare objects: +32.5 [+30.5, +34.4] at 30%
and +33.6 [+31.3, +35.9] at 3%. Two Uniform runs at 30% are flagged; without them the 30%
difference is +32.6 [+30.5, +34.6].

### 7.3 Against the project's main learner (original graph, no compensation)

Paired by seed, Zipf + small-world training, this set-up minus the main learner
(`results/studyB_logit/tables/compare_with_main_learner.txt`):

| Naming | Rare in context | Rare alone | Context gain, rare | Lean toward frequent answers |
|---|---|---|---|---|
| 100% | +2.8 [+2.3, +3.3] | +2.2 [+0.6, +3.7] | +0.7 [−0.9, +2.3] | −4.9 |
| 30% | +3.3 [+2.4, +4.3] | +2.5 [+0.2, +4.7] | +0.9 [−1.4, +3.2] | −5.0 |
| 3% | +6.4 [+3.7, +9.1] | +2.3 [−0.2, +4.7] | +4.1 [+1.0, +7.3] | −4.4 |

The two set-ups differ in the learner and in the graph at once; under sparse naming only this
diagonal of learner × graph has been run.

---

## 8. Carrying it to a robot arm (a proposal, untested)

The model recognises which object it is looking at, using what it has seen just before. A
reaching robot can use that in two ways: to name the object in front of it, and to anticipate
which object is likely to come next.

| In the simulation | On a robot |
|---|---|
| Token: one image every 5 s | One observation per object encounter: a camera crop of the object the arm attends to or reaches toward |
| 512-d frozen ResNet-18 features | Features from a frozen pretrained image encoder on the robot's camera crops (any encoder; keep it frozen so frequency effects come from experience, not from the encoder) |
| Episode of 180 tokens | One play session: the sequence of objects presented or attended to |
| Zipf frequencies, small-world order | A presentation schedule generated with the same code (`data/episode_sequences.py`): which object the experimenter, or a turntable, offers next |
| Shuffled graph | Decide deliberately: shuffled if what follows what should not depend on looks; the original ring (look-alikes together) if it should, as with a cup and a bottle at mealtime |
| Names (30% or 3%) | Labels given by an experimenter on some encounters, following the handling rule (most names for the session's most-handled objects) |
| The learner | The same network, trained offline on recorded sessions with the settings of section 5 |

**How the outputs could drive reaching.**
1. *Which object is this?* The scores at the current token identify the object being
   approached; with logit adjustment they are not tilted toward frequent objects.
2. *What comes next?* The GRU memory can be read by a small extra head trained to predict the
   next object, so the arm can pre-shape toward a likely next target. This head is not part of
   the tested model.
3. *Where to reach* remains the job of the robot's own controller (object pose from vision);
   this model supplies identity and expectation, not motor commands.

**Things to settle before a robot study.**
- The episode statistics should come from real play data where possible: frequencies,
  repeat rate (here 0.30 for every object), and which objects follow which.
- Real camera crops vary much more than CIFAR images; check that the frozen encoder separates
  the toys before training the learner.
- Logit adjustment needs the learner's frequency estimates, which it computes itself; keep that
  step (section 3) in any online version.
- Seeds: run each condition with many independent sessions (here 20 seeds), and compare
  structured with random-order presentation, as in this project.

---

## 9. Files

| What | Where |
|---|---|
| Network | `model/holding_model.py` |
| Loss | `model/holding_loss.py` |
| Learner's statistics | `holding/consolidation.py` |
| Episodes, graph, shuffle | `data/episode_sequences.py`, `data/transition_graph.py` |
| Naming | `data/naming_schedule.py` |
| Dataset | `data/sparse_play_dataset.py` |
| Training and evaluation | `training/sparse_trainer.py` |
| Grids | `training/run_grid.py` (`logitshuffle`) |
| Settings | `config_sparse.yaml` |
| Results | `runs_sparse/logit_shuffle/`, `results/logit_shuffle/tables/` |
