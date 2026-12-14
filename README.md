# ML-sparse-data

Learning to recognise rare objects from the statistics of children's play, with sparse names.

A learner sees play sessions as sequences of images in which some objects are frequent and
some rare (Zipf frequencies), objects follow each other along a small-world graph, and only
some images are named. This repository holds the code and results for one set-up: a learner
with **logit adjustment** trained on episodes whose small-world graph is **shuffled**, so
that who follows whom does not depend on how objects look.

A full description of the architecture, the loss, the training and how the set-up could be
carried to a robot arm is in [`docs/logit_adjust_shuffled_graph.md`](docs/logit_adjust_shuffled_graph.md).

## Results in brief

Test seeds 100–119 (20 independent runs per cell). Rare objects (ranks 10–32), every object
counted equally. *Alone* = each test image by itself; *in context* = inside new Zipf +
small-world test episodes.

**Set 1 — every token named, four training conditions**
(`results/logit_shuffle/tables/logitshuffle_tables.txt`, table 5)

| Training | Rare alone | Rare in context | Context gain |
|---|---|---|---|
| Uniform | 76.1 | 76.3 | +0.2 |
| Zipf | 74.1 | 74.7 | +0.6 |
| Small-world | 74.7 | 91.8 | +17.1 |
| Zipf + small-world | 68.5 | 91.7 | +23.2 |

**Set 2 — sparse naming, Uniform against Zipf + small-world**
(`results/studyB_logit/tables/studyB_logit_tables.txt`, table 5; 100% from set 1)

| Naming | Uniform: alone / in context | Zipf + SW: alone / in context | Zipf + SW minus Uniform, context gain [95% CI] |
|---|---|---|---|
| 100% | 76.1 / 76.3 | 68.5 / 91.7 | +23.0 [+21.7, +24.2] |
| 30% | 71.8 / 68.1 | 57.8 / 86.5 | +32.5 [+30.5, +34.4] |
| 3% | 53.7 / 46.0 | 39.5 / 65.5 | +33.6 [+31.3, +35.9] |

Bar graphs of both sets: `results/logit_shuffle_results.html` (open it in a browser).

## Install

Python 3.10 or newer (the results used Python 3.15.2 and the versions in `requirements.txt`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests_sparse        # expect: 94 passed
```

The tests run on made-up features and need no data.

## Image features

The learner reads 512-number features of CIFAR-100 images from a frozen ResNet-18 pretrained
on ImageNet. They are not in this repository (about 200 MB). To make them:

```bash
pip install torchvision                                      # needed only for this step
python -m data.cifar_features --cache_dir data/cifar_cache   # downloads CIFAR-100 and the ResNet-18 weights
python -m data.sparse_play_dataset                           # prints "as expected" twice when the features are right
```

The augmented training features are drawn without a fixed seed, so regenerated features will
not match the ones used for the results bit for bit; expect small differences in the numbers.
The checksums of the feature files actually used are in [`PROVENANCE.md`](PROVENANCE.md).

## Reproduce

Each grid runs one process per CPU core (`--workers`); a run takes about 4–7 minutes on one
core. Runs that already have a `results.json` are skipped, so an interrupted grid can simply
be started again.

**Set 1: every token named; Uniform, Zipf, small-world, Zipf + small-world** (80 runs)

```bash
python -m training.run_grid --grid logitshuffle      --seeds 100-119 --workers 16   # Uniform, Zipf + SW
python -m training.run_grid --grid logitshuffle_rest --seeds 100-119 --workers 16   # Zipf, small-world
python -m evaluation.aggregate_sparse runs_sparse/logit_shuffle
python -m evaluation.trajectories    runs_sparse/logit_shuffle --variant sg_logit_adjust
```

**Set 2: naming 30% and 3%; Uniform against Zipf + small-world** (80 runs)

```bash
python -m training.run_grid --grid studyB_logit --seeds 100-119 --workers 16
python -m evaluation.aggregate_sparse runs_sparse/studyB_logit_shuffle
python -m evaluation.trajectories    runs_sparse/studyB_logit_shuffle --variant sg_logit_adjust_noholding
```

**Bar graphs of both sets**

```bash
python results/scripts/build_logit_shuffle_page.py     # writes results/logit_shuffle_results.html
```

`aggregate_sparse` prints six tables and writes `summary.csv` in the run folder. Run it with
`--drop_flagged` to leave out runs that ended more than 10 points below their own best; that
option rewrites `summary.csv` without them, so run the plain version last.

**Optional: comparison with the project's main learner** (no logit adjustment, original
graph). This needs its runs too (`--grid studyB`, 120 runs, and `--grid logitshuffle` for
100%), then `python results/scripts/compare_sparse_setups.py`. The comparison in
`results/studyB_logit/tables/compare_with_main_learner.txt` and
`results/logit_shuffle/tables/paired_2x2.txt` came from those runs.

One run by hand:

```bash
python -m training.sparse_trainer --condition zipf_sw --seed 100 --naming_rate 0.03 \
    --holding off --compensation logit --shuffle_graph --variant sg_logit_adjust_noholding
```

## What is where

| Path | What |
|---|---|
| `config_sparse.yaml` | every setting |
| `data/episode_sequences.py` | play episodes: Zipf frequencies, small-world order, the graph shuffle |
| `data/naming_schedule.py` | which tokens are named (the toy-play handling rule) |
| `data/sparse_play_dataset.py` | the dataset |
| `data/cifar_features.py`, `data/cifar_class_selection.py`, `data/transition_graph.py` | features, the 32 classes, the small-world graph |
| `model/holding_model.py`, `model/holding_loss.py` | the network and the loss (logit adjustment: `compensation: logit`) |
| `holding/consolidation.py` | the learner's own frequency and transition estimates |
| `training/sparse_trainer.py`, `training/run_grid.py` | one run, and grids of runs |
| `evaluation/aggregate_sparse.py`, `evaluation/trajectories.py` | tables, learning curves and collapses |
| `tests_sparse/` | tests |
| `results/` | the tables behind the numbers above, and the bar-graph page |

The code also contains other learner versions and grids used elsewhere in the project (for
example the landscape head); they are covered by the tests but are not part of the results
reported here.

## Notes

Interactive demo pages for this project (training landscape, embedding space in 3D,
result bars and more): [all embedding-landscape demos](https://hkarmazy.github.io/embedding-landscape-demos/)
([source](https://github.com/hkarmazy/embedding-landscape-demos)).

## Provenance

This repository starts a fresh history. How and when each result set was fixed before it ran
is recorded in [`PROVENANCE.md`](PROVENANCE.md).
