# Provenance

The results in this repository were produced in a private research repository. This
repository starts a fresh history with only the published files. The record below is copied
from that history: settings were frozen in a commit before the runs they govern existed.

| Date (2026) | Private commit | What it fixed or recorded |
|---|---|---|
| 19 Nov 15:32 | `8c54f76` | Settings frozen for Study A: `config_sparse.yaml` with sha256 `ff3e8b611af953ad5ef457e1537602b6c5d72a30db6ebe7f3fa7268ecd16b2d4`, unchanged in every later set |
| 1 Dec 12:33 | `2456c58` | The graph shuffle (`--shuffle_graph`) added, with tests |
| 1 Dec 14:28 | `a5b9b4f` | Grid `logitshuffle` (set 1: Uniform, Zipf + SW at 100%). These 40 runs had no freeze commit of their own; they used the frozen config with `--compensation logit --shuffle_graph` |
| 1 Dec 15:17 | `9e2d710` | Settings frozen for set 2 (`studyB_logit`: 30% and 3% naming), before its runs existed |
| 1 Dec 15:54 | `dc9da69` | Set 2 results: 80 runs, none failed, 2 flagged |
| 3 Dec 11:00 | `7863619` | Settings frozen for completing set 1 (`logitshuffle_rest`: Zipf and small-world), before its runs existed |
| 3 Dec 11:30 | `cfcc73a` | Set 1 complete: 80 runs, none failed, none flagged |

Seeds 0–3 were used only for choosing settings; seeds 100–119 only for the results above.
The number of seeds (20) was decided before the runs.

## Feature files used

sha256 of the CIFAR-100 feature files the results were computed from:

| File | Bytes | sha256 |
|---|---|---|
| `data/cifar_cache/train_features.pt` | 196,617,202 | `d11622d1bc85565b2ecb51c9be029ab30b850a4cbb6157285afcdb0d57b5868c` |
| `data/cifar_cache/test_features.pt` | 6,562,702 | `c49bd6de684384171192243593cb93b61f9d1bde5d62c9d7cf7101ec85fd3552` |

## Software

Python 3.15.2 and PyTorch on CPU (macOS, Apple M2 Ultra), one thread per run.
