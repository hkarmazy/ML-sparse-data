"""Run a whole set of training runs side by side, one CPU core each.

    python -m training.run_grid --grid smoke                       # 2 tiny runs, a few minutes
    python -m training.run_grid --grid baseline --seeds 0-3 --workers 16
    python -m training.run_grid --grid base --seeds 100-119 --workers 16
    python -m training.run_grid --grid sim1 --dry_run              # list the runs, start nothing

A run that already has a results.json is skipped, so repeating a command after an
interruption carries on where it stopped. Each run writes its own log.txt.

Grids
    smoke     does everything work? (3 epochs)
    baseline  settings (done). Every token named, four conditions, five versions: the
              prior as input, as a probability or absent, and without the attraction term
    base      the base-model study. Every token named, four conditions, six learners: the
              learner, the plain one (no attraction term), one with an explicit prior,
              and three that make up for rarity
    pilot     Uniform and Zipf-SW x naming 30/10/3% x holding on/off
    threshold Uniform and Zipf-SW x naming 10/3% x holding threshold 0.9 (full), 0.8, 0.4
    sim1      Simulation 1: four conditions x naming 30/10/3%, plus every token named
    sim2      Simulation 2: Uniform and Zipf-SW at 10% naming x ten versions of the learner
    studyB    Study B as decided: Uniform and Zipf-SW x naming 100/30/3% x holding off
    graphshuffle  control: every token named, Uniform and Zipf-SW, small-world graph shuffled
    studyC_pilot  Study C pilot: Uniform and Zipf-SW x full, landscape, landscape_flow (seeds 0-3)
    studyC_pilot2 Study C pilot 2, shuffled graph: full, landscape, landscape with fixed scale, and with flow
base, sim1 and sim2 write to the same folder, so the runs they share are done once.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = ['uniform', 'zipf', 'sw', 'zipf_sw']
PAIR = ['uniform', 'zipf_sw']

# Versions of the learner. 'full' is config_sparse.yaml as it stands.
VARIANTS = {
    'full':         [],
    # the explicit prior (what follows what, as a table)
    'no_prior':     ['--prior_mode', 'none'],
    'input_prior':  ['--prior_mode', 'input'],
    'bayes_prior':  ['--prior_mode', 'bayes'],
    'with_prior':   ['--prior_mode', 'bayes'],
    # the attraction term
    'plain':        ['--lambda2', '0', '--prior_mode', 'none'],     # cross-entropy only
    'ce_only':      ['--lambda2', '0', '--prior_mode', 'none'],     # same as plain (settings runs)
    'no_attract':   ['--lambda2', '0', '--prior_mode', 'input'],
    # comparison learners that make up for rarity
    'icdl_depth':   ['--compensation', 'pull'],
    'depth_weight': ['--compensation', 'weight'],
    'logit_adjust': ['--compensation', 'logit'],
    # holding
    'no_holding':   ['--holding', 'off'],
    'classifier':   ['--holding', 'classifier'],
    'no_context':   ['--context_power', '0'],
    'backward':     ['--hold_mode', 'backward'],
    'forward':      ['--hold_mode', 'forward'],
    'every1':       ['--consolidate_every', '1'],
    'every8':       ['--consolidate_every', '8'],
    'anchors':      ['--holding', 'anchors', '--hold_threshold', '0.7'],
    'oracle_stats': ['--stats', 'oracle'],
    # the holding threshold as a reported variable ('full' keeps config_sparse.yaml: 0.9)
    'thr040':       ['--hold_threshold', '0.4'],
    'thr080':       ['--hold_threshold', '0.8'],
    # control: the small-world graph with its node labels shuffled (see data.episode_sequences.sw_graph)
    'shuffled_graph': ['--shuffle_graph'],
    # Study C: the classifier as a landscape of valleys (stage 1), and drops that flow on it (stage 2)
    'landscape':      ['--head', 'landscape'],
    'landscape_flow': ['--head', 'landscape', '--flow_steps', '5'],
    # Study C, second pilot: the shuffled graph throughout, and the landscape with a fixed scale
    'sg_full':                ['--shuffle_graph'],
    'sg_landscape':           ['--shuffle_graph', '--head', 'landscape'],
    'sg_landscape_norm':      ['--shuffle_graph', '--head', 'landscape', '--normalise_out'],
    'sg_landscape_norm_flow': ['--shuffle_graph', '--head', 'landscape', '--normalise_out',
                               '--flow_steps', '5'],
    # Study C, third pilot: depth tied to the learner's own frequency estimate (a comparison)
    'sg_landscape_tied':      ['--shuffle_graph', '--head', 'landscape', '--depth', 'tied'],
    # logit_adjust on the shuffled graph (the missing cell of learner x graph)
    'sg_logit_adjust':        ['--compensation', 'logit', '--shuffle_graph'],
    'sg_logit_adjust_noholding': ['--compensation', 'logit', '--shuffle_graph', '--holding', 'off'],
}

# grid -> (output folder, list of (conditions, naming rates, variants), extra arguments)
GRIDS = {
    'smoke':    ('runs_sparse/smoke', [(PAIR, [0.10], ['full'])], ['--epochs', '3',
                                                                   '--hold_warmup', '1']),
    'baseline': ('runs_sparse/baseline',
                 [(ALL, [1.0], ['input_prior', 'bayes_prior', 'no_prior', 'no_attract',
                                'ce_only'])], []),
    'base':     ('runs_sparse/main',
                 [(ALL, [1.0], ['full', 'plain', 'with_prior', 'icdl_depth', 'depth_weight',
                                'logit_adjust'])], []),
    'pilot':    ('runs_sparse/pilot', [(PAIR, [0.30, 0.10, 0.03], ['full', 'no_holding'])], []),
    'threshold': ('runs_sparse/pilot_threshold',
                  [(PAIR, [0.10, 0.03], ['full', 'thr040', 'thr080'])], []),
    'sim1':     ('runs_sparse/main', [(ALL, [0.30, 0.10, 0.03], ['full']),
                                      (ALL, [1.0], ['full'])], []),
    'sim2':     ('runs_sparse/main',
                 [(PAIR, [0.10], ['full', 'no_holding', 'classifier', 'no_context',
                                  'backward', 'forward', 'every1', 'every8', 'anchors',
                                  'oracle_stats'])], []),
    # Study B as decided on 30 November 2026: holding off (the no_holding version; the
    # config still says holding: method: prototype, which the other grids rely on),
    # Uniform and Zipf-SW, naming 100%, 30% and 3%, epochs from config_sparse.yaml (300).
    # The 100% runs repeat Study A's full runs for these two conditions.
    'studyB':   ('runs_sparse/studyB', [(PAIR, [1.0, 0.30, 0.03], ['no_holding'])], []),
    # Control for look-alike neighbours: every token named, Uniform and Zipf-SW, the graph's node
    # labels shuffled. Compare with the full runs in runs_sparse/main (same seeds, same code).
    'graphshuffle': ('runs_sparse/graph_shuffle', [(PAIR, [1.0], ['shuffled_graph'])], []),
    # Study C pilot: every token named, Uniform and Zipf-SW, today's learner against the landscape
    # head without and with flow. Settings seeds only until the Study C freeze.
    'studyC_pilot': ('runs_sparse/studyC_pilot', [(PAIR, [1.0], ['full', 'landscape', 'landscape_flow'])], []),
    # Study C, second pilot, on the shuffled graph (decided 1 December 2026). Settings seeds only.
    'studyC_pilot2': ('runs_sparse/studyC_pilot2',
                      [(PAIR, [1.0], ['sg_full', 'sg_landscape', 'sg_landscape_norm', 'sg_landscape_norm_flow'])], []),
    # Study C, third pilot: tied depth, shuffled graph; compare with studyC_pilot2 (same seeds and graph)
    'studyC_pilot3': ('runs_sparse/studyC_pilot3', [(PAIR, [1.0], ['sg_landscape_tied'])], []),
    # logit_adjust on the shuffled graph, every token named; compare with runs_sparse/main
    # (full, logit_adjust) and runs_sparse/graph_shuffle (full) on the same test seeds
    'logitshuffle': ('runs_sparse/logit_shuffle', [(PAIR, [1.0], ['sg_logit_adjust'])], []),
    # Set 1 completed (3 December 2026): the same set-up with Zipf and small-world training,
    # into the same folder, so runs_sparse/logit_shuffle holds all four conditions
    'logitshuffle_rest': ('runs_sparse/logit_shuffle', [(['zipf', 'sw'], [1.0], ['sg_logit_adjust'])], []),
    # Study B extension (decided 1 December 2026): logit_adjust on the shuffled graph under sparse
    # naming, holding off, Uniform and Zipf-SW, 30% and 3%; the 100% cell is the logitshuffle grid.
    'studyB_logit': ('runs_sparse/studyB_logit_shuffle', [(PAIR, [0.30, 0.03], ['sg_logit_adjust_noholding'])], []),
}


def parse_seeds(text: str) -> list:
    """'0-11' -> [0, ..., 11];  '0,3,5' -> [0, 3, 5]."""
    seeds = []
    for part in text.split(','):
        if '-' in part:
            a, b = part.split('-')
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def build_runs(grid: str, seeds: list, output_dir: str | None = None,
               passthrough: list | None = None) -> list:
    """List of (run_name, run_dir, command) for a grid."""
    default_dir, cells, extra = GRIDS[grid]
    out = output_dir or default_dir
    runs, seen = [], set()
    for conditions, rates, variants in cells:
        for condition in conditions:
            for rate in rates:
                for variant in variants:
                    for seed in seeds:
                        name = f"{condition}_r{int(round(100 * rate)):03d}_{variant}_s{seed}"
                        if name in seen:
                            continue
                        seen.add(name)
                        cmd = [sys.executable, '-m', 'training.sparse_trainer',
                               '--condition', condition, '--seed', str(seed),
                               '--naming_rate', str(rate), '--variant', variant,
                               '--run_name', name, '--output_dir', out, '--threads', '1']
                        cmd += VARIANTS[variant] + extra + (passthrough or [])
                        if rate >= 1.0 and '--holding' not in cmd:
                            cmd += ['--holding', 'off']      # every token named: nothing to hold
                        runs.append((name, os.path.join(out, name), cmd))
    return runs


def run_one(name: str, run_dir: str, cmd: list) -> tuple:
    os.makedirs(os.path.join(REPO_ROOT, run_dir), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    start = time.time()
    with open(os.path.join(REPO_ROOT, run_dir, 'log.txt'), 'w') as log:
        code = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    return name, code, time.time() - start


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Run a grid of sparse-naming runs in parallel')
    p.add_argument('--grid', required=True, choices=sorted(GRIDS))
    p.add_argument('--seeds', default='0-11', help="e.g. 0-11 or 0,1,2")
    p.add_argument('--workers', type=int, default=12, help='runs at the same time')
    p.add_argument('--output_dir', default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--feature_cache_dir', default=None)
    p.add_argument('--config', default=None)
    p.add_argument('--dry_run', action='store_true')
    args = p.parse_args(argv)

    passthrough = []
    for flag in ('epochs', 'feature_cache_dir', 'config'):
        value = getattr(args, flag)
        if value is not None:
            passthrough += [f'--{flag}', str(value)]
    seeds = [0] if args.grid == 'smoke' else parse_seeds(args.seeds)
    runs = build_runs(args.grid, seeds, args.output_dir, passthrough)
    todo = [r for r in runs
            if not os.path.exists(os.path.join(REPO_ROOT, r[1], 'results.json'))]
    print(f"{args.grid}: {len(runs)} runs, {len(runs) - len(todo)} already finished, "
          f"{len(todo)} to do, {args.workers} at a time")
    if args.dry_run:
        for _, _, cmd in todo:
            print(' '.join(cmd[1:]))
        return 0

    failed, start = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, *r) for r in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            name, code, seconds = fut.result()
            if code != 0:
                failed.append(name)
            print(f"[{i}/{len(todo)}] {name} {'ok' if code == 0 else 'FAILED'} "
                  f"({seconds / 60:.1f} min; {(time.time() - start) / 60:.0f} min so far)",
                  flush=True)
    if failed:
        print(f"{len(failed)} runs failed. Read log.txt in: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
