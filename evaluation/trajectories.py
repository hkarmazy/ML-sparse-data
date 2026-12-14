"""Learning curves, the embedding space during training, and collapses.

    python -m evaluation.trajectories runs_sparse/main
    python -m evaluation.trajectories runs_sparse/main --variant plain

Reads metrics.csv of every run in the folder and
    1. draws <folder>/trajectories_<variant>.png for one version of the learner:
       accuracy in validation episodes, on single images and in training, the size and
       shape of the embedding space, and the training loss, epoch by epoch, one line
       per run and a thick line for the mean of each condition. The embedding measures
       count every object equally, so conditions can be compared.
    2. finds every collapse in every run and writes <folder>/collapses.csv
    3. prints a summary of the collapses by version and condition

What counts as a collapse (fixed before the 20-seed runs)
    Validation accuracy (all objects) falls 10 points or more below the best level the
    run had reached so far. The collapse is over when accuracy is back within 2 points
    of that level.

What is measured for each collapse
    depth                level before minus the lowest level
    recovery_epochs      epochs from the lowest point back to within 2 points
    first_climb_epochs   epochs the run needed, the first time, to climb between the same
                         two levels
    savings_ratio        recovery_epochs / first_climb_epochs. Below 1 means relearning
                         was faster than first learning.
    gain                 mean accuracy over the 10 epochs after recovery minus the mean
                         over the 10 epochs before the fall. Above 0 means the run came
                         back higher than it was. This only means something where
                         learning had levelled off before the fall: a run that was still
                         climbing comes back higher anyway.
    total_var_* and separation_*   the embedding space (ICDL output space) before the
                         fall, at the lowest point, and after recovery
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

CONDITIONS = ('uniform', 'zipf', 'sw', 'zipf_sw')
LABELS = {'uniform': 'Uniform', 'zipf': 'Zipf', 'sw': 'Small-world', 'zipf_sw': 'Zipf + small-world'}
# One fixed colour and dash per condition, so the lines can be told apart without colour.
COLORS = {'uniform': '#2a78d6', 'zipf': '#eb6834', 'sw': '#1baf7a', 'zipf_sw': '#eda100'}
DASHES = {'uniform': (None, None), 'zipf': (6, 2), 'sw': (2, 1.5), 'zipf_sw': (8, 2, 2, 2)}
INK, INK_SOFT, SURFACE, GRID = '#0b0b0b', '#52514e', '#fcfcfb', '#e4e3df'
DROP, RECOVER, WINDOW = 0.10, 0.02, 10
EVENT_FIELDS = ['run_name', 'condition', 'variant', 'seed', 'naming_rate', 'number',
                'epoch_before', 'epoch_lowest', 'epoch_recovered', 'level_before',
                'level_lowest', 'depth', 'recovered', 'recovery_epochs',
                'first_climb_epochs', 'savings_ratio', 'gain', 'total_var_before',
                'total_var_lowest', 'total_var_after', 'separation_before',
                'separation_lowest', 'separation_after']


def find_collapses(epochs, acc, drop: float = DROP, recover: float = RECOVER,
                   window: int = WINDOW) -> list:
    """Every collapse in one accuracy curve. See the module docstring for the definitions.

    Args:
        epochs: the epoch of each check. acc: validation accuracy (0 to 1) at each check.

    Returns a list of dicts with index_before, index_lowest, index_recovered (None if the
    run ended before recovering) and the measures listed in the module docstring.
    """
    epochs, acc = np.asarray(epochs, dtype=float), np.asarray(acc, dtype=float)
    events, n, t, best = [], len(acc), 1, acc[0] if len(acc) else 0.0
    while t < n:
        if acc[t] > best - drop:
            best = max(best, acc[t])
            t += 1
            continue
        before, low, r = t - 1, t, t
        while r < n and acc[r] < best - recover:
            if acc[r] < acc[low]:
                low = r
            r += 1
        recovered = r < n
        first_low = int(np.argmax(acc >= acc[low]))            # first time at the lowest level
        first_high = int(np.argmax(acc >= best - recover))     # first time at the level before
        first_climb = epochs[first_high] - epochs[first_low]
        event = {'index_before': before, 'index_lowest': low,
                 'index_recovered': r if recovered else None,
                 'epoch_before': epochs[before], 'epoch_lowest': epochs[low],
                 'epoch_recovered': epochs[r] if recovered else float('nan'),
                 'level_before': best, 'level_lowest': acc[low], 'depth': best - acc[low],
                 'recovered': recovered, 'first_climb_epochs': first_climb,
                 'recovery_epochs': float('nan'), 'savings_ratio': float('nan'),
                 'gain': float('nan')}
        if recovered:
            event['recovery_epochs'] = epochs[r] - epochs[low]
            if first_climb > 0:
                event['savings_ratio'] = event['recovery_epochs'] / first_climb
            event['gain'] = (acc[r:r + window].mean()
                             - acc[max(0, before - window + 1):before + 1].mean())
        events.append(event)
        if not recovered:
            break
        best = max(best, acc[r])
        t = r + 1
    return events


def load_runs(folder: str) -> list:
    """One dict per run: its settings and its metrics.csv columns as arrays."""
    runs = []
    for path in sorted(glob.glob(os.path.join(folder, '*', 'results.json'))):
        with open(path) as f:
            r = json.load(f)
        log = os.path.join(os.path.dirname(path), 'metrics.csv')
        if not os.path.exists(log):
            continue
        with open(log) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        curves = {}
        for key in rows[0]:
            try:
                curves[key] = np.array([float(row[key]) for row in rows])
            except (TypeError, ValueError):
                pass
        runs.append({'run_name': r['run_name'], 'condition': r['condition'],
                     'variant': r.get('variant'), 'seed': r['seed'],
                     'naming_rate': r['naming_rate'], 'curves': curves,
                     'ended_in_collapse': bool(r.get('ended_in_collapse', False))})
    return runs


def collapse_events(runs: list) -> list:
    """All collapses of all runs, as rows for collapses.csv."""
    rows = []
    for run in runs:
        c = run['curves']
        for number, e in enumerate(find_collapses(c['epoch'], c['val_acc_all']), 1):
            row = {k: run[k] for k in ('run_name', 'condition', 'variant', 'seed', 'naming_rate')}
            row.update({k: e[k] for k in EVENT_FIELDS if k in e})
            row['number'] = number
            b, low, r = e['index_before'], e['index_lowest'], e['index_recovered']
            for name, column in (('total_var', 'out_total_var'), ('separation', 'out_separation')):
                if column in c:
                    row[f'{name}_before'] = c[column][max(0, b - WINDOW + 1):b + 1].mean()
                    row[f'{name}_lowest'] = c[column][low]
                    row[f'{name}_after'] = (c[column][r:r + WINDOW].mean() if r is not None
                                            else float('nan'))
            rows.append(row)
    return rows


def _median(values) -> float:
    values = [v for v in values if np.isfinite(v)]
    return float(np.median(values)) if values else float('nan')


def _show(value: float, spec: str, width: int) -> str:
    """A number in its column, or a dash when there is nothing to report."""
    return format(value, spec).rjust(width) if np.isfinite(value) else '-'.rjust(width)


def print_summary(runs: list, events: list) -> None:
    print("Collapses: validation accuracy falls 10 points or more below the run's best so far.")
    print(f"  {'naming':>6} {'learner':<13} {'condition':<9} {'runs':>5} {'with a':>7} "
          f"{'events':>7} {'depth':>6} {'epochs to':>10} {'first':>7} {'savings':>8} "
          f"{'gain':>6} {'ended in':>9}")
    print(f"  {'':>6} {'':<13} {'':<9} {'':>5} {'collapse':>7} {'':>7} {'(pts)':>6} "
          f"{'recover':>10} {'climb':>7} {'ratio':>8} {'(pts)':>6} {'collapse':>9}")
    cells = sorted({(r['naming_rate'], r['variant'], r['condition']) for r in runs},
                   key=lambda k: (-k[0], str(k[1]), CONDITIONS.index(k[2])))
    for rate, variant, condition in cells:
        cell = [r for r in runs if (r['naming_rate'], r['variant'], r['condition'])
                == (rate, variant, condition)]
        ev = [e for e in events if (e['naming_rate'], e['variant'], e['condition'])
              == (rate, variant, condition)]
        ended = sum(r['ended_in_collapse'] for r in cell)
        print(f"  {100 * rate:5.0f}% {str(variant):<13} {condition:<9} {len(cell):>5} "
              f"{len({e['run_name'] for e in ev}):>7} {len(ev):>7} "
              f"{_show(100 * _median([e['depth'] for e in ev]), '.1f', 6)} "
              f"{_show(_median([e['recovery_epochs'] for e in ev]), '.0f', 10)} "
              f"{_show(_median([e['first_climb_epochs'] for e in ev]), '.0f', 7)} "
              f"{_show(_median([e['savings_ratio'] for e in ev]), '.2f', 8)} "
              f"{_show(100 * _median([e['gain'] for e in ev]), '+.1f', 6)} {ended:>9}")
    print("  Depth, epochs, ratio and gain are medians over the events of the cell (- = no event).")
    print("  Savings ratio below 1: relearning was faster than first learning. Gain above 0: the run")
    print("  came back higher, which only means something where learning had levelled off before.")
    later = [e for e in events if e['number'] > 1]
    if later:
        first = {e['run_name']: e['depth'] for e in events if e['number'] == 1}
        change = [e['depth'] - first[e['run_name']] for e in later if e['number'] == 2]
        print(f"  Runs with a second collapse: {len(change)}. Second minus first depth, "
              f"median {100 * _median(change):+.1f} points (below 0 = the second was shallower).")


def draw(runs: list, variant: str, rate: float, path: str) -> bool:
    """Six panels for one version of the learner. Returns False if there is nothing to draw."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, so no picture was drawn:  pip install matplotlib")
        return False
    chosen = [r for r in runs if r['variant'] == variant and r['naming_rate'] == rate]
    if not chosen:
        return False
    panels = [('val_acc_all', 'All objects in validation episodes (%)', 100, 'linear'),
              ('val_acc_rare', 'Rare objects in validation episodes (%)', 100, 'linear'),
              ('alone_acc_rare', 'Rare objects alone (%)', 100, 'linear'),
              ('train_acc', 'Training accuracy (%)', 100, 'linear'),
              ('out_total_var', 'Total variance of the embedding space (log scale)', 1, 'log'),
              ('out_separation', 'Separation: between objects / within objects', 1, 'linear'),
              ('out_eff_dim', 'Effective dimensions', 1, 'linear'),
              ('loss_cls', 'Classification loss in training (log scale)', 1, 'log')]
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK_SOFT, 'text.color': INK,
                         'axes.labelcolor': INK_SOFT, 'xtick.color': INK_SOFT,
                         'ytick.color': INK_SOFT, 'font.family': 'sans-serif'})
    fig, axes = plt.subplots(2, 4, figsize=(21, 8.5), facecolor=SURFACE)
    for ax, (key, title, scale, yscale) in zip(axes.ravel(), panels):
        ax.set_facecolor(SURFACE)
        for condition in CONDITIONS:
            group = [r['curves'] for r in chosen
                     if r['condition'] == condition and key in r['curves']]
            if not group:
                continue
            for c in group:
                ax.plot(c['epoch'], scale * c[key], color=COLORS[condition], lw=0.6, alpha=0.3)
            length = min(len(c[key]) for c in group)
            mean = scale * np.mean([c[key][:length] for c in group], axis=0)
            line, = ax.plot(group[0]['epoch'][:length], mean, color=COLORS[condition], lw=2,
                            solid_capstyle='round', label=f"{LABELS[condition]} (n = {len(group)})")
            if DASHES[condition][0] is not None:
                line.set_dashes(DASHES[condition])
        ax.set_title(title, loc='left', fontsize=10.5, color=INK, pad=8)
        ax.set_yscale(yscale)
        ax.set_xlabel('Epoch')
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.955), handlelength=3.5)
    fig.suptitle(f"Learning and the embedding space during training: learner '{variant}', "
                 f"{100 * rate:.0f}% of tokens named. Thin lines are single runs, thick lines the mean.",
                 x=0.012, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return True


def main(argv=None) -> list:
    argv = sys.argv[1:] if argv is None else list(argv)
    options = {'--variant': 'full', '--rate': '1.0'}
    for flag in list(options):
        if flag in argv:
            i = argv.index(flag)
            options[flag] = argv[i + 1]
            del argv[i:i + 2]
    no_plot = '--no_plot' in argv
    argv = [a for a in argv if not a.startswith('--')]
    folder = argv[0] if argv else 'runs_sparse/main'
    runs = load_runs(folder)
    if not runs:
        print(f"No runs with a metrics.csv found under {folder}/")
        return []
    events = collapse_events(runs)
    with open(os.path.join(folder, 'collapses.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=EVENT_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(events)
    print(f"{len(runs)} runs, {len(events)} collapses -> {os.path.join(folder, 'collapses.csv')}\n")
    print_summary(runs, events)
    if not no_plot:
        variant, rate = options['--variant'], float(options['--rate'])
        picture = os.path.join(folder, f"trajectories_{variant}.png")
        if draw(runs, variant, rate, picture):
            print(f"\nPicture: {picture}")
        else:
            versions = sorted({str(r['variant']) for r in runs})
            print(f"\nNo picture: no runs of learner '{variant}' at {100 * rate:.0f}% naming. "
                  f"Versions here: {', '.join(versions)}")
    return events


if __name__ == '__main__':
    main()
