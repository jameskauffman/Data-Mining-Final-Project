"""Frequent Itemsets tuning, benchmarking, and figures for the Spotify project.

"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

RESULTS = Path('results/frequent_itemsets_sweep.csv')
FIGURES = Path('figures')
FIELDNAMES = [
    'stage', 'size', 'split', 'min_support', 'min_confidence', 'max_tracks',
    'recall_mean', 'recall_ci_low', 'recall_ci_high', 'ndcg_mean',
    'ndcg_ci_low', 'ndcg_ci_high', 'r_precision_mean', 'hit_rate_mean',
    'fit_time_s', 'mean_query_time_s', 'peak_rss_mb', 'total_wall_time_s',
    'n_test', 'n_tracks_kept'
]


def child_run(args):
    # Import heavy libraries in the child so each run gets a fresh memory baseline.
    from src.run_experiment import run_once
    p = {
        'min_support': args.min_support,
        'min_confidence': args.min_confidence,
        'max_tracks': args.max_tracks,
    }
    result = run_once(
        method='frequent_itemsets', size=args.size, k=500,
        processed_dir=Path('data/processed'),
        split_path=Path('data/processed/split.npz' if args.test else
                        'data/processed/split_val.npz'),
        min_track_count=5, params=p)
    print('FI_RESULT_JSON:' + json.dumps(result), flush=True)


def run_isolated(stage, size, support, confidence, tracks, test=False):
    cmd = [sys.executable, '-m', 'src.tune_frequent_itemsets', '--worker', '--size', size,
           '--min-support', str(support), '--min-confidence', str(confidence),
           '--max-tracks', str(tracks)]
    if test:
        cmd.append('--test')
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    target = psutil.Process(proc.pid)
    peak = 0
    while proc.poll() is None:
        try:
            peak = max(peak, target.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.04)
    try:
        peak = max(peak, target.memory_info().rss)
    except psutil.NoSuchProcess:
        pass
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f'Experiment failed: {cmd}\n{err}\n{out}')
    lines = [l[len('FI_RESULT_JSON:'):] for l in out.splitlines()
             if l.startswith('FI_RESULT_JSON:')]
    if not lines:
        raise RuntimeError('No result JSON received. stdout:\n' + out)
    r = json.loads(lines[-1])
    return {
        'stage': stage, 'size': size,
        'split': 'test' if test else 'validation',
        'min_support': support, 'min_confidence': confidence,
        'max_tracks': tracks,
        'recall_mean': r['recall_mean'],
        'recall_ci_low': r['recall_ci_low'],
        'recall_ci_high': r['recall_ci_high'],
        'ndcg_mean': r['ndcg_mean'],
        'ndcg_ci_low': r['ndcg_ci_low'],
        'ndcg_ci_high': r['ndcg_ci_high'],
        'r_precision_mean': r['r_precision_mean'],
        'hit_rate_mean': r['hit_rate_mean'],
        'fit_time_s': r['fit_time_s'],
        'mean_query_time_s': r['mean_query_time_s'],
        'peak_rss_mb': round(peak / 1e6, 1),
        'total_wall_time_s': round(time.perf_counter() - start, 3),
        'n_test': r['n_test'], 'n_tracks_kept': r['n_tracks_kept'],
    }


def append_row(row):
    RESULTS.parent.mkdir(exist_ok=True, parents=True)
    header = not RESULTS.exists() or RESULTS.stat().st_size == 0
    with RESULTS.open('a', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if header:
            writer.writeheader()
        writer.writerow(row)


def read_rows():
    if not RESULTS.exists():
        return []
    with RESULTS.open(newline='') as fh:
        return list(csv.DictReader(fh))


def key_of(row):
    return (row['stage'], row['size'], row['split'],
            str(int(row['min_support'])),
            format(float(row['min_confidence']), '.8g'),
            str(int(row['max_tracks'])))


def existing_keys():
    return {key_of(r) for r in read_rows()}


def execute(stage, size, support, confidence, tracks, test=False):
    target = (stage, size, 'test' if test else 'validation', str(support),
              format(confidence, '.8g'), str(tracks))
    if target in existing_keys():
        print('SKIP already recorded:', target, flush=True)
        return
    print(f'RUN {stage}: {size}, support={support}, confidence={confidence}, '
          f'tracks={tracks}, split={"test" if test else "validation"}', flush=True)
    row = run_isolated(stage, size, support, confidence, tracks, test=test)
    append_row(row)
    print(f'  recall={row["recall_mean"]:.4f}, ndcg={row["ndcg_mean"]:.4f}, '
          f'fit={row["fit_time_s"]:.3f}s, peak RSS={row["peak_rss_mb"]:.0f} MB',
          flush=True)


def best_validation():
    rows = [r for r in read_rows() if r['stage'] == 'tune' and
            r['size'] == '100k' and r['split'] == 'validation']
    if not rows:
        raise SystemExit('No 100k tuning rows. Run --tune first.')
    # Primary metric Recall@500, secondary NDCG@500.
    r = max(rows, key=lambda row: (float(row['recall_mean']),
                                   float(row['ndcg_mean'])))
    return (int(r['min_support']), float(r['min_confidence']),
            int(r['max_tracks']))


def make_figures():
    import matplotlib.pyplot as plt
    rows = read_rows()
    val = [r for r in rows if r['split'] == 'validation']
    if not val:
        print('No validation rows to plot.')
        return
    FIGURES.mkdir(exist_ok=True)
    # Scatter: accuracy vs memory; track limit encoded by annotation.
    tune = [r for r in val if r['stage'] == 'tune' and r['size'] == '100k']
    if tune:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter([float(r['peak_rss_mb']) for r in tune],
                   [float(r['recall_mean']) for r in tune])
        for r in tune:
            ax.annotate(f"{r['max_tracks']}/{r['min_support']}/{r['min_confidence']}",
                        (float(r['peak_rss_mb']), float(r['recall_mean'])),
                        fontsize=6, xytext=(3, 3), textcoords='offset points')
        ax.set(xlabel='Peak total-process RSS (MB)', ylabel='Recall@500',
               title='Frequent Itemsets: accuracy vs memory (100k validation)')
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(FIGURES / 'itemsets_tuning_tradeoff.png', dpi=180)
        plt.close(fig)
    scaling = [r for r in val if r['stage'] == 'scaling']
    order = ['10k', '100k', 'full']
    lookup = {r['size']: r for r in scaling}
    if all(s in lookup for s in order):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(order, [float(lookup[s]['recall_mean']) for s in order], marker='o')
        ax.set(xlabel='Number of training playlists', ylabel='Recall@500',
               title='Frequent Itemsets: accuracy with more training data')
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(FIGURES / 'itemsets_recall_scaling.png', dpi=180)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(order, [float(lookup[s]['fit_time_s']) for s in order], marker='o')
        ax.set(xlabel='Number of training playlists', ylabel='Fit time (seconds)',
               title='Frequent Itemsets: fit time with more training data')
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(FIGURES / 'itemsets_fit_scaling.png', dpi=180)
        plt.close(fig)
    print('Figures saved in figures/ (when matching result rows exist).')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--tune', action='store_true', help='Sweep 100k validation configs')
    g.add_argument('--scale', action='store_true', help='Best config on 10k/100k/full validation')
    g.add_argument('--final-test', action='store_true', help='Final test split, once only')
    g.add_argument('--plots', action='store_true', help='Create comparison figures')
    g.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--size', choices=['10k','100k','full'], default='100k')
    parser.add_argument('--min-support', type=int, default=20)
    parser.add_argument('--min-confidence', type=float, default=0.05)
    parser.add_argument('--max-tracks', type=int, default=2000)
    parser.add_argument('--test', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        child_run(args)
    elif args.tune:
        # 12 controlled configurations. Expand only after reviewing memory.
        for sup, conf, tracks in itertools.product(
                (10, 20, 40), (0.02, 0.05), (1000, 2000)):
            execute('tune', '100k', sup, conf, tracks)
        print('Best 100k validation parameters:', best_validation())
        make_figures()
    elif args.scale:
        p = best_validation()
        print('Scaling with selected parameters:', p)
        for size in ('10k', '100k', 'full'):
            execute('scaling', size, *p)
        make_figures()
    elif args.final_test:
        p = (10, 0.02, 5000)
        # Final selected configuration, chosen using validation only.
        for size in ('10k', '100k', 'full'):
            execute('final_test', size, *p, test=True)
        print('Final test complete; do not change parameters based on these results.')
    elif args.plots:
        make_figures()


if __name__ == '__main__':
    main()
