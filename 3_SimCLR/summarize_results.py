# -*- coding: utf-8 -*-

"""
    Collect `{best,last}_history.json` over seeds and report the median (team protocol) / mean / std.
    Usage:  python summarize_results.py --checkpoint_root ./checkpoints --which best_f1
"""

import os
import glob
import json
import argparse

import numpy as np
import pandas as pd


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_root', type=str, default='./checkpoints')
    parser.add_argument('--which', type=str, default='best_f1', choices=('best', 'best_f1', 'last'),
                        help="best: min valid loss (WaPIRL) | best_f1: max valid macro-F1 (team) | last")
    args = parser.parse_args()

    rows = []
    pattern = os.path.join(args.checkpoint_root, 'wm811k', '*', '*', 'train_*', 'seed_*', '*', f'{args.which}_history.json')
    for path in glob.glob(pattern):
        parts = os.path.normpath(path).split(os.sep)
        task, ratio, seed = parts[-6], parts[-4], parts[-3]
        with open(path) as f:
            h = json.load(f)
        row = dict(task=task, label=ratio, seed=int(seed.replace('seed_', '')), epoch=h['epoch'],
                   valid_f1=h['f1']['valid'], test_f1=h['f1']['test'], test_acc=h['accuracy']['test'])
        row.update({f'recall_{k}': v for k, v in h['test_class_recall'].items()})
        rows.append(row)

    if not rows:
        raise SystemExit(f'No results found under {pattern}')

    df = pd.DataFrame(rows).sort_values(['task', 'label', 'seed'])
    df.to_csv(os.path.join(args.checkpoint_root, f'summary_{args.which}_per_seed.csv'), index=False)

    metrics = [c for c in df.columns if c not in ('task', 'label', 'seed', 'epoch')]
    summary = df.groupby(['task', 'label'])[metrics].agg(['median', 'mean', 'std'])
    summary.insert(0, ('n_seeds', ''), df.groupby(['task', 'label']).size())
    summary.to_csv(os.path.join(args.checkpoint_root, f'summary_{args.which}.csv'))

    with pd.option_context('display.width', 200, 'display.max_columns', 20, 'display.float_format', '{:.4f}'.format):
        print(df.groupby(['task', 'label'])[['valid_f1', 'test_f1', 'test_acc']].agg(['median', 'mean', 'std']))
