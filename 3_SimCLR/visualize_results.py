# -*- coding: utf-8 -*-

"""
    [team] Figures for the final report (proposal 3-3). Not part of WaPIRL.

    Results figures (from {best,best_f1,last}_history.json / epoch_history.json under --checkpoint_root):
        fig1_label_efficiency.png   test macro-F1 / accuracy vs. label ratio (median line + every seed)
        fig2_class_recall.png       class-wise test recall (median over seeds), one panel per label ratio
        fig3_confusion_<task>.png   row-normalized test confusion matrix (summed over seeds), per label ratio
        fig4_finetune_curves.png    validation macro-F1 / loss per fine-tuning epoch (median over seeds)
        fig5_pretrain_curve.png     SimCLR pretraining loss / top-1 (positive-pair) accuracy per epoch

    Embedding figure (optional; needs model weights + test PNGs):
        fig6_embedding_tsne.png     t-SNE of 512-d backbone features (global average pooling) on a
                                    class-stratified sample of the test set, one panel per model.
        --embed "Random init=random" "SimCLR (pretrained)=path/to/last_model.pt" "SimCLR FT 5%=path/to/best_f1_model.pt"

    Usage:
        python visualize_results.py --checkpoint_root ./checkpoints --which best_f1
"""

import os
import glob
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


TASK_NAMES = {                     # checkpoint folder -> legend label
    'from_scratch': 'Supervised CNN (scratch)',
    'finetune_simclr': 'SimCLR',
    'finetune_ae': 'Autoencoder',
}
TASK_COLORS = {'from_scratch': '#6b6b6b', 'finetune_simclr': '#1f77b4', 'finetune_ae': '#d95f02'}
CLASS_NAMES = ['none', 'center', 'donut', 'edge-loc', 'edge-ring', 'loc', 'near-full', 'random', 'scratch']


def task_label(task):
    return TASK_NAMES.get(task, task)


def task_color(task, i):
    return TASK_COLORS.get(task, plt.cm.tab10(i % 10))


def ratio_key(label):              # 'train_20' -> 20
    return int(label.replace('train_', ''))


def load_runs(root, which):
    """One record per (task, label ratio, seed) with test metrics and confusion matrix."""
    rows = []
    pattern = os.path.join(root, 'wm811k', '*', '*', 'train_*', 'seed_*', '*', f'{which}_history.json')
    for path in glob.glob(pattern):
        parts = os.path.normpath(path).split(os.sep)
        with open(path) as f:
            h = json.load(f)
        rows.append(dict(
            task=parts[-6], ratio=ratio_key(parts[-4]), seed=int(parts[-3].replace('seed_', '')),
            run_dir=os.path.dirname(path), epoch=h['epoch'],
            test_f1=h['f1']['test'], test_acc=h['accuracy']['test'],
            recall=h['test_class_recall'], cm=np.array(h['test_confusion_matrix'], dtype=float),
        ))
    return pd.DataFrame(rows)


def fig_label_efficiency(df, out):
    tasks = sorted(df.task.unique())
    ratios = sorted(df.ratio.unique())
    xpos = {r: i for i, r in enumerate(ratios)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (col, name) in zip(axes, [('test_f1', 'Test macro-F1'), ('test_acc', 'Test accuracy')]):
        for i, t in enumerate(tasks):
            d = df[df.task == t]
            c = task_color(t, i)
            off = (i - (len(tasks) - 1) / 2) * 0.08
            ax.scatter([xpos[r] + off for r in d.ratio], d[col], color=c, alpha=0.35, s=14, linewidths=0)
            med = d.groupby('ratio')[col].median()
            ax.plot([xpos[r] + off for r in med.index], med.values, '-o', color=c, label=task_label(t), lw=2)
            for r, v in med.items():
                ax.annotate(f'{v:.3f}', (xpos[r] + off, v), textcoords='offset points', xytext=(6, -3), fontsize=8, color=c)
        ax.set_xticks(range(len(ratios)))
        ax.set_xticklabels([f'{r}%\n(n={n:,})' for r, n in zip(ratios, [n_train(r) for r in ratios])])
        ax.set_xlabel('Labeled training data')
        ax.set_ylabel(name)
        ax.set_title(f'{name} (line: median over seeds, dots: each seed)')
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def n_train(r):
    return {5: 608, 20: 2436, 100: 12183}.get(r, 0)


def fig_class_recall(df, out):
    tasks = sorted(df.task.unique())
    ratios = sorted(df.ratio.unique())
    fig, axes = plt.subplots(len(ratios), 1, figsize=(11, 3.2 * len(ratios)), squeeze=False)
    w = 0.8 / len(tasks)
    x = np.arange(len(CLASS_NAMES))
    for ax, r in zip(axes[:, 0], ratios):
        for i, t in enumerate(tasks):
            d = df[(df.task == t) & (df.ratio == r)]
            if d.empty:
                continue
            rec = pd.DataFrame(list(d.recall))[CLASS_NAMES]
            med = rec.median().values
            q1, q3 = rec.quantile(0.25).values, rec.quantile(0.75).values
            ax.bar(x + (i - (len(tasks) - 1) / 2) * w, med, w, color=task_color(t, i), label=task_label(t),
                   yerr=[med - q1, q3 - med], capsize=2, error_kw=dict(lw=0.8))
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Recall')
        ax.set_title(f'Class-wise test recall, {r}% labels (bar: median, whisker: IQR over seeds)')
        ax.grid(axis='y', alpha=0.3)
    axes[0, 0].legend(ncol=len(tasks))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_confusion(df, task, out):
    d = df[df.task == task]
    ratios = sorted(d.ratio.unique())
    fig, axes = plt.subplots(1, len(ratios), figsize=(6 * len(ratios), 5.4), squeeze=False)
    for ax, r in zip(axes[0], ratios):
        cm = np.sum(list(d[d.ratio == r].cm), axis=0)
        cm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)   # row-normalized = recall on the diagonal
        im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if cm[i, j] > 0.5 else 'black')
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel('Predicted')
        if ax is axes[0, 0]:
            ax.set_ylabel('True')
        ax.set_title(f'{task_label(task)}, {r}% labels ({(d.ratio == r).sum()} seeds)')
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)


def fig_finetune_curves(df, out):
    recs = []
    for _, row in df.iterrows():
        path = os.path.join(row.run_dir, 'epoch_history.json')
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            for e in json.load(f):
                recs.append(dict(task=row.task, ratio=row.ratio, seed=row.seed, epoch=e['epoch'],
                                 valid_f1=e['f1']['valid'], valid_loss=e['loss']['valid'], train_loss=e['loss']['train']))
    if not recs:
        print('  (skip fig4: no epoch_history.json)')
        return
    h = pd.DataFrame(recs)
    tasks = sorted(h.task.unique())
    ratios = sorted(h.ratio.unique())
    fig, axes = plt.subplots(2, len(ratios), figsize=(5 * len(ratios), 7), squeeze=False, sharex=True)
    for j, r in enumerate(ratios):
        for i, t in enumerate(tasks):
            d = h[(h.task == t) & (h.ratio == r)]
            if d.empty:
                continue
            c = task_color(t, i)
            g = d.groupby('epoch')
            for k, col in enumerate(['valid_f1', 'valid_loss']):
                med, q1, q3 = g[col].median(), g[col].quantile(0.25), g[col].quantile(0.75)
                axes[k, j].plot(med.index, med.values, color=c, lw=2, label=task_label(t))
                axes[k, j].fill_between(med.index, q1.values, q3.values, color=c, alpha=0.2)
            axes[1, j].plot(g['train_loss'].median(), color=c, lw=1, ls='--')
        axes[0, j].set_title(f'{r}% labels')
        axes[0, j].set_ylabel('Valid macro-F1')
        axes[1, j].set_ylabel('Loss (solid: valid, dashed: train)')
        axes[1, j].set_xlabel('Epoch')
        for k in range(2):
            axes[k, j].grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle('Fine-tuning curves (line: median over seeds, band: IQR)')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_pretrain_curve(root, out):
    paths = sorted(glob.glob(os.path.join(root, 'wm811k', 'simclr', '*', '*', '*', 'epoch_history.json')))
    if not paths:
        print('  (skip fig5: no SimCLR epoch_history.json)')
        return
    with open(paths[-1]) as f:
        h = json.load(f)
    ep = [e['epoch'] for e in h]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for split, ls in [('train', '-'), ('valid', '--')]:
        axes[0].plot(ep, [e['loss'][split] for e in h], ls, label=split)
        axes[1].plot(ep, [e['top@1'][split] for e in h], ls, label=split)
    axes[0].set_ylabel('NT-Xent loss')
    axes[1].set_ylabel('Top-1 positive-pair accuracy')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f'SimCLR pretraining ({os.path.basename(os.path.dirname(paths[-1]))})')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_embedding(models, data_root, per_class, seed, out, batch_size=256):
    import torch
    from torch.utils.data import DataLoader, Subset
    from sklearn.manifold import TSNE
    from datasets.wm811k import WM811K
    from datasets.transforms import WM811KTransform
    from configs.network_configs import RESNET_BACKBONE_CONFIGS
    from models.resnet import ResNetBackbone

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    test_set = WM811K(os.path.join(data_root, 'labeled/test/'), transform=WM811KTransform(size=(96, 96), mode='test'))
    targets = np.array([y for _, y in test_set.samples])
    rng = np.random.RandomState(seed)
    idx = np.concatenate([rng.choice(np.where(targets == c)[0], min(per_class, (targets == c).sum()), replace=False)
                          for c in range(len(CLASS_NAMES))])
    y = targets[idx]
    loader = DataLoader(Subset(test_set, idx), batch_size=batch_size, shuffle=False)

    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 5.2), squeeze=False)
    for ax, (name, path) in zip(axes[0], models):
        torch.manual_seed(seed)
        backbone = ResNetBackbone(RESNET_BACKBONE_CONFIGS['18'], in_channels=1)
        if path != 'random':
            try:
                backbone.load_weights_from_checkpoint(path=path, key='backbone')
            except KeyError:
                backbone.load_weights_from_checkpoint(path=path, key='encoder')
        backbone.to(device).eval()
        feats = []
        with torch.no_grad():
            for batch in loader:
                f = backbone(batch['x'].to(device))
                feats.append(f.mean(dim=(2, 3)).cpu().numpy() if f.dim() == 4 else f.flatten(1).cpu().numpy())
        feats = np.concatenate(feats)
        emb = TSNE(n_components=2, init='pca', perplexity=30, random_state=seed).fit_transform(feats)
        for c, cname in enumerate(CLASS_NAMES):
            m = y == c
            ax.scatter(emb[m, 0], emb[m, 1], s=5, alpha=0.7, color=plt.cm.tab10(c), label=cname)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
        print(f'  embedded: {name}')
    axes[0, -1].legend(markerscale=3, bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.suptitle(f't-SNE of backbone features, test set ({per_class} per class)')
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_root', type=str, default='./checkpoints')
    parser.add_argument('--which', type=str, default='best_f1', choices=('best', 'best_f1', 'last'))
    parser.add_argument('--out_dir', type=str, default=None, help='default: <checkpoint_root>/figures')
    parser.add_argument('--embed', type=str, nargs='*', default=[], help='"Name=path/to/model.pt" or "Name=random"')
    parser.add_argument('--data_root', type=str, default='./data/wm811k/')
    parser.add_argument('--embed_per_class', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.checkpoint_root, 'figures')
    os.makedirs(out_dir, exist_ok=True)

    df = load_runs(args.checkpoint_root, args.which)
    if df.empty:
        print(f'No {args.which}_history.json found; skipping result figures.')
    else:
        print(f'{len(df)} runs ({args.which}):', df.groupby(['task', 'ratio']).size().to_dict())
        fig_label_efficiency(df, os.path.join(out_dir, 'fig1_label_efficiency.png'))
        fig_class_recall(df, os.path.join(out_dir, 'fig2_class_recall.png'))
        for t in sorted(df.task.unique()):
            fig_confusion(df, t, os.path.join(out_dir, f'fig3_confusion_{t}.png'))
        fig_finetune_curves(df, os.path.join(out_dir, 'fig4_finetune_curves.png'))
    fig_pretrain_curve(args.checkpoint_root, os.path.join(out_dir, 'fig5_pretrain_curve.png'))

    if args.embed:
        models = [tuple(s.split('=', 1)) for s in args.embed]
        fig_embedding(models, args.data_root, args.embed_per_class, args.seed,
                      os.path.join(out_dir, 'fig6_embedding_tsne.png'))

    print('figures ->', out_dir)
    for p in sorted(glob.glob(os.path.join(out_dir, '*.png'))):
        print('  ', os.path.basename(p))
