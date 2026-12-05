# -*- coding: utf-8 -*-

"""
    Adapted from hgkahng/WaPIRL `process_wm811k.py`.

    [team] WaPIRL's random 80/10/10 split is replaced by the shared team split
           (WM811K_selected_team_split/team_split.csv.gz, row_id = row position in LSWMD.pkl).

    Output (same folder layout as WaPIRL: <root>/<subset>/<label>/<row_id>.png):
        ./data/wm811k/unlabeled/ssl_pretrain/-/   10,000  ssl_pretrain == True   (AE & SimCLR pretraining)
        ./data/wm811k/unlabeled/ssl_valid/-/       1,000  unlabeled, split == 'val' (pretext-task validation only)
        ./data/wm811k/labeled/train_5/<label>/       608  train_5   == True
        ./data/wm811k/labeled/train_20/<label>/    2,436  train_20  == True
        ./data/wm811k/labeled/train_100/<label>/  12,183  train_100 == True
        ./data/wm811k/labeled/valid/<label>/      17,192  split == 'val'  & labeled
        ./data/wm811k/labeled/test/<label>/       17,021  split == 'test' & labeled
"""

import os
import sys
import glob
import json
import time
import hashlib
import argparse

import tqdm
import numpy as np
import pandas as pd

from PIL import Image
from utils.logging import get_tqdm_config


class WM811kProcessor(object):
    def __init__(self, wm811k_file: str, split_dir: str, verify_sha: bool = False):

        with open(os.path.join(split_dir, 'settings.json')) as f:
            self.settings = json.load(f)

        if verify_sha:
            with open(wm811k_file, 'rb') as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            assert sha == self.settings['sha256'], f"LSWMD.pkl sha256 mismatch: {sha}"

        start_time = time.time()
        # [team] LSWMD.pkl was pickled with an old pandas version
        import pandas.core.indexes as _indexes
        sys.modules.setdefault('pandas.indexes', _indexes)
        self.data = pd.read_pickle(wm811k_file)
        print(f'Successively loaded WM811k data. {time.time() - start_time:.2f}s')
        assert len(self.data) == self.settings['rows']

        self.data['labelString'] = self.data['failureType'].apply(self.getLabelString)  # ..., '-'

        # [team] shared split; row_id is the *position* in LSWMD.pkl
        self.split = pd.read_csv(os.path.join(split_dir, 'team_split.csv.gz'))
        assert (self.split['row_id'].values == np.arange(len(self.data))).all()
        team_label = self.split['label'].fillna('-').str.strip().str.lower()
        assert (team_label.values == self.data['labelString'].values).all(), \
            "team_split labels do not match LSWMD.pkl failureType"

    @staticmethod
    def save_image(arr: np.ndarray, filepath: str = 'image.png', vmin: int = 0, vmax: int = 2):
        scaled_arr = (arr / vmax) * 255
        img = Image.fromarray(scaled_arr.astype(np.uint8))
        img.save(filepath, dpi=(500, 500))

    @staticmethod
    def load_image(filepath: str = 'image.png'):
        return Image.open(filepath)

    def write_images(self, root: str, indices: list or tuple):
        """Write wafer images to .png files."""
        os.makedirs(root, exist_ok=True)
        with tqdm.tqdm(**get_tqdm_config(total=len(indices), leave=True, color='yellow')) as pbar:
            for i in indices:
                row = self.data.iloc[i]  # [team] positional
                pngfile = os.path.join(root, row['labelString'], f'{i:06}.png')
                os.makedirs(os.path.dirname(pngfile), exist_ok=True)
                self.save_image(row['waferMap'], pngfile)
                pbar.set_description_str(f" {root} - {i:06} ")
                pbar.update(1)

    def get_indices(self) -> dict:
        s = self.split
        labeled = s['label'].notna()
        indices = {
            'unlabeled/ssl_pretrain': s.index[s['ssl_pretrain']],
            'labeled/train_5': s.index[s['train_5']],
            'labeled/train_20': s.index[s['train_20']],
            'labeled/train_100': s.index[s['train_100']],
            'labeled/valid': s.index[(s['split'] == 'val') & labeled],
            'labeled/test': s.index[(s['split'] == 'test') & labeled],
        }
        # Validation set for the pretext task (contrastive loss), used only for checkpoint selection.
        # Unlabeled wafers from the team 'val' lots -> no overlap with any training lot.
        pool = s.index[(s['split'] == 'val') & ~labeled].values
        rng = np.random.RandomState(self.settings['sampling_seed'])
        indices['unlabeled/ssl_valid'] = np.sort(rng.choice(pool, size=1000, replace=False))

        # Sanity checks (team protocol)
        assert len(indices['unlabeled/ssl_pretrain']) == self.settings['ssl_cap']
        for p, n in self.settings['budgets'].items():
            assert len(indices[f'labeled/train_{p}']) == n
        assert s.loc[indices['unlabeled/ssl_pretrain'], 'label'].isna().all()
        assert (s.loc[indices['unlabeled/ssl_pretrain'], 'split'] == 'train').all()
        assert (s.loc[indices['labeled/train_100'], 'split'] == 'train').all()
        assert set(indices['labeled/train_5']) <= set(indices['labeled/train_20']) <= set(indices['labeled/train_100'])

        return {k: np.asarray(v, dtype=int) for k, v in indices.items()}

    @staticmethod
    def getLabelString(x):
        if len(x) == 1:
            ls = x[0][0].strip().lower()  # Labeled (9 classes)
        else:
            ls = '-'
        return ls


if __name__ == '__main__':

    def parse_args():
        """Parse command line arguments."""

        parser = argparse.ArgumentParser("Process WM-811k data to individual image files.", add_help=True)
        parser.add_argument('--wm811k_file', type=str, default='./dataset/LSWMD.pkl')
        parser.add_argument('--split_dir', type=str, default='./WM811K_selected_team_split')
        parser.add_argument('--root', type=str, default='./data/wm811k')
        parser.add_argument('--verify_sha', action='store_true')

        return parser.parse_args()

    def check_files_exist_in_directory(directory: str, file_ext: str = 'png', recursive: bool = True):
        """Check existence of files of specific types are under a directory"""
        files = glob.glob(os.path.join(directory, f"**/*.{file_ext}"), recursive=recursive)
        return len(files) > 0  # True if files exist, else False.

    args = parse_args()
    processor = WM811kProcessor(wm811k_file=args.wm811k_file, split_dir=args.split_dir, verify_sha=args.verify_sha)

    for subset, idx in processor.get_indices().items():
        directory = os.path.join(args.root, subset)
        if not check_files_exist_in_directory(directory):
            processor.write_images(directory, idx)
        else:
            print(f"Images exist in `{directory}`. Skipping...")
