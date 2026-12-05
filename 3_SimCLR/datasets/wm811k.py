# -*- coding: utf-8 -*-

"""
    Adapted from hgkahng/WaPIRL `datasets/wm811k.py`.
"""

import os
import glob
import pathlib

import numpy as np
import torch
import cv2

from torch.utils.data import Dataset


class WM811K(Dataset):
    # [team] class order follows WM811K_selected_team_split/settings.json (WaPIRL: center=0, ..., none=8)
    label2idx = {
        'none'      : 0,
        'center'    : 1,
        'donut'     : 2,
        'edge-loc'  : 3,
        'edge-ring' : 4,
        'loc'       : 5,
        'near-full' : 6,
        'random'    : 7,
        'scratch'   : 8,
        '-'         : 9,
    }
    idx2label = [k for k in label2idx.keys()]
    num_classes = len(idx2label) - 1  # exclude unlabeled (-)

    def __init__(self, root, transform=None, decouple_input: bool = False, **kwargs):  # pylint: disable=unused-argument
        super(WM811K, self).__init__()

        self.root = root
        self.transform = transform
        self.decouple_input = decouple_input

        images  = sorted(glob.glob(os.path.join(root, '**/*.png'), recursive=True))  # Get paths to images
        labels  = [pathlib.PurePath(image).parent.name for image in images]          # Parent directory names are class label strings
        targets = [self.label2idx[l] for l in labels]                                # Convert class label strings to integer target values
        samples = list(zip(images, targets))                                         # Make (path, target) pairs

        if len(samples) == 0:
            raise FileNotFoundError(f"No images under `{root}`. Run `python process_wm811k.py` first.")

        # [team] WaPIRL's `proportion` (random stratified subsample) is removed;
        #        labeled subsets are fixed by the team split (labeled/train_{5,20,100}).
        self.samples = samples

    def __getitem__(self, idx):

        path, y = self.samples[idx]
        x = self.load_image_cv2(path)

        if self.transform is not None:
            x = self.transform(x)

        if self.decouple_input:
            x = self.decouple_mask(x)

        return dict(x=x, y=y, idx=idx)

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def load_image_cv2(filepath: str):
        """Load image with cv2. Use with `albumentations`."""
        # [fix] cv2.imread cannot open non-ASCII (e.g. Korean) Windows paths
        buf = np.fromfile(filepath, dtype=np.uint8)
        out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)   # 2D; (H, W)
        return np.expand_dims(out, axis=2)              # 3D; (H, W, 1)

    @staticmethod
    def decouple_mask(x: torch.Tensor):
        """
        Decouple input with existence mask.
        Defect bins = 2, Normal bins = 1, Null bins = 0
        """
        m = x.gt(0).float()
        x = torch.clamp(x - 1, min=0., max=1.)

        return torch.cat([x, m], dim=0)


class WM811KForSimCLR(WM811K):
    """
    [simclr] Replaces `WM811KForWaPIRL`.
    WaPIRL: x = test transform (no augmentation), x_t = augmented view.
    SimCLR: both views are independently augmented with the same stochastic transform.
    """
    def __init__(self, root, transform=None, decouple_input: bool = False):
        super(WM811KForSimCLR, self).__init__(root, transform, decouple_input=decouple_input)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = self.load_image_cv2(path)

        x = self.transform(img)
        x_t = self.transform(img)

        if self.decouple_input:
            x = self.decouple_mask(x)
            x_t = self.decouple_mask(x_t)

        return dict(x=x, x_t=x_t, y=y, idx=idx)
