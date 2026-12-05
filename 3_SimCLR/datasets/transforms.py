# -*- coding: utf-8 -*-

"""
    Adapted from hgkahng/WaPIRL `datasets/transforms.py`.

    Augmentations and their parameters are identical to WaPIRL.
    [compat] Rewritten for albumentations >= 2.0 (WaPIRL was tested on 0.4.6):
        - RandomResizedCrop(h, w, ...)          -> RandomResizedCrop(size=(h, w), ...)
        - Cutout(num_holes, max_h_size, ...)    -> CoarseDropout(num_holes_range, hole_height_range, ...)
        - ShiftScaleRotate(shift_limit, ...)    -> Affine(translate_percent, ...)
        - Rotate(..., value=0)                  -> Rotate(..., fill=0)
        - ToWBM / MaskedBernoulliNoise operate on torch tensors, so they are applied
          after the albumentations pipeline instead of inside `A.Compose`.
"""

import cv2
import torch
import numpy as np
import albumentations as A

from torch.distributions import Bernoulli


class ToWBM(object):
    """(H, W, 1) uint8 {0, 127, 255} -> (1, H, W) float {0, 1, 2}."""
    def __call__(self, img: np.ndarray):
        if isinstance(img, np.ndarray):
            if img.ndim == 2:
                img = img[:, :, None]
            img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
            if isinstance(img, torch.ByteTensor):
                img = img.float().div(255)
        return torch.ceil(img * 2)


class MaskedBernoulliNoise(object):
    def __init__(self, noise: float):
        self.noise = noise
        self.min_ = 0
        self.max_ = 1
        self.bernoulli = Bernoulli(probs=noise)

    def __call__(self, x: torch.Tensor):
        assert x.ndim == 3
        m = self.bernoulli.sample(x.size()).to(x.device)
        m = m * x.gt(0).float()
        noise_value = 1 + torch.randint_like(x, self.min_, self.max_ + 1).to(x.device)  # 1 or 2
        return x * (1 - m) + noise_value * m


# ---- albumentations building blocks (same parameters as WaPIRL) ---------------------------
def _resize(size):
    return A.Resize(*size, interpolation=cv2.INTER_NEAREST)


def _crop(size, scale, ratio):
    return A.RandomResizedCrop(size=size, scale=scale, ratio=ratio, interpolation=cv2.INTER_NEAREST, p=1.0)


def _cutout(size, num_holes, cut_ratio, p):
    # WaPIRL: A.Cutout(num_holes=4, max_h_size=int(H*0.2), max_w_size=int(W*0.2), fill_value=0)
    # (albumentations<1.0 `Cutout` uses holes of exactly max_h_size x max_w_size)
    cut_h, cut_w = int(size[0] * cut_ratio), int(size[1] * cut_ratio)
    return A.CoarseDropout(
        num_holes_range=(num_holes, num_holes),
        hole_height_range=(cut_h, cut_h),
        hole_width_range=(cut_w, cut_w),
        fill=0, p=p,
    )


def _rotate():
    return A.Rotate(limit=180, interpolation=cv2.INTER_NEAREST, border_mode=cv2.BORDER_CONSTANT, fill=0, p=1.0)


def _shift(shift):
    # WaPIRL: A.ShiftScaleRotate(shift_limit=shift, scale_limit=0, rotate_limit=0, BORDER_CONSTANT, value=0)
    return A.Affine(
        translate_percent={'x': (-shift, shift), 'y': (-shift, shift)},
        scale=1.0, rotate=0, shear=0,
        interpolation=cv2.INTER_NEAREST,
        border_mode=cv2.BORDER_CONSTANT, fill=0, p=1.0,
    )


class WM811KTransform(object):
    """Transformations for wafer bin maps from WM-811K."""
    def __init__(self,
                 size: tuple = (96, 96),
                 mode: str = 'test',
                 **kwargs):

        if isinstance(size, int):
            size = (size, size)
        defaults = dict(size=size, mode=mode)
        defaults.update(kwargs)   # Augmentation-specific arguments are configured here.
        self.defaults = defaults  # Falls back to default values if not specified.

        if mode == 'crop':
            transform = self.crop_transform(**defaults)
        elif mode == 'cutout':
            transform = self.cutout_transform(**defaults)
        elif mode == 'noise':
            transform = self.noise_transform(**defaults)
        elif mode == 'rotate':
            transform = self.rotate_transform(**defaults)
        elif mode == 'shift':
            transform = self.shift_transform(**defaults)
        elif mode == 'test':
            transform = self.test_transform(**defaults)
        elif mode in ['crop+cutout', 'cutout+crop']:
            transform = self.crop_cutout_transform(**defaults)
        elif mode in ['crop+noise', 'noise+crop']:
            transform = self.crop_noise_transform(**defaults)
        elif mode in ['crop+rotate', 'rotate+crop']:
            transform = self.crop_rotate_transform(**defaults)
        elif mode in ['crop+shift', 'shift+crop']:
            transform = self.crop_shift_transform(**defaults)
        elif mode in ['cutout+noise', 'noise+cutout']:
            transform = self.cutout_noise_transform(**defaults)
        elif mode in ['cutout+rotate', 'rotate+cutout']:
            transform = self.cutout_rotate_transform(**defaults)
        elif mode in ['cutout+shift', 'shift+cutout']:
            transform = self.cutout_shift_transform(**defaults)
        elif mode in ['noise+rotate', 'rotate+noise']:
            transform = self.noise_rotate_transform(**defaults)
        elif mode in ['noise+shift', 'shift+noise']:
            transform = self.noise_shift_transform(**defaults)
        elif mode in ['rotate+shift', 'shift+rotate']:
            transform = self.rotate_shift_transform(**defaults)
        else:
            raise NotImplementedError

        image_ops, tensor_ops = transform
        self.transform = A.Compose(image_ops)
        self.tensor_ops = [ToWBM()] + tensor_ops

    def __call__(self, img):
        x = self.transform(image=img)['image']
        for op in self.tensor_ops:
            x = op(x)
        return x

    def __repr__(self):
        repr_str = self.__class__.__name__
        for k, v in self.defaults.items():
            repr_str += f"\n{k}: {v}"
        return repr_str

    # Each returns (albumentations ops, tensor ops applied after ToWBM)
    @staticmethod
    def crop_transform(size: tuple, scale: tuple = (0.5, 1.0), ratio: tuple = (0.9, 1.1), **kwargs):  # pylint: disable=unused-argument
        return [_crop(size, scale, ratio)], []

    @staticmethod
    def cutout_transform(size: tuple, num_holes: int = 4, cut_ratio: float = 0.2, **kwargs):  # pylint: disable=unused-argument
        return [_resize(size), _cutout(size, num_holes, cut_ratio, kwargs.get('cutout_p', 0.5))], []

    @staticmethod
    def noise_transform(size: tuple, noise: float = 0.05, **kwargs):  # pylint: disable=unused-argument
        if noise <= 0.:
            raise ValueError("'noise' probability must be larger than zero.")
        return [_resize(size)], [MaskedBernoulliNoise(noise=noise)]

    @staticmethod
    def rotate_transform(size: tuple, **kwargs):  # pylint: disable=unused-argument
        return [_resize(size), _rotate()], []

    @staticmethod
    def shift_transform(size: tuple, shift: float = 0.25, **kwargs):  # pylint: disable=unused-argument
        return [_shift(shift), _resize(size)], []

    @staticmethod
    def test_transform(size: tuple, **kwargs):  # pylint: disable=unused-argument
        return [_resize(size)], []

    @staticmethod
    def crop_cutout_transform(size: tuple, scale: tuple = (0.5, 1.0), ratio: tuple = (0.9, 1.1),
                              num_holes: int = 4, cut_ratio: float = 0.2, **kwargs):
        return [_crop(size, scale, ratio), _cutout(size, num_holes, cut_ratio, kwargs.get('cutout_p', 0.5))], []

    @staticmethod
    def crop_noise_transform(size: tuple, scale: tuple = (0.5, 1.0), ratio: tuple = (0.9, 1.1),
                             noise: float = 0.05, **kwargs):  # pylint: disable=unused-argument
        return [_crop(size, scale, ratio)], [MaskedBernoulliNoise(noise=noise)]

    @staticmethod
    def crop_rotate_transform(size: tuple, scale: tuple = (0.5, 1.0), ratio: tuple = (0.9, 1.1), **kwargs):  # pylint: disable=unused-argument
        return [_resize(size), _rotate(), _crop(size, scale, ratio)], []

    @staticmethod
    def crop_shift_transform(size: tuple, scale: tuple = (0.5, 1.0), ratio: tuple = (0.9, 1.1),
                             shift: float = 0.25, **kwargs):  # pylint: disable=unused-argument
        return [_crop(size, scale, ratio), _shift(shift)], []

    @staticmethod
    def cutout_noise_transform(size: tuple, num_holes: int = 4, cut_ratio: float = 0.2,
                               noise: float = 0.05, **kwargs):
        return [_resize(size), _cutout(size, num_holes, cut_ratio, kwargs.get('cutout_p', 0.5))], \
               [MaskedBernoulliNoise(noise=noise)]

    @staticmethod
    def cutout_rotate_transform(size: tuple, num_holes: int = 4, cut_ratio: float = 0.2, **kwargs):
        return [_resize(size), _rotate(), _cutout(size, num_holes, cut_ratio, kwargs.get('cutout_p', 0.5))], []

    @staticmethod
    def cutout_shift_transform(size: tuple, num_holes: int = 4, cut_ratio: float = 0.2,
                               shift: float = 0.25, **kwargs):
        return [_resize(size), _cutout(size, num_holes, cut_ratio, kwargs.get('cutout_p', 0.5)), _shift(shift)], []

    @staticmethod
    def noise_rotate_transform(size: tuple, noise: float = 0.05, **kwargs):  # pylint: disable=unused-argument
        return [_resize(size), _rotate()], [MaskedBernoulliNoise(noise=noise)]

    @staticmethod
    def noise_shift_transform(size: tuple, noise: float = 0.05, shift: float = 0.25, **kwargs):  # pylint: disable=unused-argument
        return [_resize(size), _shift(shift)], [MaskedBernoulliNoise(noise=noise)]

    @staticmethod
    def rotate_shift_transform(size: tuple, shift: float = 0.25, **kwargs):  # pylint: disable=unused-argument
        return [_resize(size), _rotate(), _shift(shift)], []
