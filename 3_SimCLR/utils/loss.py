# -*- coding: utf-8 -*-

"""
    Adapted from hgkahng/WaPIRL `utils/loss.py`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingLoss(nn.Module):
    """
    Implementation of cross entropy loss with label smoothing.
    Follows the implementation of the two followings:
        https://github.com/pytorch/pytorch/issues/7455#issuecomment-513062631
        https://github.com/pytorch/pytorch/issues/7455#issuecomment-513735962
    """
    def __init__(self, num_classes, smoothing=.0, dim=1, reduction='mean', class_weights=None):
        """
        Arguments:
            num_classes: int, specifying the number of target classes.
            smoothing: float, default value of 0 is equal to general cross entropy loss.
            dim: int, aggregation dimension.
            reduction: str, default 'mean'.
            class_weights: 1D tensor of shape (C, ) or (C, 1).
        """
        super(LabelSmoothingLoss, self).__init__()
        assert 0 <= smoothing < 1
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.dim = dim

        assert reduction in ['sum', 'mean']
        self.reduction = reduction

        self.class_weights = class_weights

    def forward(self, pred: torch.FloatTensor, target: torch.LongTensor):
        """
        Arguments:
            pred: 2D torch tensor of shape (B, C)
            target: 1D torch tensor of shape (B, )
        """
        pred = F.log_softmax(pred, dim=self.dim)
        true_dist = self.smooth_one_hot(target, self.num_classes, self.smoothing)
        multiplied = -true_dist * pred

        if self.class_weights is not None:
            weights = self.class_weights.to(multiplied.device)
            summed = torch.matmul(multiplied, weights.view(self.num_classes, 1))  # (B, C) @ (C, 1) -> (B, 1)
            summed = summed.squeeze()                                             # (B, 1) -> (B, )
        else:
            summed = torch.sum(multiplied, dim=self.dim)                          # (B, C) -> sum -> (B, )

        if self.reduction == 'sum':
            return summed
        elif self.reduction == 'mean':
            return torch.mean(summed)
        else:
            raise NotImplementedError

    @staticmethod
    def smooth_one_hot(target: torch.LongTensor, num_classes: int, smoothing: float = 0.):
        assert 0 <= smoothing < 1
        confidence = 1. - smoothing
        label_shape = torch.Size((target.size(0), num_classes))
        with torch.no_grad():
            true_dist = torch.zeros(label_shape, device=target.device)
            true_dist.fill_(smoothing / (num_classes - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), confidence)
        return true_dist  # (B, C)


class NTXentLoss(nn.Module):
    """
    [simclr] Normalized temperature-scaled cross entropy loss (Chen et al., 2020).
    Replaces `WaPIRLLoss`. Same interface style: returns (loss, logits.detach()).
    For a batch of N pairs, each of the 2N views has 1 positive and 2N-2 negatives.
    """
    def __init__(self, temperature: float = 0.07):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

    def forward(self, z: torch.Tensor, z_t: torch.Tensor):

        assert z.size() == z_t.size()
        batch_size, _ = z.size()

        features = F.normalize(torch.cat([z, z_t], dim=0), dim=1)                  # (2B, F)
        similarities = torch.matmul(features, features.T).div(self.temperature)    # (2B, 2B)

        # Remove self-similarities
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        similarities = similarities.masked_fill(mask, float('-inf'))

        # Positive of i is i + B (and vice versa)
        targets = torch.cat([
            torch.arange(batch_size, 2 * batch_size),
            torch.arange(0, batch_size)
        ]).to(z.device)                                                            # (2B, )

        loss = self.cross_entropy(similarities, targets)

        # Reorder logits as [positive, negatives...] so that target = 0 (same as WaPIRL top-k metrics)
        pos = similarities[torch.arange(2 * batch_size, device=z.device), targets].unsqueeze(1)    # (2B, 1)
        neg_mask = ~mask
        neg_mask[torch.arange(2 * batch_size, device=z.device), targets] = False
        neg = similarities[neg_mask].view(2 * batch_size, -1)                                     # (2B, 2B-2)
        logits = torch.cat([pos, neg], dim=1)                                                     # (2B, 2B-1)

        return loss, logits.detach()
