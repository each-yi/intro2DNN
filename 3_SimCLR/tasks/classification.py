# -*- coding: utf-8 -*-

"""
    Adapted from hgkahng/WaPIRL `tasks/classification.py`.
    [team] `device` is used for tensor placement (CPU fallback).
    [team] class-balanced sampling is optional (`balanced_sampling`); WaPIRL always used it.
    [team] test(): also stores class-wise recall and confusion matrix (proposal 3-3).
    [team] Also keeps the epoch with the best validation macro-F1 (`best_f1_model.pt`), which is the
           team's model-selection rule ("best score over 15 epochs"); WaPIRL's loss-based best is kept too.
    [team] Per-epoch history is written to `epoch_history.json` (learning curves).
"""

import os
import json
import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tasks.base import Task
from datasets.loaders import balanced_loader
from utils.logging import get_tqdm_config
from utils.logging import make_epoch_description
from utils.metrics import ClassWiseRecall, ConfusionMatrix


class Classification(Task):
    def __init__(self,
                 backbone: nn.Module,
                 classifier: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 scheduler: torch.optim.lr_scheduler._LRScheduler,
                 loss_function: nn.Module,
                 distributed: bool = False,
                 local_rank: int = 0,
                 device: str or int = 0,
                 metrics: dict = None,
                 checkpoint_dir: str = None,
                 write_summary: bool = False,
                 balanced_sampling: bool = False,
                 class_names: list = None,
                 **kwargs):  # pylint: disable=too-many-arguments
        super(Classification, self).__init__()

        self.backbone = backbone
        self.classifier = classifier
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_function = loss_function

        self.distributed = distributed
        self.local_rank = local_rank
        self.device = device
        self.balanced_sampling = balanced_sampling
        self.class_names = class_names

        if self.distributed:
            raise NotImplementedError

        self.metrics = metrics if isinstance(metrics, dict) else None
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        if (self.local_rank == 0) and write_summary:
            from torch.utils.tensorboard import SummaryWriter
            self.writer  = SummaryWriter(log_dir=self.checkpoint_dir)
        else:
            self.writer = None


    def run(self, train_set, valid_set, epochs: int, batch_size: int, num_workers: int = 0, **kwargs):
        """Train, evaluate and optionally test."""

        logger = kwargs.get('logger', None)

        self.backbone.to(self.device)
        self.classifier.to(self.device)

        if self.balanced_sampling:
            train_loader = balanced_loader(train_set, batch_size, num_workers=num_workers, shuffle=False, pin_memory=False)
        else:
            train_loader = DataLoader(train_set, batch_size, num_workers=num_workers, shuffle=True, drop_last=False, pin_memory=False)
        valid_loader = DataLoader(valid_set, batch_size, num_workers=num_workers, shuffle=False, drop_last=False, pin_memory=False)

        with tqdm.tqdm(**get_tqdm_config(total=epochs, leave=True, color='blue')) as pbar:

            best_valid_loss = float('inf')
            best_epoch = 0
            best_valid_f1 = -float('inf')
            all_history = []

            for epoch in range(1, epochs + 1):

                # 0. Train & evaluate
                train_history = self.train(train_loader)
                valid_history = self.evaluate(valid_loader)

                # 1. Epoch history (loss)
                epoch_history = {
                    'loss': {
                        'train': train_history.get('loss'),
                        'valid': valid_history.get('loss')
                    }
                }

                # 2. Epoch history (other metrics if provided)
                if isinstance(self.metrics, dict):
                    for metric_name, _ in self.metrics.items():
                        epoch_history[metric_name] = {
                            'train': train_history[metric_name],
                            'valid': valid_history[metric_name],
                        }

                 # 3. Tensorboard
                if self.writer is not None:
                    for metric_name, metric_dict in epoch_history.items():
                        self.writer.add_scalars(
                            main_tag=metric_name,
                            tag_scalar_dict=metric_dict,
                            global_step=epoch
                        )
                    if self.scheduler is not None:
                        self.writer.add_scalar(
                            tag='lr',
                            scalar_value=self.scheduler.get_last_lr()[0],
                            global_step=epoch
                        )

                # 4. Save model if it is the current best
                valid_loss = epoch_history['loss']['valid']
                if valid_loss <= best_valid_loss:
                    best_valid_loss = valid_loss
                    best_epoch = epoch
                    if self.local_rank == 0:
                        self.save_checkpoint(self.best_ckpt, epoch=epoch, **epoch_history)

                # 4-1. [team] Save model if it has the best validation macro-F1 so far
                if 'f1' in epoch_history:
                    valid_f1 = epoch_history['f1']['valid']
                    if valid_f1 > best_valid_f1:
                        best_valid_f1 = valid_f1
                        if self.local_rank == 0:
                            self.save_checkpoint(self.best_f1_ckpt, epoch=epoch, **epoch_history)

                # 4-2. [team] Per-epoch history (learning curves)
                all_history.append({'epoch': epoch, **epoch_history})
                with open(os.path.join(self.checkpoint_dir, 'epoch_history.json'), 'w') as fp:
                    json.dump(all_history, fp, indent=2)

                # 5. Update learning rate scheduler (optional)
                if self.scheduler is not None:
                    self.scheduler.step()

                # 6. Logging
                desc = make_epoch_description(
                    history=epoch_history,
                    current=epoch,
                    total=epochs,
                    best=best_epoch,
                )
                pbar.set_description_str(desc)
                pbar.update(1)
                if logger is not None:
                    logger.info(desc)

        # 7. Save last model
        self.save_checkpoint(self.last_ckpt, epoch=epoch, **epoch_history)

        # 8. Test model (optional)
        if self.local_rank == 0:
            if 'test_set' in kwargs.keys():
                test_set = kwargs['test_set']
                test_loader = DataLoader(test_set,
                                         batch_size,
                                         num_workers=num_workers,
                                         shuffle=False,
                                         drop_last=False,
                                         pin_memory=False)
                self.test(test_loader, logger=logger)

    def train(self, data_loader: torch.utils.data.DataLoader):
        """Train function defined for a single epoch."""

        train_loss = 0.
        trues, preds = [], []
        self._set_learning_phase(train=True)

        for _, batch in enumerate(data_loader):

            x = batch['x'].to(self.device)
            y = batch['y'].to(self.device)
            y_pred = self.predict(x)
            loss = self.loss_function(y_pred, y)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            train_loss += loss.item()
            trues += [y.cpu().detach()]
            preds += [y_pred.cpu().detach()]

        out = {'loss': train_loss / len(data_loader)}
        if self.metrics is not None:
            assert isinstance(self.metrics, dict)
            trues = torch.cat(trues, dim=0)
            preds = torch.cat(preds, dim=0)
            for metric_name, metric_function in self.metrics.items():
                out[metric_name] = metric_function(preds, trues).item()

        return out

    def evaluate(self, data_loader: torch.utils.data.DataLoader, return_outputs: bool = False):
        """Evaluate current model. A single pass through the given dataset."""

        valid_loss = 0.
        trues, preds = [], []
        self._set_learning_phase(train=False)

        with torch.no_grad():
            for _, batch in enumerate(data_loader):

                x = batch['x'].to(self.device)
                y = batch['y'].to(self.device)
                y_pred = self.predict(x)
                loss = self.loss_function(y_pred, y)
                valid_loss += loss.item()

                trues += [y.cpu()]
                preds += [y_pred.cpu()]

            out = {'loss': valid_loss / len(data_loader)}
            trues = torch.cat(trues, dim=0)
            preds = torch.cat(preds, dim=0)
            if isinstance(self.metrics, dict):
                for metric_name, metric_function in self.metrics.items():
                    out[metric_name] = metric_function(preds, trues).item()

            if return_outputs:
                return out, preds, trues
            return out

    def predict(self, x: torch.Tensor):
        """Make a prediction provided a batch of samples."""
        return self.classifier(self.backbone(x))

    def test(self, data_loader: torch.utils.data.DataLoader, logger=None):
        """Evaluate model on test data."""

        num_classes = self.classifier.num_classes

        def test_on_ckpt(ckpt: str):
            """Load checkpoint history and add test metric values."""
            self.load_model_from_checkpoint(ckpt)
            ckpt_history = self.load_history_from_checkpoint(ckpt)
            test_history, preds, trues = self.evaluate(data_loader, return_outputs=True)
            for metric_name, metric_val in test_history.items():
                ckpt_history[metric_name]['test'] = metric_val
            # [team] class-wise recall & confusion matrix on the test set
            recall = ClassWiseRecall(num_classes)(preds, trues).tolist()
            names = self.class_names or [str(c) for c in range(num_classes)]
            extras = {
                'test_class_recall': dict(zip(names, recall)),
                'test_confusion_matrix': ConfusionMatrix(num_classes)(preds, trues).tolist(),
                'class_names': names,
            }
            return ckpt_history, extras

        def make_description(history: dict, prefix: str = ''):
            desc = f" {prefix} ({history['epoch']:>4d}): "
            for metric_name, metric_dict in history.items():
                if metric_name == 'epoch':
                    continue
                for k, v in metric_dict.items():
                    desc += f" {k}_{metric_name}: {v:.4f} |"
            return desc

        # 1. Best model (based on validation loss), 2. [team] best validation macro-F1, 3. Last model
        ckpts = [('best', self.best_ckpt), ('best_f1', self.best_f1_ckpt), ('last', self.last_ckpt)]
        for name, ckpt in [(n, c) for n, c in ckpts if os.path.isfile(c)]:
            history, extras = test_on_ckpt(ckpt)
            desc = make_description(history, prefix=f'{name} model')
            print(desc)
            if logger is not None:
                logger.info(desc)

            with open(os.path.join(self.checkpoint_dir, f'{name}_history.json'), 'w') as fp:
                json.dump({**history, **extras}, fp, indent=2)

    @property
    def best_f1_ckpt(self):
        return os.path.join(self.checkpoint_dir, 'best_f1_model.pt')

    def _set_learning_phase(self, train: bool = False):
        if train:
            self.backbone.train()
            self.classifier.train()
        else:
            self.backbone.eval()
            self.classifier.eval()

    def save_checkpoint(self, path: str, **kwargs):
        ckpt = {
            'backbone': self.backbone.state_dict(),
            'classifier': self.classifier.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict() if \
                self.scheduler is not None else None
        }
        if kwargs:
            ckpt.update(kwargs)
        torch.save(ckpt, path)

    def load_model_from_checkpoint(self, path: str):
        ckpt = torch.load(path, weights_only=False)
        self.backbone.load_state_dict(ckpt['backbone'])
        self.classifier.load_state_dict(ckpt['classifier'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(ckpt['scheduler'])

    def load_history_from_checkpoint(self, path: str):
        ckpt = torch.load(path, weights_only=False)
        del ckpt['backbone']
        del ckpt['classifier']
        del ckpt['optimizer']
        del ckpt['scheduler']
        return ckpt
