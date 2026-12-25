import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


@dataclass
class Fold:
    views: list
    labels: torch.Tensor
    view_mask: torch.Tensor
    label_mask: torch.Tensor
    training_ratio: float

    @property
    def dims(self):
        return [x.shape[1] for x in self.views]

    @property
    def classes(self):
        return self.labels.shape[1]


def load_fold(data_path, split_path, fold_idx, training_ratio):
    raw = loadmat(data_path)
    splits = loadmat(split_path)
    if fold_idx >= splits["folds_sample_index"].shape[1]:
        raise ValueError(f"Fold {fold_idx} is unavailable in {split_path}")
    # The MATLAB indices are one-based; masks are stored in the original sample order.
    order = splits["folds_sample_index"][0, fold_idx].astype(np.int64).ravel() - 1
    n = len(order)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError(f"Invalid sample permutation in {split_path}, fold {fold_idx}")
    view_mask = splits["folds_data"][0, fold_idx][order].astype(np.float32)
    label_mask = splits["folds_label"][0, fold_idx][order].astype(np.float32)
    labels = raw["label"].astype(np.float32)
    if labels.shape[0] != n:
        labels = labels.T
    if labels.min() == -1:
        labels = (labels + 1) * 0.5
    if labels.shape != label_mask.shape or view_mask.shape != (n, len(raw["X"][0])):
        raise ValueError(f"Incompatible masks in {split_path}")

    views = []
    for v, x in enumerate(raw["X"][0]):
        if x.shape[0] != n:
            x = x.T
        # Match the preprocessing used to train the supplied checkpoints.
        x = StandardScaler().fit_transform(x[order].astype(np.float32))
        views.append(torch.from_numpy(x * view_mask[:, v:v + 1]))
    return Fold(views, torch.from_numpy(labels[order]), torch.from_numpy(view_mask),
                torch.from_numpy(label_mask), training_ratio)


class ViewDataset(Dataset):
    def __init__(self, fold, mode):
        n = len(fold.labels)
        train_end = math.ceil(fold.training_ratio * n)
        val_end = train_end + math.ceil(0.15 * n)
        rows = {"train": slice(0, train_end), "val": slice(train_end, val_end), "test": slice(val_end, n)}[mode]
        self.views = [x[rows] for x in fold.views]
        self.view_mask = fold.view_mask[rows]
        self.labels = fold.labels[rows]
        if mode == "train":
            self.label_mask = fold.label_mask[rows]
            self.labels = self.labels * self.label_mask
        else:
            self.label_mask = torch.ones_like(self.labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return [x[index] for x in self.views], self.labels[index], self.view_mask[index], self.label_mask[index]


def make_loader(fold, mode, batch_size):
    dataset = ViewDataset(fold, mode)
    # BatchNorm requires at least two samples during training.
    drop_last = mode == "train" and len(dataset) % batch_size == 1
    return DataLoader(dataset, batch_size=batch_size, shuffle=mode == "train", drop_last=drop_last)
