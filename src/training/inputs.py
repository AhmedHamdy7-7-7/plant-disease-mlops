"""Reuse the fixed partitions. Randomization is confined to the development pool."""

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.data.loaders import LeafImages
from src.data.split import read_partition
from src.utils.runtime import seed_worker


def partitions(random_split: bool = False):
    train, val = read_partition("train"), read_partition("validation")
    if random_split:
        pool = pd.concat([train, val], ignore_index=True)
        # Match the primary count in each class exactly.
        train_rows, val_rows = [], []
        for label, group in pool.groupby("target"):
            a, b = train_test_split(group, test_size=int((val.target == label).sum()), random_state=42)
            train_rows.append(a)
            val_rows.append(b)
        train = pd.concat(train_rows).sort_values("path").assign(split="train")
        val = pd.concat(val_rows).sort_values("path").assign(split="validation")
    if set(train.path) & set(val.path):
        raise ValueError("Repeated path")
    return train, val


def loaders(profile, train, val, batch, seed, workers):
    def make(rows, shuffle):
        return DataLoader(LeafImages(rows, profile), batch_size=batch, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
                          num_workers=workers, pin_memory=torch.cuda.is_available())
    return make(train, True), make(val, False)
