import numpy as np
from torch.utils.data import Subset


def source_loaders_indices(dataset, seed, train_count=96, select_count=24):
    names = [p.stem.lower() for p in dataset.files]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate source image stems")
    if len(dataset) < train_count + select_count:
        raise ValueError("Expected at least 120 source images for the 96/24 split")
    indices = np.random.default_rng(int(seed)).permutation(len(dataset)).tolist()
    train = indices[:train_count]
    select = indices[train_count:train_count + select_count]
    if len(train) != train_count or len(select) != select_count:
        raise ValueError("Source split has an unexpected image count")
    if set(train) & set(select):
        raise ValueError("Router training and selection images overlap")
    return Subset(dataset, train), Subset(dataset, select)
