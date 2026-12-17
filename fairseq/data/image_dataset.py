import mmap

import numpy as np
import torch


class ImageDataset(torch.utils.data.Dataset):
    """Pre-extracted image features, one ``tokens x dim`` matrix per sentence.

    Args:
        feat_path: ``.npy`` file of shape ``sentences x tokens x dim``; it is
            memory-mapped, so the training features need not fit in RAM.
        order: optional list; sentence ``i`` then gets the features stored at
            ``order[i]``. Used to pair sentences with unrelated images.
    """

    def __init__(self, feat_path, order=None):
        self.img_feat = np.load(feat_path, mmap_mode="r")
        # Shuffled epochs read at random positions: switch off read-ahead.
        if hasattr(mmap, "MADV_RANDOM") and hasattr(self.img_feat._mmap, "madvise"):
            self.img_feat._mmap.madvise(mmap.MADV_RANDOM)
        if order is not None and sorted(order) != list(range(len(self.img_feat))):
            raise ValueError(
                "image order must be a permutation of 0..{} for {}".format(
                    len(self.img_feat) - 1, feat_path
                )
            )
        self.order = order

    def __getitem__(self, idx):
        if self.order is not None:
            idx = self.order[idx]
        # (features, padding mask); ViT features have no padding
        return torch.from_numpy(self.img_feat[idx].copy()), None

    def __len__(self):
        return len(self.img_feat)
