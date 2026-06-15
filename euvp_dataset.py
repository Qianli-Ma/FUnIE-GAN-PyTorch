"""
EUVP paired-dataset variant of PairDataset.

EUVP's paired subsets (underwater_dark, underwater_imagenet,
underwater_scenes) are laid out as:

    <data_root>/
        trainA/   <- distorted / input images
        trainB/   <- reference / enhanced images (same filenames as trainA)

There is no ready-made train/val/test split file shared across subsets,
so this dataset builds one itself: it lists filenames present in BOTH
trainA and trainB, sorts them for determinism, shuffles with a fixed
seed, and slices off a validation (and optional test) portion.

Usage (point data_root at one EUVP *Paired* subset folder):

    train_set = EUVPPairDataset(
        "../../../datasets/EUVP/Paired/underwater_dark",
        (256, 256), "train")
    valid_set = EUVPPairDataset(
        "../../../datasets/EUVP/Paired/underwater_dark",
        (256, 256), "valid")

Same norm()/denorm()/augment() conventions as datasets.py, so it can be
dropped into train.py in place of PairDataset (e.g. via an
`-a`/`--dataset` flag or a one-line import swap).
"""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from datasets import augment, denorm, norm  # reuse existing helpers


class EUVPPairDataset(torch.utils.data.Dataset):
    def __init__(self, data_root, im_size, split,
                 val_fraction=0.05, test_fraction=0.0, seed=42):
        """
        Args:
            data_root (str): path to an EUVP *Paired* subset directory
                containing trainA/ and trainB/.
            im_size (tuple[int, int]): (W, H) to resize images to.
            split (str): "train", "valid", or "test".
            val_fraction (float): fraction of pairs held out for validation.
            test_fraction (float): fraction of pairs held out for testing.
                Set to 0.0 if you don't need a separate test split.
            seed (int): seed for the deterministic train/val/test shuffle.
        """
        super().__init__()

        self.data_root = Path(data_root)
        self.im_size = im_size
        self.split = split

        dist_dir = self.data_root / "trainA"
        ref_dir = self.data_root / "trainB"

        if not dist_dir.exists():
            raise FileNotFoundError(f"'{dist_dir}' does not exist.")
        if not ref_dir.exists():
            raise FileNotFoundError(f"'{ref_dir}' does not exist.")

        # Only keep filenames present in both trainA and trainB
        dist_names = {p.name for p in dist_dir.iterdir() if p.is_file()}
        ref_names = {p.name for p in ref_dir.iterdir() if p.is_file()}
        names = sorted(dist_names & ref_names)

        if not names:
            raise RuntimeError(
                f"No matching filenames found between '{dist_dir}' and '{ref_dir}'."
            )

        # Deterministic shuffle + split
        rng = random.Random(seed)
        rng.shuffle(names)

        n_total = len(names)
        n_val = int(n_total * val_fraction)
        n_test = int(n_total * test_fraction)
        n_train = n_total - n_val - n_test

        if split == "train":
            names = names[:n_train]
        elif split == "valid":
            names = names[n_train:n_train + n_val]
        else:  # "test"
            names = names[n_train + n_val:]

        self.dt_ims = [str(dist_dir / n) for n in names]
        self.eh_ims = [str(ref_dir / n) for n in names]
        print(f"[EUVPPairDataset] {split}: {len(self.dt_ims)} pairs "
              f"(of {n_total} total) from '{self.data_root}'")

    def __getitem__(self, index):
        # Read and resize image pair
        dt_im = Image.open(self.dt_ims[index]).convert("RGB")
        eh_im = Image.open(self.eh_ims[index]).convert("RGB")
        dt_im = dt_im.resize(self.im_size)
        eh_im = eh_im.resize(self.im_size)

        # Transform image pair to float32 np.ndarray
        dt_im = np.array(dt_im, dtype=np.float32)
        eh_im = np.array(eh_im, dtype=np.float32)

        # Augment image pair (train split only)
        if self.split == "train":
            dt_im, eh_im = augment(dt_im, eh_im)

        # Transform image pair to (C, H, W) torch.Tensor, normalized to [-1, 1]
        dt_im = torch.Tensor(norm(dt_im)).permute(2, 0, 1)
        eh_im = torch.Tensor(norm(eh_im)).permute(2, 0, 1)
        return dt_im, eh_im

    def __len__(self):
        return len(self.dt_ims)


if __name__ == "__main__":
    # Quick smoke test
    root = "../../../datasets/EUVP/Paired/underwater_dark"
    train_set = EUVPPairDataset(root, (256, 256), "train")
    valid_set = EUVPPairDataset(root, (256, 256), "valid")
    test_set = EUVPPairDataset(root, (256, 256), "test", test_fraction=0.05)

    dt_im, eh_im = train_set[0]
    print("dt_im:", dt_im.shape, dt_im.min().item(), dt_im.max().item())
    print("eh_im:", eh_im.shape, eh_im.min().item(), eh_im.max().item())

    # Sanity check: denorm should map back into [0, 255]
    print("denorm range:", denorm(dt_im).min().item(), denorm(dt_im).max().item())