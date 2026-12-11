"""Seeding for the multi-seed variance runs.

The original (seed-0) runs were unseeded; seeds 1, 2 are the repeat runs used to
report mean ± std of the generalization-gap shift. cudnn.benchmark stays on, so runs
are not bit-reproducible — the seed controls init, crop sampling and shuffling.
DataLoader workers derive their torch/random/numpy seeds from the torch base seed.
"""

import random

import numpy as np
import torch


def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"seed {seed}")
