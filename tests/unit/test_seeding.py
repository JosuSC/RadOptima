import random

import numpy as np
import torch

from radoptima.seeding import seed_everything


def draw(seed):
    generator = seed_everything(seed)
    return random.random(), np.random.rand(), torch.rand(()).item(), generator.random()


def test_same_seed_gives_the_same_numbers():
    assert draw(3) == draw(3)
    assert draw(3) != draw(4)
