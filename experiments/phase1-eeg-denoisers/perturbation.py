import zlib

import numpy as np

LEVELS = (0.01, 0.1)
SEED = 20261128


def seed_for(tag, level):
    return SEED + zlib.crc32(f"{tag}|{level}".encode())


def perturb(x, level, seed):
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    rng = np.random.default_rng(seed)
    return (x + level * x.std(1, keepdims=True) * rng.standard_normal(x.shape)).astype(np.float32)
