"""Fixed source sample and resampling interventions."""
import pickle
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
VIEWS = ('clean', 'defocus', 'jpeg')
CONDITIONS = ('native', 'nearest7', 'bicubic7', 'bicubic11', 'bicubic_both', 'antialias23')


def load_sample():
    with (OUT.parent/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'], dump['results']), key=lambda r: Path(r[0]).name)
    previous = set(np.random.default_rng(20261129).choice(len(items), 256, replace=False))
    available = sorted(set(range(len(items))) - previous)
    indices = sorted(np.random.default_rng(15457).choice(available, 256, replace=False))
    return items, np.array(indices)
