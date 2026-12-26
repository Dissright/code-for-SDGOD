"""Lock the pilot/test split before interventions. No adaptation on test images."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT/'work_dirs'
OUT = WORK/'gift_contrast'
ORDER = np.random.default_rng(7281).permutation(996)
PILOT = 128


def read(j):
    with np.load(OUT/f'img_{j:04d}.npz') as f:
        assert f['idx'] == ORDER[j]
        return dict(f)


def axis():
    # Each selected instance contributes equally. Only unperturbed pilot views.
    pairs = [x['coords'][:, 0].astype('float64') for x in map(read, range(PILOT)) if len(x['gt'])]
    a, b = np.concatenate(pairs, axis=2).transpose(1, 0, 2, 3)
    u = (a-b).mean(1)
    return u/np.linalg.norm(u, axis=1, keepdims=True)
