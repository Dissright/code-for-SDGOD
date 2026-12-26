"""Exact small-space decomposition of the public GIFT adapter (before gate)."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'gift_contrast'))
from axes import ROOT, WORK, ORDER, PILOT

OUT = WORK/'gift_structure'
OUT.mkdir(exist_ok=True)
GIFT = ROOT.parent/'GIFT'
MODES = ('sym', 'project', 'reverse')
GAINS = {'weak': 0.9, 'strong': 1.1}
VIEWS = ('clean', 'low_contrast', 'defocus')


def decompose(u):
    v = F.normalize(u.double(), dim=-1)
    q = torch.linalg.qr(v.transpose(-1, -2)).Q
    eye = torch.eye(u.shape[-2], device=u.device, dtype=q.dtype)
    r = eye
    for a in (v @ q).unbind(-2):
        r = r - 2*a[..., :, None] @ (a[..., None, :] @ r)
    h = r-eye
    rev = h.transpose(-1, -2)
    return q, {'full': h, 'sym': (h+rev)/2, 'project': -2*eye, 'reverse': rev}
