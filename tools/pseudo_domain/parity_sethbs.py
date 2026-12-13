"""Numerical parity: official SET DNResBlock+HBS vs our port (pure PyTorch)."""
import math
import sys

import torch
import torch.nn as nn
from torch.nn.functional import interpolate

sys.path.insert(0, '/data/yanjianhang/Cauvis-main')
from mmdet.models.layers.sethbs import (  # noqa: E402
    DNResBlock, HierarchicalBackgroundSmoothing, kernel_sizes_from_strides)


# ---- official copy (from /tmp/SET/.../fcos_set.py) ----
class OfficialDNResBlock(nn.Module):
    def __init__(self, in_c=256, reduction=4, kernel_size=3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_c, in_c // reduction, kernel_size, 1, padding,
                      bias=True),
            nn.ReLU(),
            nn.Conv2d(in_c // reduction, in_c, kernel_size, 1, padding,
                      bias=True))

    def forward(self, x):
        return x + self.conv_block(x)


def official_hbs(feats, binary_mask, denoisers):
    x_set = []
    for i, feature in enumerate(feats):
        binary_mask_ = interpolate(
            binary_mask, size=(feature.shape[2], feature.shape[3]),
            mode='nearest')
        background_mask = 1 - binary_mask_
        dn_feature_bg = denoisers[i](feature * background_mask)
        dn_feature = dn_feature_bg * background_mask + feature * binary_mask_
        x_set.append(dn_feature)
    return x_set


def main():
    torch.manual_seed(0)
    strides = (4, 8, 16, 32)
    ks = kernel_sizes_from_strides(strides)
    assert ks == [(int(math.log2(s)) // 2 * 2) + 1 for s in strides]
    print('kernel sizes', ks)

    ours = HierarchicalBackgroundSmoothing(
        in_channels=256, strides=strides, reduction=4)
    official = nn.ModuleList([
        OfficialDNResBlock(256, 4, k) for k in ks
    ])
    # copy weights
    for a, b in zip(ours.denoisers, official):
        b.load_state_dict(a.state_dict())

    B, C, H, W = 2, 256, 640, 640
    feats = [
        torch.randn(B, C, H // s, W // s) for s in strides
    ]
    mask = torch.zeros(B, 1, H, W)
    mask[:, :, 100:200, 150:300] = 1

    with torch.no_grad():
        out_ours = ours(tuple(feats), mask)
        out_off = official_hbs(feats, mask, official)

    ok = True
    for i, (a, b) in enumerate(zip(out_ours, out_off)):
        diff = (a - b).abs().max().item()
        print(f'level {i} max|diff|={diff:.3e}')
        if diff > 1e-6:
            ok = False
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
