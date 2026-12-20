"""Compare effective adapter strength and direction without relying on internal parameter scales."""
import csv
from pathlib import Path

import torch
from mmengine.config import Config

root = Path(__file__).resolve().parents[2]
out = root/'work_dirs/gift_delta/audit_cpu'
paths = [root.parent/'GIFT/weights/gift_detr_dwd.pth',
         out.parent/'delta_1gpu_acc1_bs2_12ep/epoch_12.pth']


def effective(w, prefix):
    base = rot = w[prefix+'weight']
    for u in torch.nn.functional.normalize(w[prefix+'hra_u'], dim=1):
        v = u[:, None]
        rot = rot - 2*v @ (v.T @ rot)
    change = w[prefix+'alpha']*(w[prefix+'gate'][:, None]*(rot-base))
    scale = w[prefix+'beta']*(w[prefix+'diag_scale'][:, None]*base)
    return change+scale


states = []
for path in paths:
    ck = torch.load(path, map_location='cpu')
    cfg = Config.fromstring(ck['meta']['cfg'], '.py')
    print(path.name, 'seed', ck['meta']['seed'], 'iterations', ck['meta']['iter'],
          'first AdamW state step', next(iter(ck['optimizer']['state'].values()))['step'],
          'validation interval', cfg.train_cfg.val_interval, 'batch', cfg.train_dataloader.batch_size)
    states.append(ck['state_dict'])
    del ck
ref, delta = states
assert ref.keys() == delta.keys()
rows = []
for key in ref:
    if not key.endswith('.hra_u'):
        continue
    prefix = key[:-5]
    base = ref[prefix+'weight']
    assert torch.equal(delta[prefix+'weight'], base)
    a, b = (effective(w, prefix) for w in states)
    block, proj = key.split('.')[2], key.split('.')[4]
    for part, u, v, z in zip('qkv' if proj == 'qkv' else ['proj'], a.split(1024), b.split(1024), base.split(1024)):
        rows.append([int(block), part, z.square().sum().item(), u.square().sum().item(),
                     v.square().sum().item(), (u*v).sum().item()])
assert len(rows) == 64
with (out/'weights.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['block', 'part', 'base_sq', 'gift_sq', 'delta_sq', 'dot'])
    w.writerows(rows)
for part in ('q', 'k', 'v', 'proj', 'all'):
    selected = [x[2:] for x in rows if part in ('all', x[1])]
    base, a, b, dot = map(sum, zip(*selected))
    print(part, 'relative norm GIFT / Delta / cosine', round((a/base)**.5, 5),
          round((b/base)**.5, 5), round(dot/(a*b)**.5, 4))
