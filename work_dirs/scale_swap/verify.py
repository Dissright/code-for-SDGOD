"""Compare AP endpoints to the prior paired view evaluation and geometry-to-AP sample counts."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np

out=Path(__file__).resolve().parent
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
prev={(r['model'],r['split'],r['condition'],r['cls']):float(r['ap50'])
      for r in read(out.parent/'paired_geometry/ap50.csv')}
for model in ('base','gift'):
    errs=[]
    rows=read(out/f'{model}_ap.csv')
    for r in rows:
        if r['mask'] in ('0','15') and r['category']!='macro':
            view='clean' if r['mask']=='15' else 'defocus'
            errs.append(abs(float(r['ap'])-prev[model,r['split'],view,r['category']]))
    assert len(errs)==28
    print(model,'max class AP endpoint difference',max(errs))
    assert max(errs)<.06
    for r in read(out/f'{model}_small_car_ap.csv'):
        assert int(r['gt'])==({'main740':809,'repeat256':297}[r['split']])
    for shard in range(2):
        z=np.load(out/f'{model}_{shard}.npz')
        assert (z['shapes']==np.array([[256,j,j] for j in (160,80,40,20)])).all()
        assert len(z['idx'])==498
