import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path(__file__).resolve().parent
with (out/'stages.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['split']=='main740' and r['group']=='car_32_48' and r['view']=='defocus']
fig,(a,b)=plt.subplots(1,2,figsize=(9.6,3.5))
for model,color,label in [('base','#586d82','Frozen backbone'),('gift','#05715e','GIFT')]:
    rr=[r for r in rows if r['model']==model]
    xs=np.arange(len(rr))
    a.plot(xs,[float(r['change']) for r in rr],color=color,marker='o',label=label)
    a.fill_between(xs,[float(r['change_lo']) for r in rr],[float(r['change_hi']) for r in rr],color=color,alpha=.13)
a.axhline(0,color='gray',lw=.7)
a.set(xticks=xs,xticklabels=['Dense','Top-900','L1','L2','L3','L4','L5','L6'],ylabel='Mean IoU change (defocus − clean)',title='32–48 px cars · paired source views')
a.legend(frameon=False)
g=[r for r in rows if r['model']=='gift']
for k,color,label in [('center','#316183','Center'),('size','#a84c30','Width and height')]:
    b.plot(xs,[float(r[k]) for r in g],color=color,marker='o',label=label)
b.axhline(0,color='gray',lw=.7)
b.set(xticks=xs,xticklabels=['Dense','Top-900','L1','L2','L3','L4','L5','L6'],ylabel='Contribution to mean IoU change',title='GIFT · geometric decomposition')
b.legend(frameon=False)
for ax in (a,b):
    ax.tick_params(axis='x',labelsize=8)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.15)
fig.tight_layout()
fig.savefig(out/'localization.png',dpi=180,bbox_inches='tight')
