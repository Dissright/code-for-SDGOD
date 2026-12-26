"""Plot paired gains against the all-defocused reference."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
with (out/'effects.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['split']=='main740' and r['model']=='gift']
fig,axs=plt.subplots(2,2,figsize=(9.6,5.4))
labels={'interior':'Box interior','edge':'Box edge',
        'near_background':'Near background','remote':'Far background','local':'Object vicinity',
        'full_L15':'Entire block-15 map'}
for ri,group in enumerate(('separable','small_car')):
    for ci,metric in enumerate(('iou','center_norm')):
        ax=axs[ri,ci]
        r=[r for r in rows if r['group']==group and r['metric']==metric and r['cond']!='blur']
        r=r[1:]+r[:1]
        for pos,row in enumerate(r):
            x,lo,hi=[float(row[k]) for k in ('delta','lo','hi')]
            c='#9aa6b3' if row['cond']=='full_L15' else '#087e70'
            ax.errorbar(x,pos,xerr=[[x-lo],[hi-x]],fmt='o',color=c,capsize=3)
        ax.axvline(0,color='#585858',lw=.85)
        ax.set_yticks(range(len(r)),[labels[v['cond']] for v in r])
        ax.invert_yaxis()
        ax.set_xlabel('Mean IoU gain' if ci==0 else 'Normalized center error reduction')
        ax.grid(axis='x',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        if ri==0:
            ax.set_title('Best candidate IoU' if ci==0 else 'Center localization')
        if ci==0:
            ax.set_ylabel(('Separable regions' if ri==0 else '32–48 px cars')+f' (n={r[0]["n"]})')
fig.tight_layout()
fig.savefig(out/'regional_effects.png',dpi=175,bbox_inches='tight')
