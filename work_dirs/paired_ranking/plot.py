import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
with (out/'ranking_results.csv').open() as f:
    rows={(r['view'],r['model'],r['group']):r for r in csv.DictReader(f)
          if r['variant']=='best_score' and r['split']=='new740'}
groups=['car_32_48','car_48_96','car_96plus']
fig,axs=plt.subplots(1,2,figsize=(9,3.4),sharey=True,sharex=True)
for ax,view,title in zip(axs,['low_contrast','defocus'],['Low contrast','Defocus']):
    for m,offset,color,label in [('base',-.1,'#647382','Frozen backbone'),('gift',.1,'#007c69','GIFT')]:
        for i,g in enumerate(groups):
            row=rows[view,m,g]
            val,lo,hi=[float(row[k]) for k in ('delta_pp','lower','upper')]
            ax.errorbar(val,2-i+offset,xerr=[[val-lo],[hi-val]],fmt='o',capsize=3,color=color,
                        label=label if i==0 else None)
    ax.axvline(0,linewidth=.8,color='#333333')
    ax.set_title(title)
    ax.set_xlabel('Change in reversal rate (pp)')
    ax.set_yticks([0,1,2],['≥96 px','48–96 px','32–48 px'])
    ax.set_ylim(-.55,2.55)
    ax.grid(axis='x',alpha=.18)
    ax.spines[['top','right']].set_visible(False)
axs[1].legend(frameon=False,loc='best',fontsize=8)
fig.tight_layout()
fig.savefig(out/'paired_car_ranking.png',dpi=180,bbox_inches='tight')
