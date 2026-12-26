import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path(__file__).resolve().parent
def read(file):
    with (out/file).open() as f:
        return list(csv.DictReader(f))
g=read('geometry.csv');ap=read('gift_ap_effects.csv')
rows=[r for r in g if r['model']=='gift' and r['split']=='main740' and r['group']=='car_32_48' and r['stage']=='last']
fig,axes=plt.subplots(1,3,figsize=(10.8,3.4),sharey=True)
for ax,metric,title,unit in zip(axes,['iou','center_norm','ap'],['Best available box IoU','Center error reduction','Seven-class mAP@0.5'],['IoU change','% of GT size (normalized distance)','mAP points']):
    entries=[r for r in ap if r['split']=='main740' and r['category']=='macro'] if metric=='ap' else [r for r in rows if r['metric']==metric]
    for off,e,name,style,color in [(-.12,'restore_one','Restore one','o','#2f6885'),(.12,'remove_one','Remove one¹','s','#9b6140')]:
        sel=sorted([r for r in entries if r['effect']==e],key=lambda r:int(r['block']))
        x=np.array([float(r['gain' if metric=='ap' else 'mean']) for r in sel])
        lo=np.array([float(r['lo']) for r in sel]);hi=np.array([float(r['hi']) for r in sel])
        if metric=='center_norm':
            x=-100*x;lo,hi=-100*hi,-100*lo
        ax.errorbar(x,np.arange(4)+off,xerr=[x-lo,hi-x],fmt=style,color=color,capsize=3,label=name)
    ax.axvline(0,color='gray',linewidth=.8)
    ax.set_title(title);ax.set_xlabel(unit);ax.grid(axis='x',alpha=.18)
    ax.spines[['top','right']].set_visible(False)
axes[0].set(yticks=np.arange(4),yticklabels=['Block 7 · 160×160','Block 11 · 80×80','Block 15 · 40×40','Block 23 · 20×20'],ylim=(3.55,-.55))
axes[0].legend(frameon=False,fontsize=8)
fig.text(.5,.025,'¹ Loss when the specified level alone is defocused, shown with the same direction as restoration.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.07,1,1))
fig.savefig(out/'level_effects.png',dpi=175,bbox_inches='tight')
