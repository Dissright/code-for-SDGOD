from pathlib import Path
import torch, csv
from torch.nn.functional import normalize
p=Path(__file__).resolve().parent
torch.set_num_threads(4)
s=torch.load(p.parents[2]/'GIFT/weights/gift_detr_dwd.pth',map_location='cpu')['state_dict']
rows=[]
for name in s:
 if not name.endswith('attn.qkv.hra_u'):continue
 a=lambda k:s[name[:-5]+k].double()
 w=a('weight');r=w
 for v in normalize(a('hra_u')):
  r=r-2*v[:,None]*(v@r)[None,:]
 d=a('alpha')*a('gate')[:,None]*(r-w);b=a('beta')*a('diag_scale')[:,None]*w
 def measure(t):
  q,k,_=t.reshape(3,16,64,1024)
  return t.T@t,q.transpose(1,2)@k
 g,m=measure(w)
 for mode,t in [('reflection',r),('scaled_rotation',w+d),('channel',w+b),('full',w+d+b)]:
  h,n=measure(t);rows.append([name.split('.')[-4],mode,float((h-g).norm()/g.norm()),float((n-m).norm()/m.norm())])
assert len(rows)==64,len(rows)
with open(p/'metrics.csv','w') as f:
 c=csv.writer(f);c.writerow(['block','mode','relative_gram','relative_qk']);c.writerows(rows)
for key in sorted(set(x[1] for x in rows)):
 print(key,torch.tensor([x[2:] for x in rows if x[1]==key]).mean(0).tolist())
