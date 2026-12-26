"""Geometry and effective-weight diagnostics, no image or target-domain data."""
import csv
import numpy as np
import torch

from structure import GIFT, OUT, decompose


def energy(x):
    return x.square().sum((-2,-1))


def geometry(h):
    k = (h-h.transpose(-1,-2))/2
    return energy(k)/energy(h), energy(h+2*torch.eye(6))/energy(h)


def audit(s, p):
    u = s[p+'hra_u']
    q, m = decompose(u)
    h = m['full']
    w = s[p+'weight'].double()
    a = s[p+'alpha'].double()
    gate = s[p+'gate'].double()
    d = (s[p+'beta'].double()*s[p+'diag_scale'].double())[:,None]*w
    left = gate[:,None]*q
    right = q.T @ w
    rot = a*left @ (h @ right)
    sym = a*left @ (m['sym'] @ right)
    unit = a*left @ right
    c = (rot*unit).sum()/energy(unit)
    k, proj = geometry(h)
    cos = torch.linalg.eigvalsh(m['sym'])+1
    torch.testing.assert_close(cos[::2], cos[1::2])
    data = dict(alpha=a.item(), gate_mean=gate.mean(), gate_std=gate.std(),
                cos_min=cos[0], cos_middle=cos[2], cos_max=cos[4], cond=torch.linalg.cond(h),
                skew_op=k, proj_op=proj, fit=c, rot=energy(rot), diag=energy(d), dot=(d*rot).sum(),
                skew=energy(rot-sym), sym=energy(sym), project=energy(rot+2*unit),
                fit_error=energy(rot-c*unit), gate_error=energy(rot-a*q @ (h @ right)),
                row=((rot*w).sum(1).square()/w.square().sum(1)).sum(),
                space=energy(torch.linalg.qr(left).Q.T @ d),
                subspace=energy(right), isotropic=6*energy(w)/len(w))
    return dict(block=int(p.split('.')[2]), layer=p.split('.')[4], **{k:float(v) for k,v in data.items()})


def main():
    s = torch.load(GIFT/'weights/gift_detr_dwd.pth',map_location='cpu')['state_dict']
    rows = [audit(s, k[:-5]) for k in s if k.endswith('hra_u')]
    assert len(rows) == 32
    with (OUT/'layers.csv').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    gen = torch.Generator().manual_seed(32859)
    lines=[]
    for name,dim in [('qkv',3072),('proj',1024),('all',None)]:
        group=[r for r in rows if dim is None or r['layer']==name]
        total={k:sum(r[k] for r in group) for k in rows[0] if k!='layer'}
        r=total['rot']
        d=total['diag']
        lines.append(name)
        if dim:
            trial=[]
            for _ in range(32):
                u=torch.randn(32,6,dim,generator=gen)*1e-3
                trial.append(torch.stack(geometry(decompose(u)[1]['full']),1))
            random=torch.cat(trial).numpy()
            np.save(OUT/f'init_{name}.npy',random)
            for i,key in enumerate(('skew_op','proj_op')):
                trained=np.array([row[key] for row in group])
                for label,x in [('trained',trained),('random',random[:,i])]:
                    lines.append(f'{key} {label} mean {100*x.mean():.5f}% p2.5,50,97.5 {100*np.percentile(x,[2.5,50,97.5])}')
                lines.append(f'trained above random max {sum(trained>random[:,i].max())}/{len(group)}')
        lines.append(f"max cond {max(z['cond'] for z in group):.5f} fitted c {min(z['fit'] for z in group):.5f} .. {max(z['fit'] for z in group):.5f}")
        for key in ('skew','sym','project','fit_error','gate_error','row'):
            lines.append(f'{key}/rot {100*total[key]/r:.6f}%')
        lines.append(f"space/diag {100*total['space']/d:.5f}% cosine {total['dot']/(d*r)**.5:.6f} rot/diag {r/d:.4f} subspace/isotropic {total['subspace']/total['isotropic']:.4f}")
    print(*lines,sep='\n')
    (OUT/'geometry.txt').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
