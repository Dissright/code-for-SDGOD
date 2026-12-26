"""Small CPU checks of the patch interventions and paired rank statistic."""
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from patch_replay import install
from patch_pairs import compare,candidates
from patch_spec import MODES


def interventions():
    torch.manual_seed(90)
    def sample(*shape):
        return torch.randn(*shape,dtype=torch.float32)
    layer=SimpleNamespace(weight=sample(64,1024)/32,hra_u=sample(6,64),gate=sample(64),
                          alpha=.12,beta=.2,diag_scale=sample(64),bias=sample(64))
    ctx={}
    install(layer,0,ctx)
    clean,native,live=sample(3,1,1601,1024)
    ctx.update(mode='clean',clean={},cache={},stats=[])
    layer.forward(clean)
    ctx['mode']='native'
    y=layer.forward(native)
    ctx['mode']='self'
    torch.testing.assert_close(layer.forward(native),y,rtol=0,atol=0)
    base=layer.forward(live)
    changes={}
    for mode in MODES:
        ctx['mode']=mode
        z=layer.forward(live)
        torch.testing.assert_close(z[:,0],base[:,0],rtol=0,atol=0)
        changes[mode]=(z-base)[0,1:]
    # Direct computation in output space without any basis coordinates.
    w=rot=layer.weight
    for u in F.normalize(layer.hra_u,dim=1):
        rot=rot-2*u[:,None]@(u[None]@rot)
    delta=layer.alpha*(layer.gate[:,None]*(rot-w))
    a=F.linear(clean[0,1:],delta)
    b=F.linear(native[0,1:],delta)
    d=a-b
    expected={'length':F.normalize(b,dim=1)*a.norm(dim=1,keepdim=True)-b,
              'direction':F.normalize(a,dim=1)*b.norm(dim=1,keepdim=True)-b,
              'both':d,'shift':torch.roll(d.reshape(40,40,-1),(20,20),(0,1)).reshape_as(d)}
    for key,val in expected.items():
        torch.testing.assert_close(changes[key],val,atol=3e-6,rtol=2e-5)
    torch.testing.assert_close(changes['scale'].norm(dim=1),d.norm(dim=1),atol=3e-6,rtol=2e-5)


def pairs():
    # Highest FP is a duplicate in the first source, background in the second.
    boxes=np.array([[1,1,10,10],[1,1,10,10],[21,21,30,30],[40,40,50,50]])
    ann=dict(bboxes=boxes[:1],labels=np.array([0]),bboxes_ignore=boxes[2:3],labels_ignore=np.array([0]))
    sc=np.zeros((2,4,7))
    sc[:,:,0]=[[.7,.8,.95,.5],[.9,.6,.99,.75]]
    p,n=candidates(boxes,sc,ann)
    np.testing.assert_array_equal(p[:,0],[.8,.9])
    np.testing.assert_array_equal(n[:,0],[.7,.75])
    rng=np.random.default_rng(4)
    z=rng.integers(0,5,size=(7,7))
    owner=np.array([0,0,1,2])
    weights=np.array([[1,1,1],[1,0,2],[0,2,1],[2,1,0]])
    values,_=compare(z[:,:4],z[:,4:],owner,np.arange(3),weights)
    for k,key in enumerate(('clean','native',*MODES)):
        for j,w in enumerate(weights):
            sample=[np.sign(z[k,i]-z[k,4+h]) for i,g in enumerate(owner) for h in range(3)
                    if g!=h for _ in range(w[g]*w[h])]
            np.testing.assert_allclose(values[key][j],50+50*np.mean(sample))


if __name__=='__main__':
    interventions()
    pairs()
    print('CPU patch, ignored box, duplicate, tie and bootstrap checks passed')
