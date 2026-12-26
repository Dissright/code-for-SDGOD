"""Small deterministic CPU tests. Run in the same environment as measure.py."""
import numpy as np
import torch

from measure import locations, retrieve, diagnostics
from rank import assign
from report import matched, paired


def spatial():
    torch.manual_seed(90)
    a = torch.randn(2,4,1600,16)
    ann = dict(labels=np.array([2,2,2]),bboxes=np.array([[160,160,175,175],
               [320,320,335,335],[0,0,15,15]]))
    for dx, dy in [(4,0),(-4,0),(0,4),(0,-4)]:
        step = np.array([dx,dy])
        gt, geometry = locations(ann,640,640,step)
        np.testing.assert_array_equal(gt,[0,1])
        b = a.reshape(2,4,40,40,16).roll((dy,dx),dims=(2,3)).reshape_as(a)
        val = retrieve(a,b,geometry,step).numpy()
        assert (val[..., [0,1,2,6]]==1).all() and (val[..., [3,5]]==0).all()
        assert (val[...,4]>0).all()
        old = retrieve(a,a,geometry,step).numpy()
        assert (old[0,...,3]==1).all() and (old[0,...,5]==4).all()
        assert (old[0,...,:3]==0).all() and (old[0,...,4]<0).all()


def detection():
    pred = np.zeros((900,11),'float32')
    pred[:2,:4] = [0,0,9,9]
    pred[2,:4] = [20,20,29,29]
    pred[:3,6] = [.85,.7,.99]
    pred[1,5] = .91
    ann = dict(labels=np.array([2,1]),bboxes=np.array([[0,0,9,9],[50,50,59,59]]),
               labels_ignore=np.array([2]),bboxes_ignore=np.array([[20,20,29,29]]))
    tp,fp,*_ = assign(pred,ann)
    np.testing.assert_allclose(tp,[.85,0])
    np.testing.assert_allclose(fp[[1,2]],[.91,.7])
    pred[:,:4] += [13,7,13,7]
    result = diagnostics(pred,ann,[0,1],np.array([13,7]))
    np.testing.assert_allclose(result[0],[1,1,.85,0])
    assert (result[1,1:]==0).all()


def statistics():
    # Repeated instances of the same image must receive the same weight.
    image = np.array([0,0,1,2,3,3])
    strata = np.array([1,3,1,1,3,4])
    case = np.array([1,1,0,0,0,1],bool)
    y = np.arange(12).reshape(-1,2)
    w = np.array([[1,1,1,1],[2,0,2,0],[0,2,0,2],[1,2,0,1]],float)
    n,k,i,d = matched(y,strata,case,~case,image,w)
    assert (n,k,i)==(2,3,1)
    for weights,delta in zip(w,d):
        sampled = np.repeat(np.arange(len(y)),weights[image].astype(int))
        differences = []
        for j in sampled[case[sampled]]:
            controls = sampled[~case[sampled] & (strata[sampled]==strata[j])]
            if len(controls):
                differences.append(y[j]-y[controls].mean(0))
        if differences:
            np.testing.assert_allclose(delta,np.mean(differences,0))
        else:
            assert np.isnan(delta).all()
    empty = matched(y,strata,case,np.zeros_like(case),image,w)
    assert np.isnan(empty[-1]).all()
    z = np.zeros((len(y),4,2,2,2,4))
    z[0,1,1,:,1,-1] = 1
    rows = []
    paired(z,case.astype(int),image,w,np.ones(len(y),bool),'test',rows,[])
    for r in rows:
        if r['stage']=='b7':
            assert r['estimate']==0
        if r['view']=='defocus' and r['stage']=='b23' and r['contrast']=='interaction':
            np.testing.assert_allclose(r['estimate'],1/6)


if __name__=='__main__':
    spatial()
    detection()
    statistics()
    print('Translation, old position, detection assignment, and paired statistics passed')
