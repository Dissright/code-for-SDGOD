"""Independent source-only support and test samples for a fixed transfer comparison."""
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from probe import OUT, setup, samples, views, get_grad

CACHE = Path('/dev/shm/gift_grad_yanjianhang_v2')
SUPPORT = ['clean','dim','blur','jpeg']
HELD = ['clean','mid_contrast','gamma','channel','noise','resize']


def held_views(im, seed):
    yield im
    x = im.astype(np.float32)
    def pixel(z):
        return np.rint(z).clip(0,255).astype(np.uint8)
    yield pixel((x-127.5)*.4+127.5)
    yield pixel(255*(x/255)**.55)
    yield pixel(x+np.array([32,-16,-32],dtype=np.float32))
    yield pixel(x+np.random.default_rng(seed).normal(0,20,x.shape))
    h,w = im.shape[:2]
    low = cv2.resize(im,(w//4,h//4),interpolation=cv2.INTER_AREA)
    yield cv2.resize(low,(w,h),interpolation=cv2.INTER_LINEAR)


def main():
    with np.load(OUT/'gram.npz') as z:
        old = set(z['names'])
    examples = list(samples(old))
    names = [x[0] for x in examples]
    assert len(names)==len(set(names))==128 and not old.intersection(names)
    model,params,kind,backup = setup()
    print('new split',len(names),'parameters',len(kind))
    start = time.monotonic()
    losses = []
    for i,(key,path,b,l) in enumerate(examples):
        dest = CACHE/f'g{i:03d}.npz'
        labels = SUPPORT if i<64 else HELD
        if not dest.exists():
            im = cv2.imread(str(path))
            assert im is not None,path
            images = list(views(im))[:4] if i<64 else list(held_views(im,7900+i))
            gradients,loss = zip(*(get_grad(model,params,x,b,l,39000+i) for x in images))
            tmp = dest.with_suffix('.tmp.npz')
            np.savez(tmp,name=key,grad=gradients,loss=loss,views=labels)
            tmp.replace(dest)
        with np.load(dest) as f:
            assert f['name']==key and f['grad'].shape==(len(labels),len(kind))
            np.testing.assert_array_equal(f['views'],labels)
            losses.append(f['loss'])
        if i==0 or (i+1)%8==0:
            print(i+1,'images',round(time.monotonic()-start,1),'s',torch.cuda.max_memory_allocated()//2**20,'MiB')
    assert all(torch.equal(p,b) and p.grad is None for p,b in zip(params,backup))
    np.savez(OUT/'expand.npz',names=names,train_loss=losses[:64],test_loss=losses[64:],
             classes=[np.bincount(a[3],minlength=7) for a in examples],kind=kind,support=SUPPORT,held=HELD)
    print('PEFT unchanged, no optimizer, extraction complete')


if __name__=='__main__':
    main()
