"""Optional local directional check using the saved GIFT AdamW second moments."""
import numpy as np
from transfer import OUT


def get_scale():
    import torch
    ck = torch.load(OUT.parents[2]/'GIFT/weights/gift_detr_dwd.pth',map_location='cpu')
    opt = ck['optimizer']
    kinds = ['hra_u','alpha','gate','diag_scale','beta']
    # State dict follows named-parameter traversal. Verify the entire optimizer
    # layout after excluding the frozen backbone, including downstream tensors.
    keys = [k for k in ck['state_dict'] if not k.startswith('backbone.') or
            (k.startswith('backbone.blocks.') and k.split('.')[-1] in kinds)]
    assert len(keys)==len(opt['state'])==len(opt['param_groups'])
    scales,types = [],[]
    for key,group in zip(keys,opt['param_groups']):
        p, = group['params']
        cur = opt['state'][p]
        v = cur['exp_avg_sq']
        assert v.shape==ck['state_dict'][key].shape, (key,v.shape)
        if key.startswith('backbone.'):
            beta2 = group['betas'][1]
            s = 1/(np.sqrt(v.double().numpy()/(1-beta2**int(cur['step'])))+group['eps'])
            types.extend([kinds.index(key.split('.')[-1])]*s.size)
            scales.append(s.ravel())
    assert len(scales)==160 and len(types)==524352
    scale = np.concatenate(scales)
    assert (scale>0).all() and np.isfinite(scale).all()
    return scale,np.array(types,dtype=np.int8)


if __name__=='__main__':
    a,t = get_scale()
    print('verified',a.shape,'multiplier percentiles',np.percentile(a,[0,50,100]))
    np.savez(OUT/'conditioning.npz',scale=a,kind=t)
