"""Exploratory leave-one-perturbation-out summaries, without refitting."""
import numpy as np
from transfer import OUT
from transfer_report import draws,paired,stats,write


def main():
    left,test = draws(32,73910),draws(64,73911)
    single = draws(64,73913)
    rows = []
    with np.load(OUT/'transfer.npz') as z:
        idx = list(z['methods']).index
        for split in ('new','prior'):
            y = z[split+'_response']/z['norms'][None,None,:,:]
            shifts = z[split+'_shift'].mean(1)
            for i,v in enumerate(z['held'][1:]):
                keep = np.arange(5)!=i
                x = shifts[:,:,keep].mean(-1)
                rows.append([split,v,'shift',*stats(paired(x,single,test))])
                for m in ('consensus','aug_only','clean'):
                    diff = y[:,idx(m)]-y[:,idx('average')]
                    x = diff[:,:,1:][:,:,keep].mean(-1)
                    rows.append([split,v,m+'-average',*stats(paired(x,left,test))])
    write('sensitivity.csv','split excluded metric value lo hi',rows)


if __name__=='__main__':
    main()
