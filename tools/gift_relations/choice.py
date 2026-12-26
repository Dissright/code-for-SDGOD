"""Does ordering two interventions using a feature metric order detection outcomes?"""
import csv
import numpy as np
from relations import OUT, STAGES, VIEWS


def main():
    data = dict(np.load(OUT/'choice_996.npz'))
    j,_,_,c = data['rows'].T
    n = 996-432
    w0 = np.vstack([np.ones(n),np.random.default_rng(903).multinomial(n,np.full(n,1/n),size=1000)])
    with (OUT/'choice.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stage','view','subset','outcome','metric','n','aligned_pct','agreement','alo','ahi',
                         'gain_generic','lo','hi','gain_self_cos','slo','shi','gain_random','rlo','rhi'])
        for group,index in [('all',j>=432),('noncar',(j>=432)&(c!=2)),('car',(j>=432)&(c==2))]:
            w = w0[:,j[index]-432]
            w /= w.sum(1,keepdims=True)
            for s in STAGES[1:4]:
                for t in range(2):
                    def diff(key):
                        return (data[key][1,t]-data[key][2,t])[index]
                    for name in ('score','winner_margin','iou_margin','iou','classified'):
                        y = diff('detector_'+name)
                        def prefer(k):
                            return .5+.5*np.sign(diff(s+'_'+k))
                        for k in ('class_margin','auc','self_cos','neighbors','generic'):
                            use = prefer(k) if k!='generic' else np.zeros_like(y)
                            agree = .5+(use-.5)*np.sign(y)
                            result = 100*w@np.column_stack([use,agree,y*use,y*(use-prefer('self_cos')),y])
                            # Same fraction of aligned choices, assigned independently per object.
                            random_gain = result[:,2]-result[:,0]*result[:,4]/100
                            line = [s,VIEWS[t+1],group,name,k,len(use),result[0,0]]
                            for a in [result[:,1],result[:,2],result[:,3],random_gain]:
                                line.extend([a[0],*np.percentile(a[1:],[2.5,97.5])])
                            writer.writerow(line)
                            if s=='b23' and name=='score' and group=='all':
                                print(*line[:6],np.round(line[6:],2))


if __name__=='__main__':
    main()
