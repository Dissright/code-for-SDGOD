// VOC07 AP on image-level bootstrap resamples. Input detections are score-sorted.
#include <algorithm>
#include <cstdint>
#include <cmath>
extern "C" void voc_ap(const int32_t* image, const uint8_t* tp, int ndet,
                       const int32_t* weights, const int32_t* gt, int nimg,
                       int nrep, double* out) {
    for (int rep=0;rep<nrep;++rep) {
        const auto* w=weights+rep*nimg;
        int ngt=0;
        for (int i=0;i<nimg;++i) ngt+=w[i]*gt[i];
        if (!ngt) { out[rep]=NAN; continue; }
        int hit=0,reported=0,bin=0;
        double envelope[11]={};
        for (int j=0;j<ndet;++j) {
            const int multiplicity=w[image[j]];
            reported+=multiplicity;
            if (!tp[j] || !multiplicity) continue;
            hit+=multiplicity;
            const float recall=static_cast<float>(hit)/ngt;
            while (bin<10 && recall>=static_cast<float>((bin+1)*0.1)) ++bin;
            envelope[bin]=std::max(envelope[bin],static_cast<double>(hit)/reported);
        }
        double peak=0,sum=0;
        for (int k=10;k>=0;--k) { peak=std::max(peak,envelope[k]); sum+=peak; }
        out[rep]=sum*100/11;
    }
}
