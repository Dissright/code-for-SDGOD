// Image bootstrap for continuous interpolated AP. Detections are score-sorted,
// with duplicate matches counted as false positives and ignored matches removed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" void integral(const int32_t* image, const uint8_t* tp, int ndet,
                         const int32_t* weights, const int32_t* gt, int nimg,
                         int nrep, double* out) {
    std::vector<double> precision;
    std::vector<int> mass;
    while (ndet && !tp[ndet-1]) --ndet;
    for (int i = 0; i < nrep; ++i) {
        const auto* w = weights + i*nimg;
        int ngt = 0, seen = 0, hit = 0;
        for (int j = 0; j < nimg; ++j) ngt += gt[j]*w[j];
        precision.clear();
        mass.clear();
        for (int j = 0; j < ndet; ++j) {
            const int copies = w[image[j]];
            seen += copies;
            if (!tp[j] || !copies) continue;
            // Precision increases within a run of identical true positives.
            hit += copies;
            precision.push_back(double(hit)/seen);
            mass.push_back(copies);
        }
        double best = 0, sum = 0;
        for (int j = int(mass.size())-1; j >= 0; --j) {
            best = std::max(best,precision[j]);
            sum += best*mass[j];
        }
        out[i] = ngt ? 100*sum/ngt : NAN;
    }
}
