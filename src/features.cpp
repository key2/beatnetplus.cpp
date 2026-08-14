#include "features.h"
#include "model.h"

#include "pocketfft_hdronly.h"

#include <cmath>
#include <complex>
#include <cstring>

std::vector<float> compute_features(const float * audio, int64_t n_samples,
                                    const beatnet_model & m, int64_t & T_out) {
    const int win   = m.win_length;      // 1764
    const int hop   = m.hop_size;        // 441
    const int half  = win / 2;           // 882 (frame origin: centered)
    const int n_bins  = win / 2;         // magnitude bins 0..881 (Nyquist excluded)
    const int n_bands = m.num_bands;     // 144
    const int dim     = 2 * n_bands;     // 288

    // madmom FramedSignal: num_frames = ceil(len / hop)
    const int64_t T = (n_samples + hop - 1) / hop;
    T_out = T;

    std::vector<float> feats((size_t) T * dim, 0.f);
    std::vector<float> log_spec((size_t) T * n_bands);

    std::vector<double> frame(win);
    std::vector<std::complex<double>> spec(win / 2 + 1);

    const pocketfft::shape_t  shape   = {(size_t) win};
    const pocketfft::stride_t stride_in  = {sizeof(double)};
    const pocketfft::stride_t stride_out = {sizeof(std::complex<double>)};

    for (int64_t t = 0; t < T; t++) {
        // frame t covers samples [t*hop - half, t*hop + half), zero-padded
        const int64_t start = t * hop - half;
        for (int i = 0; i < win; i++) {
            const int64_t j = start + i;
            const double s = (j >= 0 && j < n_samples) ? (double) audio[j] : 0.0;
            frame[i] = s * (double) m.window[i];
        }
        pocketfft::r2c(shape, stride_in, stride_out, 0, pocketfft::FORWARD,
                       frame.data(), spec.data(), 1.0);

        // magnitude -> triangular filterbank (882 x 144) -> log10(x + 1)
        float * ls = log_spec.data() + (size_t) t * n_bands;
        std::vector<double> acc(n_bands, 0.0);
        for (int b = 0; b < n_bins; b++) {
            const double mag = std::abs(spec[b]);
            if (mag == 0.0) continue;
            const float * fb = m.filterbank.data() + (size_t) b * n_bands;
            for (int k = 0; k < n_bands; k++) {
                if (fb[k] != 0.f) acc[k] += mag * fb[k];
            }
        }
        for (int k = 0; k < n_bands; k++) ls[k] = (float) log10(acc[k] + 1.0);
    }

    // hstack(log_spec, positive diff vs 1 frame back); first frame diff = 0
    for (int64_t t = 0; t < T; t++) {
        const float * ls = log_spec.data() + (size_t) t * n_bands;
        float * f = feats.data() + (size_t) t * dim;
        memcpy(f, ls, n_bands * sizeof(float));
        if (t >= 1) {
            const float * prev = log_spec.data() + (size_t) (t - 1) * n_bands;
            for (int k = 0; k < n_bands; k++) {
                const float d = ls[k] - prev[k];
                f[n_bands + k] = d > 0.f ? d : 0.f;
            }
        }
    }
    return feats;
}
