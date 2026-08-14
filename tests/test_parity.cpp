// Parity tests against Python fixtures (scripts/dump_fixtures.py):
//   <name>_audio.npy  mono 22050 Hz audio (librosa-loaded)
//   <name>_feats.npy  (T, 288) features
//   <name>_acts.npy   (T, 2)   activations
//   <name>_beats.npy  (N, 2)   PF beat list [time, type]
//
// usage: beatnetplus-test <model.gguf> <fixture_dir> <name> [name...]

#include "common.h"
#include "compute.h"
#include "features.h"
#include "model.h"
#include "particle_filter.h"
#include "stream.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const char * what, const char * detail) {
    printf("  %-38s %s %s\n", what, ok ? "OK  " : "FAIL", detail);
    if (!ok) n_fail++;
}

// F-measure with 70 ms tolerance between two beat lists (times only)
static double f_measure(const std::vector<float> & ref, const std::vector<float> & est,
                        double tol = 0.07) {
    if (ref.empty() || est.empty()) return ref.empty() && est.empty() ? 1.0 : 0.0;
    std::vector<bool> used(ref.size(), false);
    int tp = 0;
    for (float e : est) {
        int best = -1;
        double best_d = tol;
        for (size_t i = 0; i < ref.size(); i++) {
            if (used[i]) continue;
            const double d = std::fabs((double) ref[i] - e);
            if (d <= best_d) { best_d = d; best = (int) i; }
        }
        if (best >= 0) { used[best] = true; tp++; }
    }
    const double prec = (double) tp / est.size();
    const double rec  = (double) tp / ref.size();
    return prec + rec > 0 ? 2 * prec * rec / (prec + rec) : 0.0;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model.gguf> <fixture_dir> <name> [name...]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string dir = argv[2];

    beatnet_model model;
    if (!model.load(model_path)) return 1;
    model.init_compute(4, /*use_gpu=*/true);
    printf("compute backend: %s\n", compute_has_gpu() ? compute_gpu_name() : "cpu");

    for (int a = 3; a < argc; a++) {
        const std::string name = argv[a];
        printf("[%s]\n", name.c_str());

        npy_array audio, ref_feats, ref_acts, ref_beats;
        if (!npy_load(dir + "/" + name + "_audio.npy", audio) ||
            !npy_load(dir + "/" + name + "_feats.npy", ref_feats) ||
            !npy_load(dir + "/" + name + "_acts.npy",  ref_acts)  ||
            !npy_load(dir + "/" + name + "_beats.npy", ref_beats)) {
            n_fail++;
            continue;
        }

        // 1. features from the exact Python-loaded audio
        int64_t T = 0;
        std::vector<float> feats = compute_features(audio.data.data(), audio.data.size(), model, T);
        char buf[256];
        {
            const bool shape_ok = T == ref_feats.shape[0];
            snprintf(buf, sizeof(buf), "(T=%lld vs %lld)", (long long) T, (long long) ref_feats.shape[0]);
            check(shape_ok, "feature frame count", buf);
            if (shape_ok) {
                const float d = max_abs_diff(feats.data(), ref_feats.data.data(), ref_feats.n_elements());
                snprintf(buf, sizeof(buf), "(max|d| = %.2e, tol 1e-4)", d);
                check(d < 1e-4f, "feature parity", buf);
            }
        }

        // 2. NN on the *Python* features (isolates the network from the DSP);
        //    both the scalar CPU path and the ggml-graph (GPU) path
        {
            std::vector<float> acts = model.infer_cpu(ref_feats.data.data(), ref_feats.shape[0]);
            const float d = max_abs_diff(acts.data(), ref_acts.data.data(), ref_acts.n_elements());
            snprintf(buf, sizeof(buf), "(max|d| = %.2e, tol 1e-5)", d);
            check(d < 1e-5f, "NN activation parity (cpu path)", buf);
        }
        {
            // GPU matmuls accumulate in a different order; the tiny per-gate
            // rounding (~3e-6) is amplified by the 4-layer recurrence over
            // thousands of steps, so the Metal path gets a relaxed tolerance
            // (verified exact at 1e-5 when the graph runs on the CPU backend)
            const float tol = compute_has_gpu() ? 2e-3f : 1e-5f;
            std::vector<float> acts = model.infer_graph(ref_feats.data.data(), ref_feats.shape[0]);
            const float d = max_abs_diff(acts.data(), ref_acts.data.data(), ref_acts.n_elements());
            snprintf(buf, sizeof(buf), "(max|d| = %.2e, tol %.0e)", d, tol);
            check(d < tol, "NN activation parity (graph path)", buf);
        }

        // 3. end-to-end activations (C++ features -> NN)
        std::vector<float> acts = model.infer(feats.data(), T);
        {
            const float tol = compute_has_gpu() ? 2e-3f : 1e-4f;
            const float d = max_abs_diff(acts.data(), ref_acts.data.data(),
                                         std::min((int64_t) acts.size(), ref_acts.n_elements()));
            snprintf(buf, sizeof(buf), "(max|d| = %.2e, tol %.0e)", d, tol);
            check(d < tol, "NN activation parity (end-to-end)", buf);
        }

        // 4. chunked streaming == batch, bit-exact (features, activations,
        //    and beat list), using awkward chunk sizes that never align with
        //    the 441-sample hop
        {
            const float * pcm = audio.data.data();
            const int64_t n_pcm = (int64_t) audio.data.size();

            // 4a. feature_stream vs compute_features
            feature_stream fs(model);
            std::vector<float> sfeats;
            for (int64_t off = 0, chunk = 1; off < n_pcm; off += chunk) {
                chunk = 997 + (off % 3777);              // varying, prime-ish
                chunk = std::min(chunk, n_pcm - off);
                fs.push(pcm + off, chunk, sfeats);
            }
            fs.flush(sfeats);
            const bool sz_ok = sfeats.size() == feats.size();
            const float df = sz_ok ? max_abs_diff(sfeats.data(), feats.data(), feats.size()) : -1.f;
            snprintf(buf, sizeof(buf), "(max|d| = %.1e, %zu vs %zu vals)", df,
                     sfeats.size(), feats.size());
            check(sz_ok && df == 0.f, "stream features == batch", buf);

            // 4b. chunked infer_stream vs one-shot infer_cpu
            beatnet_lstm_state st;
            st.init(model.num_layers, model.num_cells);
            std::vector<float> sacts;
            for (int64_t t = 0, chunk = 1; t < T; t += chunk) {
                chunk = 1 + (t % 37);
                chunk = std::min(chunk, T - t);
                std::vector<float> part = model.infer_stream(
                    feats.data() + (size_t) t * model.dim_in, chunk, st);
                sacts.insert(sacts.end(), part.begin(), part.end());
            }
            std::vector<float> bacts = model.infer_cpu(feats.data(), T);
            const float da = max_abs_diff(sacts.data(), bacts.data(), bacts.size());
            snprintf(buf, sizeof(buf), "(max|d| = %.1e)", da);
            check(da == 0.f, "stream LSTM state == batch", buf);

            // 4c. end-to-end beatnet_stream vs batch pipeline
            beatnet_stream bs(model, 50, 1);
            for (int64_t off = 0, chunk = 1; off < n_pcm; off += chunk) {
                chunk = 2205;                            // 100 ms chunks
                chunk = std::min(chunk, n_pcm - off);
                bs.push(pcm + off, chunk);
            }
            bs.flush();

            particle_filter_cascade pf_b(50, 1);
            const auto & bpath = pf_b.process(bacts.data(), T);
            bool same = bs.beats().size() == bpath.size() - 1;
            for (size_t i = 0; same && i < bs.beats().size(); i++) {
                same = bs.beats()[i].time == bpath[i + 1].time &&
                       bs.beats()[i].type == bpath[i + 1].type;
            }
            snprintf(buf, sizeof(buf), "(%zu vs %zu events)",
                     bs.beats().size(), bpath.size() - 1);
            check(same, "stream pipeline == batch", buf);
        }

        // 5. PF beat list vs Python (70 ms F-measure; RNG streams differ)
        {
            particle_filter_cascade pf(50, 1);
            const auto & events = pf.process(acts.data(), T);

            std::vector<float> ref_times, est_times, ref_downs, est_downs;
            for (int64_t i = 0; i < ref_beats.shape[0]; i++) {
                ref_times.push_back(ref_beats.data[i * 2]);
                if (ref_beats.data[i * 2 + 1] == 1.f) ref_downs.push_back(ref_beats.data[i * 2]);
            }
            for (size_t i = 1; i < events.size(); i++) {
                est_times.push_back(events[i].time);
                if (events[i].type == 1) est_downs.push_back(events[i].time);
            }

            const double f_beat = f_measure(ref_times, est_times);
            snprintf(buf, sizeof(buf), "(F = %.3f, beats %zu vs %zu)", f_beat,
                     est_times.size(), ref_times.size());
            check(f_beat >= 0.95, "PF beat F-measure", buf);

            if (ref_downs.size() >= 10) {
                const double f_down = f_measure(ref_downs, est_downs);
                snprintf(buf, sizeof(buf), "(F = %.3f, downbeats %zu vs %zu)", f_down,
                         est_downs.size(), ref_downs.size());
                check(f_down >= 0.90, "PF downbeat F-measure", buf);
            } else {
                // too few downbeats for a meaningful F-measure (meter on such
                // short/ambiguous fixtures is RNG-dependent, see PORTING doc
                // §7); require every estimated downbeat to sit on a reference
                // beat and a similar count
                bool aligned = true;
                for (float e : est_downs) {
                    bool hit = false;
                    for (float r : ref_times) hit = hit || std::fabs(r - e) <= 0.07;
                    aligned = aligned && hit;
                }
                const bool count_ok =
                    std::llabs((long long) est_downs.size() - (long long) ref_downs.size()) <= 2;
                snprintf(buf, sizeof(buf), "(downbeats %zu vs %zu)",
                         est_downs.size(), ref_downs.size());
                check(aligned && count_ok, "PF downbeats on beats (few refs)", buf);
            }

            // tempo estimate: median inter-beat interval
            auto median_ibi = [](const std::vector<float> & t) {
                std::vector<float> d;
                for (size_t i = 1; i < t.size(); i++) d.push_back(t[i] - t[i - 1]);
                if (d.empty()) return 0.f;
                std::sort(d.begin(), d.end());
                return d[d.size() / 2];
            };
            const float ibi_ref = median_ibi(ref_times);
            const float ibi_est = median_ibi(est_times);
            snprintf(buf, sizeof(buf), "(%.1f vs %.1f BPM)", 60.f / ibi_est, 60.f / ibi_ref);
            check(std::fabs(ibi_ref - ibi_est) < 1e-3f, "tempo estimate", buf);
        }
    }

    printf("%s\n", n_fail == 0 ? "ALL PASSED" : "FAILURES");
    return n_fail == 0 ? 0 : 1;
}
